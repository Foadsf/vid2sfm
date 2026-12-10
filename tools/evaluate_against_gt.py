#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Score a vid2sfm output directory against make_synthetic_video.py ground truth:
Sim(3)-aligned camera-centre ATE (absolute and relative to trajectory extent), rotation error,
focal-length error and sparse-point distance to the true planar surfaces.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vid2sfm.colmap_io import read_colmap_binary_model  # noqa: E402
from vid2sfm.geometry import qvec_to_rotmat, so3_log, umeyama_sim3  # noqa: E402


def point_to_quads(P: np.ndarray, quads: list) -> np.ndarray:
    best = np.full(len(P), np.inf)
    for q in quads:
        q = np.asarray(q, float)
        o, a, b = q[0], q[1] - q[0], q[3] - q[0]
        n = np.cross(a, b)
        if np.linalg.norm(n) == 0.0 or a @ a == 0.0 or b @ b == 0.0:
            continue  # degenerate (zero-area) quad: no surface to measure against
        n /= np.linalg.norm(n)
        rel = P - o
        u = np.clip(rel @ a / (a @ a), 0, 1)
        v = np.clip(rel @ b / (b @ b), 0, 1)
        closest = o + u[:, None] * a + v[:, None] * b
        best = np.minimum(best, np.linalg.norm(P - closest, axis=1))
    return best


def evaluate(out_dir: Path, gt_path: Path, model_subdir: str = "_work/sfm/sparse_rs_refined") -> dict:
    gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    cams, ims, pts = read_colmap_binary_model(Path(out_dir) / model_subdir)
    markers = sorted((Path(out_dir) / "_work" / "_dag").glob("01_keyframes_*.done.json"))
    if not markers:
        raise FileNotFoundError(f"no 01_keyframes_*.done.json markers under {out_dir}/_work/_dag "
                                "(was the pipeline run on this output directory?)")
    dag = markers[-1]
    diags = json.loads(dag.read_text(encoding="utf-8"))["diagnostics"]
    t_of = {d["filename"]: d["time_sec"] for d in diags if d["accepted_3d"]}
    fps = gt["fps"]
    src, dst, rot_err = [], [], []
    R_est, R_gt = [], []
    for im in ims.values():
        if im.name not in t_of:
            raise ValueError(f"image {im.name!r} is in the model but has no accepted keyframe in "
                             f"{dag.name}: the keyframe diagnostics and the model disagree")
        k = int(round(t_of[im.name] * fps))
        k = min(max(k, 0), len(gt["poses"]) - 1)
        g = gt["poses"][k]
        Rg, tg = np.array(g["R"]), np.array(g["t"])
        Re = qvec_to_rotmat(im.qvec)
        src.append(-Re.T @ im.tvec)
        dst.append(-Rg.T @ tg)
        R_est.append(Re)
        R_gt.append(Rg)
    src, dst = np.array(src), np.array(dst)
    s, R, t = umeyama_sim3(src, dst)
    aligned = s * src @ R.T + t
    ate = np.linalg.norm(aligned - dst, axis=1)
    extent = float(np.linalg.norm(dst.max(axis=0) - dst.min(axis=0)))
    for Re, Rg in zip(R_est, R_gt):
        # estimated cam-from-world composed with the alignment: R_cam(est) * R^T vs R_gt
        rot_err.append(np.degrees(np.linalg.norm(so3_log((Re @ R.T) @ Rg.T))))
    f_true = gt["K"][0][0]
    f_est = [c.params[0] for c in cams.values()]
    xyz = np.array([p.xyz for p in pts.values()])
    P = s * xyz @ R.T + t
    if gt.get("faces"):
        d = point_to_quads(P, gt["faces"])
    elif gt.get("mesh_ply"):  # e.g. sim3d's gt_mesh.ply
        import trimesh
        mesh = trimesh.load(gt["mesh_ply"], force="mesh", process=False)
        d = np.abs(trimesh.proximity.signed_distance(mesh, P)) if len(P) else np.array([np.nan])
    else:
        d = np.array([np.nan])
    ate_rmse = float(np.sqrt(np.mean(ate ** 2))) if len(ate) else float("nan")
    # A zero-extent trajectory has no scale to normalise by; report infinity, not a crash.
    ate_pct = float("inf") if extent == 0.0 else float(100 * ate_rmse / extent)
    return {
        "registered": len(ims), "keyframes": len(t_of), "points": len(pts), "sim3_scale": s,
        "ate_rmse": ate_rmse, "ate_rmse_pct_of_extent": ate_pct,
        "rot_err_deg_median": float(np.median(rot_err)), "rot_err_deg_max": float(np.max(rot_err)),
        "focal_err_pct_median": float(100 * np.median(np.abs(np.array(f_est) - f_true)) / f_true),
        "point_surface_err_median": float(np.nanmedian(d)), "point_surface_err_p90": float(np.nanpercentile(d, 90)),
        "trajectory_extent": extent,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("gt_json")
    ap.add_argument("--model", default="_work/sfm/sparse_rs_refined")
    a = ap.parse_args()
    print(json.dumps(evaluate(Path(a.out_dir), Path(a.gt_json), a.model), indent=2))
