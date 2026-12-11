# SPDX-License-Identifier: Apache-2.0
"""VGGT-Omega inside Grog3D, tied to the SfM model.  Numpy only at import time: `prepare` copies this file into
views.zip and it runs on the GPU VM inside Grog3D's own environment, where vid2sfm is not installed.

Grog3D (github.com/facebookresearch/grog3d) runs VGGT-Omega on the views and conditions its flow models on the
predicted points.  `grog3d.inference.run` calls `prepare_scene`, which returns a mutable Scene: VGGT's per-view
depth, confidence and cameras (`Geometry`), the points unprojected into camera 0's frame, and the cube around them.
The driver (`python grog3d_vggt.py ...`) wraps that function, without changing Grog3D:

* it always saves VGGT's geometry (`vggt_geometry.npz`).  Every SfM point has a known pixel in each view that
  saw it, so VGGT's 3D point at that pixel pairs with the SfM point exactly, and the import fits the similarity
  on those pairs instead of guessing nearest neighbours by ICP;
* with --ground (experimental, not recommended) it swaps VGGT's cameras for the SfM poses (camera 0's frame, in
  VGGT's scale) and the SfM intrinsics, and refits each view's depth map (scale and offset) to the SfM depths
  it saw; the mesh then comes back in the SfM reference camera's frame up to one recorded scale
  (`grounding.json`).  Measured on the office clip: Grog3D received the corrected points but generated almost
  no surface for the two views whose points moved most; its flow models also read VGGT's camera tokens and
  the image features, which still describe VGGT's own geometry.

Pixel conventions: SfM intrinsics are COLMAP's (pixel centres at +0.5); Grog3D resizes each view to 512 rows
(bilinear, align_corners=False) and unprojects at integer grid indices, so grid = colmap * scale - 0.5.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

CONF_THRESHOLD = 2.0  # grog3d.config.CONF_THRESHOLD: raw VGGT confidence at or below this is dropped
IMAGE_HEIGHT = 512    # grog3d.config.IMAGE_HEIGHT
PATCH_SIZE = 16       # grog3d.config.PATCH_SIZE


def umeyama(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Least-squares similarity dst ~ s R src + t (Umeyama 1991)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    var = (a ** 2).sum() / len(src)
    s = float(np.trace(np.diag(S) @ D) / var) if var > 0 else 1.0
    return s, R, mu_d - s * R @ mu_s


def grid_size(width: int, height: int) -> Tuple[int, int]:
    """(W, H) of Grog3D's VGGT input for a width x height view (`encoders.resized_width`)."""
    w = max(PATCH_SIZE, round(IMAGE_HEIGHT * width / height / PATCH_SIZE) * PATCH_SIZE)
    return int(w), IMAGE_HEIGHT


def grid_intrinsics(K: np.ndarray, width: int, height: int, W: int, H: int) -> np.ndarray:
    """A COLMAP-convention K of a width x height view, on Grog3D's W x H index grid."""
    sx, sy = W / width, H / height
    Kg = np.array(K, np.float64).copy()
    Kg[0, 0] *= sx
    Kg[1, 1] *= sy
    Kg[0, 2] = K[0, 2] * sx - 0.5
    Kg[1, 2] = K[1, 2] * sy - 0.5
    return Kg


def bilinear(img: np.ndarray, uv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bilinear samples of an (H, W) map at index coordinates `uv` and whether all four taps were inside."""
    H, W = img.shape
    x, y = uv[:, 0], uv[:, 1]
    ok = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (y >= 0) & (x <= W - 1) & (y <= H - 1)
    x0 = np.clip(np.floor(np.where(ok, x, 0)).astype(int), 0, W - 2)
    y0 = np.clip(np.floor(np.where(ok, y, 0)).astype(int), 0, H - 2)
    fx, fy = np.where(ok, x, 0) - x0, np.where(ok, y, 0) - y0
    v = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
         + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
    return np.where(ok, v, np.nan), ok


def _project(Kg: np.ndarray, R: np.ndarray, t: np.ndarray, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    Xc = X @ R.T + t
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.column_stack([Kg[0, 0] * Xc[:, 0] / z + Kg[0, 2], Kg[1, 1] * Xc[:, 1] / z + Kg[1, 2]])
    return uv, z


def _view_samples(geom: Dict[str, np.ndarray], sfm: Dict[str, np.ndarray], i: int):
    """For view i: (SfM point indices, grid uv, SfM depth in view i, VGGT depth there, VGGT confidence there),
    restricted to points VGGT is confident about."""
    depth, conf = geom["depth"][i].astype(np.float64), geom["confidence"][i].astype(np.float64)
    H, W = depth.shape
    w, h = (int(x) for x in sfm["size"])
    Kg = grid_intrinsics(sfm["K"][i], w, h, W, H)
    pts = sfm["obs_point"][sfm["obs_view"] == i]
    uv, z = _project(Kg, sfm["R"][i], sfm["t"][i], sfm["xyz"][pts])
    d, ok = bilinear(depth, uv)
    c, _ = bilinear(conf, uv)
    keep = ok & (z > 0) & np.isfinite(d) & (d > 0) & (c > float(geom.get("conf_threshold", CONF_THRESHOLD)))
    return pts[keep], uv[keep], z[keep], d[keep], c[keep], Kg


def vggt_points(geom: Dict[str, np.ndarray], i: int, uv: np.ndarray, d: np.ndarray) -> np.ndarray:
    """VGGT's points at grid pixels `uv` of view i with depth `d`, in camera 0's frame (Grog3D's output frame,
    `utils.points.observations` without the fp16 round trip)."""
    E, K, E0 = geom["extrinsics"][i].astype(np.float64), geom["intrinsics"][i].astype(np.float64), \
        geom["extrinsics"][0].astype(np.float64)
    cam = np.column_stack([(uv[:, 0] - K[0, 2]) * d / K[0, 0], (uv[:, 1] - K[1, 2]) * d / K[1, 1], d])
    world = (cam - E[:, 3]) @ E[:, :3]           # R^T (c - t)
    return world @ E0[:, :3].T + E0[:, 3]


def view_points(geom: Dict[str, np.ndarray], i: int, step: int = 2) -> np.ndarray:
    """All of view i's confident VGGT points (every `step`-th pixel) in camera 0's frame."""
    depth = geom["depth"][i].astype(np.float64)
    H, W = depth.shape
    ys, xs = np.mgrid[0:H:step, 0:W:step]
    ok = geom["confidence"][i][ys, xs].astype(np.float64) > float(geom.get("conf_threshold", CONF_THRESHOLD))
    uv = np.column_stack([xs[ok], ys[ok]]).astype(np.float64)
    return vggt_points(geom, i, uv, depth[ys, xs][ok])


def correspondences(geom: Dict[str, np.ndarray], sfm: Dict[str, np.ndarray]
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(VGGT points in camera 0's frame, the matching SfM points in the SfM reference camera's frame, view index)
    for every confident SfM observation in the views."""
    R0, t0 = sfm["R"][0], sfm["t"][0]
    src, dst, vid = [], [], []
    for i in range(len(sfm["R"])):
        pts, uv, _z, d, _c, _ = _view_samples(geom, sfm, i)
        if not len(pts):
            continue
        src.append(vggt_points(geom, i, uv, d))
        dst.append(sfm["xyz"][pts] @ R0.T + t0)
        vid.append(np.full(len(pts), i))
    if not src:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, int)
    return np.vstack(src), np.vstack(dst), np.concatenate(vid)


def robust_similarity(src: np.ndarray, dst: np.ndarray, threshold: float = 0.03, trials: int = 500,
                      seed: int = 0) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """RANSAC over minimal three-pair similarities, then Umeyama on the consensus, re-gathered until it settles.
    VGGT errs over whole regions (a wrong depth layer, a misplaced view), so a trimmed least-squares start can
    be dragged off; a consensus of exact pairs is not.  An inlier lies within `threshold` times the median
    spread of `dst`.  Returns s, R, t and the residuals of all pairs."""
    n = len(src)
    if n < 3:
        raise ValueError("need at least three correspondences")
    tol = threshold * float(np.median(np.linalg.norm(dst - dst.mean(0), axis=1)))
    rng = np.random.default_rng(seed)
    best, best_n = None, -1
    for _ in range(trials):
        k = rng.choice(n, 3, replace=False)
        a = src[k[1:]] - src[k[0]]
        if np.linalg.norm(np.cross(a[0], a[1])) < 1e-12 * max(1.0, float(np.abs(a).max()) ** 2):
            continue  # collinear sample
        s, R, t = umeyama(src[k], dst[k])
        if not np.isfinite(s) or s <= 0:
            continue
        inl = np.linalg.norm(s * src @ R.T + t - dst, axis=1) <= tol
        if inl.sum() > best_n:
            best, best_n = inl, int(inl.sum())
    keep = best if best is not None and best_n >= 3 else np.ones(n, bool)
    for _ in range(10):
        s, R, t = umeyama(src[keep], dst[keep])
        new = np.linalg.norm(s * src @ R.T + t - dst, axis=1) <= tol
        if new.sum() < 3 or np.array_equal(new, keep):
            break
        keep = new
    return s, R, t, np.linalg.norm(s * src @ R.T + t - dst, axis=1)


def _affine_depth(d: np.ndarray, target: np.ndarray, trim: float = 0.8, iters: int = 10) -> Tuple[float, float]:
    a, b = float(np.median(target / d)), 0.0
    keep = np.ones(len(d), bool)
    for _ in range(iters):
        A = np.column_stack([d[keep], np.ones(int(keep.sum()))])
        (a_new, b_new), *_ = np.linalg.lstsq(A, target[keep], rcond=None)
        res = np.abs(a_new * d + b_new - target)
        new = res <= np.quantile(res, trim)
        a, b = float(a_new), float(b_new)
        if new.sum() < 3 or np.array_equal(new, keep):
            break
        keep = new
    return a, b


def ground_geometry(geom: Dict[str, np.ndarray], sfm: Dict[str, np.ndarray], min_obs: int = 20
                    ) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """VGGT geometry with the SfM cameras (camera 0's frame, scaled by s into VGGT's units) and each view's depth
    refitted to the SfM depths: depth' = a_i depth + b_i (scale only when a view sees fewer than `min_obs`
    confident SfM points, or when the affine fit is implausible).  Returns the new geometry and a report;
    report["scale"] is s, VGGT units per SfM unit, so output = s * (SfM reference camera frame)."""
    V = len(sfm["R"])
    samples = [_view_samples(geom, sfm, i) for i in range(V)]
    ratios = np.concatenate([d / z for (_p, _uv, z, d, _c, _K) in samples if len(z)] or [np.zeros(0)])
    if len(ratios) < 3:
        raise ValueError("fewer than three confident SfM observations in the views: cannot ground")
    s = float(np.median(ratios))
    R0, t0 = sfm["R"][0], sfm["t"][0]
    depth = np.array(geom["depth"], np.float32).copy()
    extr = np.zeros((V, 3, 4))
    intr = np.zeros((V, 3, 3))
    views = []
    for i, (pts, _uv, z, d, _c, Kg) in enumerate(samples):
        Ri0 = sfm["R"][i] @ R0.T
        extr[i, :, :3] = Ri0
        extr[i, :, 3] = s * (sfm["t"][i] - Ri0 @ t0)
        intr[i] = Kg
        target = s * z
        rec: Dict[str, object] = {"observations": int(len(pts)),
                                  "vggt_focal_over_sfm": float(geom["intrinsics"][i][0, 0] / Kg[0, 0])}
        if len(pts) >= min_obs:
            a, b = _affine_depth(d, target)
            if not (0.2 < a < 5.0) or not np.isfinite(b) or abs(b) > 2.0 * float(np.median(target)):
                a, b = float(np.median(target / d)), 0.0
                rec["fit"] = "scale (affine implausible)"
            else:
                rec["fit"] = "affine"
        elif len(pts):
            a, b, rec["fit"] = float(np.median(target / d)), 0.0, "scale (few observations)"
        else:
            a, b, rec["fit"] = 1.0, 0.0, "none (no observations)"
        if len(pts):
            rec["rel_error_before"] = float(np.median(np.abs(d - target) / target))
            rec["rel_error_after"] = float(np.median(np.abs(a * d + b - target) / target))
        rec.update({"a": a, "b": b})
        dep = depth[i]
        valid = np.isfinite(dep) & (dep > 0)
        dep[valid] = np.maximum(a * dep[valid] + b, 1e-6 * max(abs(a), 1e-12))
        views.append(rec)
    out = dict(geom)
    out.update({"depth": depth, "extrinsics": extr.astype(np.float32), "intrinsics": intr.astype(np.float32)})
    report = {"scale": s, "frame": "s * SfM reference camera frame (OpenCV axes)", "views": views,
              "observations": int(len(ratios))}
    return out, report


# --------------------------------------------------------------------------- driver (on the GPU VM)

def _load_sfm(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """grog3d_vggt.py --views DIR --out DIR --weights DIR [--seed S] [--ground] [-- grog3d options]"""
    import argparse
    import dataclasses

    ap = argparse.ArgumentParser(description="Run Grog3D with VGGT-Omega's geometry saved, optionally grounded "
                                             "on the SfM cameras.")
    ap.add_argument("--views", required=True, help="the unpacked views.zip (views.json, images, sfm_views.npz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ground", action="store_true")
    a, rest = ap.parse_known_args(argv)
    rest = [x for x in rest if x != "--"]
    views = Path(a.views)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((views / "views.json").read_text())
    images = [str(views / f) for f in meta["files"]]
    sfm = _load_sfm(views / "sfm_views.npz") if (views / "sfm_views.npz").is_file() else None
    if a.ground and sfm is None:
        raise SystemExit("--ground needs sfm_views.npz in the views folder (re-run vid2sfm.grog3d prepare)")

    import torch
    import grog3d.inference.run as grun
    from grog3d.inference.gravity import estimate_gravity_frame
    from grog3d.utils.points import fit_cube, observations

    original = grun.prepare_scene

    def prepare_scene(models, paths, *args, **kwargs):
        scene = original(models, paths, *args, **kwargs)
        g = scene.geometry
        geom = {"depth": g.depth.float().cpu().numpy(), "confidence": g.confidence.float().cpu().numpy(),
                "extrinsics": g.extrinsics.float().cpu().numpy(), "intrinsics": g.intrinsics.float().cpu().numpy(),
                "conf_threshold": np.float32(CONF_THRESHOLD)}
        np.savez_compressed(out / "vggt_geometry.npz", **{**geom, "depth": geom["depth"].astype(np.float16),
                                                           "confidence": geom["confidence"].astype(np.float16)})
        if not a.ground:
            return scene
        new, report = ground_geometry(geom, sfm)
        dev, dt = g.depth.device, g.depth.dtype
        ng = dataclasses.replace(g, depth=torch.from_numpy(new["depth"]).to(dev, dt),
                                 extrinsics=torch.from_numpy(new["extrinsics"]).to(dev, g.extrinsics.dtype),
                                 intrinsics=torch.from_numpy(new["intrinsics"]).to(dev, g.intrinsics.dtype))
        gravity = bool(args[0]) if args else bool(kwargs.get("gravity", False))
        frame = estimate_gravity_frame(ng)[0] if gravity else None
        view_points, confidence = observations(ng, frame=frame)
        cube, cube_points = fit_cube(view_points)
        report["cube_side_before"] = float(scene.cube.side)
        report["cube_side_after"] = float(cube.side)
        (out / "grounding.json").write_text(json.dumps(report, indent=2))
        print(f"[vid2sfm] grounded on {len(sfm['R'])} SfM cameras: scale {report['scale']:.4g} VGGT units per SfM "
              f"unit, {report['observations']} observations", flush=True)
        return dataclasses.replace(scene, geometry=ng, frame=frame, view_points=view_points,
                                   confidence=confidence, cube=cube, cube_points=cube_points)

    grun.prepare_scene = prepare_scene
    grun.main([*images, "--out", str(out), "--weights", a.weights, "--seed", str(a.seed), *rest])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
