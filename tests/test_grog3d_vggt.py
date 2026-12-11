# SPDX-License-Identifier: Apache-2.0
"""VGGT-Omega geometry inside Grog3D: exact-correspondence registration and SfM grounding.

Grog3D is not run.  Synthetic "VGGT" output is rendered from the test room the way Grog3D's VGGT stage would hand
it over: per-view depth on the 512-row-style index grid (64 rows here), confidence, and cameras in camera 0's frame
in other units.  The grounding test then corrupts it the ways VGGT errs (per-view depth scale and offset, relative
pose, focal length) and checks that the SfM cameras put every point back."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_completion import _read_provenance_ply, scene  # noqa: F401  (fixture)
from test_grog3d import K_UNITS, TILT_DEG, _rot, posed  # noqa: F401  (fixture)

from vid2sfm.completion import CONFLICT, GENERATED
from vid2sfm.grog3d import import_grog3d, prepare_grog3d, select_views, sfm_views
from vid2sfm.grog3d_vggt import correspondences, ground_geometry, grid_intrinsics, grid_size, robust_similarity


def _render_depth(V, F, Kg, R, t, H, W):
    """Camera-z depth of the first hit along each grid pixel's ray (NaN on a miss); Moeller-Trumbore."""
    ys, xs = np.mgrid[0:H, 0:W].astype(float)
    dc = np.stack([(xs - Kg[0, 2]) / Kg[0, 0], (ys - Kg[1, 2]) / Kg[1, 1], np.ones_like(xs)], -1).reshape(-1, 3)
    d = dc @ R                      # R^T d: world direction with unit camera z, so the hit parameter is the depth
    o = -R.T @ t
    best = np.full(len(d), np.inf)
    for f in F:
        v0, v1, v2 = V[f]
        e1, e2 = v1 - v0, v2 - v0
        p = np.cross(d, e2)
        det = p @ e1
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = o - v0
        u = (p @ s) * inv
        q = np.cross(s, e1)
        v = (d @ q) * inv
        tt = (q @ e2) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (tt > 1e-9)
        best = np.where(hit & (tt < best), tt, best)
    return np.where(np.isfinite(best), best, np.nan).reshape(H, W)


def _fake_vggt(store, sfm, k, rows=64, depth_err=None, pose_err_deg=0.0, focal_err=1.0):
    """VGGT-style geometry of the views in `sfm`: camera 0's frame is k * (SfM reference camera frame)."""
    w, h = (int(x) for x in sfm["size"])
    W, H = int(round(rows * w / h)), rows
    R0, t0 = sfm["R"][0], sfm["t"][0]
    depth, extr, intr = [], [], []
    for i in range(len(sfm["R"])):
        Kg = grid_intrinsics(sfm["K"][i], w, h, W, H)
        d = k * _render_depth(store.mesh_vertices, store.mesh_faces, Kg, sfm["R"][i], sfm["t"][i], H, W)
        depth.append(depth_err(i, d) if depth_err else d)
        Ri0 = sfm["R"][i] @ R0.T
        Rerr = _rot([0.3, 1, 0.2], pose_err_deg) if i else np.eye(3)
        extr.append(np.hstack([Rerr @ Ri0, (k * (sfm["t"][i] - Ri0 @ t0))[:, None]]))
        Kv = Kg.copy()
        Kv[0, 0] *= focal_err
        Kv[1, 1] *= focal_err
        intr.append(Kv)
    depth = np.array(depth)
    return {"depth": depth, "confidence": np.full_like(depth, 5.0), "extrinsics": np.array(extr),
            "intrinsics": np.array(intr), "conf_threshold": np.float32(2.0)}


def _ref_frame(store, sfm):
    P = np.array([p.xyz for p in store.points3D.values()])
    return P @ sfm["R"][0].T + sfm["t"][0]


def test_grid_matches_grog3d_resize():
    assert grid_size(1080, 1920) == (288, 512)            # portrait phone frame, 16-px patches
    assert grid_size(1920, 1080) == (912, 512)
    K = np.array([[1000.0, 0, 540], [0, 1000.0, 960], [0, 0, 1]])
    Kg = grid_intrinsics(K, 1080, 1920, 288, 512)
    # the image centre (COLMAP 540, 960) lands on the grid centre in index coordinates
    assert Kg[0, 2] == pytest.approx(288 / 2 - 0.5) and Kg[1, 2] == pytest.approx(512 / 2 - 0.5)


def test_vggt_pairs_give_the_similarity_without_the_mesh(scene):  # noqa: F811
    ids = select_views(scene, 4)
    sfm = sfm_views(scene, ids)
    geom = _fake_vggt(scene, sfm, K_UNITS)
    src, dst, vid = correspondences(geom, sfm)
    # observations at the frame border (bilinear needs all four taps) or off the grid drop out
    assert len(src) > 0.6 * len(sfm["obs_view"]) and set(vid) == set(range(len(ids)))
    s, R, t, res = robust_similarity(src, dst)
    assert s == pytest.approx(1 / K_UNITS, rel=1e-3) and np.degrees(np.arccos((np.trace(R) - 1) / 2)) < 0.05
    assert np.median(res) < 1e-3
    # the middle fifth of every view badly wrong (VGGT errs in regions, not in independent pixels); the
    # observations cluster there, so about 37 % of the pairs are outliers: the consensus fit still holds
    W = geom["depth"].shape[2]
    geom["depth"][:, :, int(0.4 * W):int(0.6 * W)] *= 1.6
    s2, R2, _, _ = robust_similarity(*correspondences(geom, sfm)[:2])
    assert s2 == pytest.approx(1 / K_UNITS, rel=0.01) and np.degrees(np.arccos(min(1, (np.trace(R2) - 1) / 2))) < 0.5


def test_grounding_puts_vggt_points_on_the_sfm_points(scene):  # noqa: F811
    ids = select_views(scene, 4)
    sfm = sfm_views(scene, ids)
    geom = _fake_vggt(scene, sfm, K_UNITS, depth_err=lambda i, d: d * (1 + 0.15 * i) + 0.05 * i,
                      pose_err_deg=4.0, focal_err=1.08)
    X = _ref_frame(scene, sfm)
    src, dst, _ = correspondences(geom, sfm)
    s, R, t, before = robust_similarity(src, dst)
    new, report = ground_geometry(geom, sfm)
    src2, dst2, _ = correspondences(new, sfm)
    err = np.linalg.norm(src2 - report["scale"] * dst2, axis=1) / report["scale"]
    assert np.median(err) < 1e-3 and np.median(before) > 20 * np.median(err)
    assert report["scale"] == pytest.approx(K_UNITS * np.median([1 + 0.15 * i for i in range(len(ids))]), rel=0.3)
    for v in report["views"]:
        assert v["fit"] == "affine" and v["rel_error_after"] < 1e-3
    assert report["views"][0]["vggt_focal_over_sfm"] == pytest.approx(1.08)
    assert len(X) == len(scene.points3D)


def test_vggt_registration_on_import_ignores_the_mesh_and_reports_its_tilt(posed, tmp_path):  # noqa: F811
    """Grog3D's mesh tilted against its own VGGT points: the pairs fix the frame, ICP only reports the tilt."""
    store, cmd, V, n0, _ = posed
    out = tmp_path / "out"
    views = prepare_grog3d(store, out, 4)
    work = out / "completion" / "grog3d"
    with np.load(work / "sfm_views.npz") as z:
        sfm = {k: z[k] for k in z.files}
    remote = tmp_path / "remote"
    remote.mkdir()
    tool, gt = cmd.split('"')[3], cmd.split('"')[-2]
    subprocess.run([sys.executable, tool, *map(str, views), "--out", str(remote), "--gt", gt], check=True)
    np.savez(remote / "vggt_geometry.npz", **_fake_vggt(store, sfm, K_UNITS))
    res = import_grog3d(store, out, remote / "single_repaired.ply", resolution=48, n_frames=0)
    fit = res["registration"]
    assert res["status"] == "done" and fit["method"] == "vggt correspondences"
    assert fit["scale"] == pytest.approx(1 / K_UNITS, rel=1e-3) and fit["pair_inliers"] > 0.95
    assert fit["icp_refinement_deg"] == pytest.approx(TILT_DEG, abs=0.15)


def test_grounded_mesh_needs_no_registration(posed, tmp_path):  # noqa: F811
    store, _, V, n0, _ = posed
    out = tmp_path / "out"
    prepare_grog3d(store, out, 4)
    with np.load(out / "completion" / "grog3d" / "sfm_views.npz") as z:
        sfm = {k: z[k] for k in z.files}
    s = 0.61
    mesh_v = s * (V @ sfm["R"][0].T + sfm["t"][0])          # what a grounded run returns
    import trimesh

    remote = tmp_path / "remote"
    remote.mkdir()
    F = np.vstack([store.mesh_faces, [[n0, n0 + 1, n0 + 2]], [[n0 + 3, n0 + 4, n0 + 5]]])
    trimesh.Trimesh(mesh_v, F, process=False).export(remote / "single_repaired.ply")
    (remote / "grounding.json").write_text(json.dumps({"scale": s}))
    res = import_grog3d(store, out, remote / "single_repaired.ply", resolution=48, n_frames=0)
    fit = res["registration"]
    assert res["status"] == "done" and fit["method"].startswith("grounded")
    assert fit["scale"] == pytest.approx(1 / s) and fit["inlier_fraction"] > 0.95
    assert fit["icp_refinement_deg"] < 0.05
    rec = _read_provenance_ply(Path(res["labelled_mesh"]))
    np.testing.assert_allclose(np.column_stack([rec["x"], rec["y"], rec["z"]]), V, atol=1e-6)
    assert list(rec["p"][n0:]) == [GENERATED] * 3 + [CONFLICT] * 3


def test_views_folder_carries_a_self_contained_driver(posed, tmp_path):  # noqa: F811
    store, *_ = posed
    store_dir = tmp_path / "proj"
    prepare_grog3d(store, store_dir, 4)
    work = store_dir / "completion" / "grog3d"
    for name in ("views.json", "sfm_views.npz", "grog3d_vggt.py"):
        assert (work / name).is_file()
    alone = tmp_path / "vm"
    alone.mkdir()
    (alone / "grog3d_vggt.py").write_bytes((work / "grog3d_vggt.py").read_bytes())
    r = subprocess.run([sys.executable, "-I", str(alone / "grog3d_vggt.py"), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--ground" in r.stdout          # imports nothing from vid2sfm
    with np.load(work / "sfm_views.npz") as z:
        assert z["K"].shape[0] == len(json.loads((work / "views.json").read_text())["files"])
