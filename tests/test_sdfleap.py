# SPDX-License-Identifier: Apache-2.0
"""SDFleap scan export (one shared PINHOLE camera, text model, alpha masks) and mesh import (agreement gate,
provenance).  SDFleap itself is not run (Linux + CUDA + 24 GB)."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from test_completion import H, W, scene  # noqa: F401  (fixture)

from vid2sfm.colmap_io import write_colmap_binary_model
from vid2sfm.completion import GENERATED, OBSERVED
from vid2sfm.geometry import qvec_to_rotmat
from vid2sfm.sdfleap import (cluster_decimate, common_camera, export_sdfleap_scan, import_sdfleap, memmap_ply,
                             pinhole_k, ply_header, read_text_model, write_single_camera_model)


def _consistent_model(store, out: Path, cameras=None):
    """Write <out>/sparse with 2D observations projected from the 3D points (as SfM would), and keyframes."""
    cams = cameras or store.cameras
    for im in store.images.values():
        im.xys, im.point3D_ids = np.zeros((0, 2)), np.zeros(0, np.int64)
    for p in store.points3D.values():
        idxs = []
        for iid in p.image_ids:
            im = store.images[int(iid)]
            K = pinhole_k("PINHOLE", cams[im.camera_id].params)
            x = K @ (qvec_to_rotmat(im.qvec) @ p.xyz + im.tvec)
            idxs.append(len(im.xys))
            im.xys = np.vstack([im.xys, x[:2] / x[2]])
            im.point3D_ids = np.append(im.point3D_ids, p.point3D_id)
        p.point2D_idxs = np.array(idxs, np.uint32)
    store.cameras = cams
    write_colmap_binary_model(out / "sparse", cams, store.images, store.points3D)
    kf = out / "_work" / "keyframes"
    kf.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for im in store.images.values():
        cv2.imwrite(str(kf / im.name), rng.integers(0, 255, (H, W, 3), dtype=np.uint8))
    store.keyframes_dir = str(kf)


def test_two_focal_lengths_become_one_camera_with_exactly_moved_observations(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    (src / "cameras.txt").write_text(f"1 PINHOLE {W} {H} 400 400 160 120\n2 PINHOLE {W} {H} 404 403 161 119\n")
    X = np.array([0.3, -0.2, 4.0])
    pose = "1 0 0 0 0.1 0 0"  # qw qx qy qz tx ty
    lines = []
    for iid, cid in ((1, 1), (2, 2)):
        K = pinhole_k("PINHOLE", np.array([400, 400, 160, 120] if cid == 1 else [404, 403, 161, 119], float))
        x = K @ (X + [0.1, 0, 0])
        lines += [f"{iid} {pose} {cid} kf_{iid}.png", f"{x[0] / x[2]} {x[1] / x[2]} 7"]
    (src / "images.txt").write_text("\n".join(lines) + "\n")
    (src / "points3D.txt").write_text("7 0.3 -0.2 4.0 200 200 200 0.1 1 0 2 0\n")
    cams, _, _ = read_text_model(src)
    K, w, h = common_camera(cams)
    assert (K[0, 0], K[1, 1]) == (404, 403) and (w, h) == (W, H)
    Hs = {cid: K @ np.linalg.inv(pinhole_k(m, p)) for cid, (m, _w, _h, p) in cams.items()}
    write_single_camera_model(src, tmp_path / "out", K, w, h, Hs)
    c2, pairs, pts = read_text_model(tmp_path / "out")
    assert list(c2) == [1] and len(pts) == 1
    x_true = K @ (X + [0.1, 0, 0])
    for pose_line, obs in pairs:
        assert pose_line.split()[8] == "1"
        np.testing.assert_allclose([float(t) for t in obs.split()[:2]], x_true[:2] / x_true[2], atol=1e-5)


def test_export_writes_a_scan_sdfleap_can_read(scene, tmp_path):  # noqa: F811
    out = tmp_path / "out"
    _consistent_model(scene, out)
    doc = export_sdfleap_scan(scene, out)
    scan = Path(doc["scan"])
    cams, pairs, pts = read_text_model(scan / "sparse" / "0")
    assert list(cams) == [1] and cams[1][0] == "PINHOLE"                     # SDFleap: one undistorted camera
    assert len(pairs) == 3 and len(pts) == len(scene.points3D)
    assert sorted(p.name for p in (scan / "images").iterdir()) == sorted(" ".join(pl.split()[9:]) for pl, _ in pairs)
    assert doc["config"] == "large.json" and doc["masked_images"] == 0
    K = pinhole_k(cams[1][0], cams[1][3])
    for pose_line, obs in pairs:                                              # observations match the poses
        f = pose_line.split()
        R, t = qvec_to_rotmat(np.array(f[1:5], float)), np.array(f[5:8], float)
        o = np.array(obs.split(), dtype=object).reshape(-1, 3)
        pid = int(o[0, 2])
        p = next(q for q in pts if int(q.split()[0]) == pid).split()
        x = K @ (R @ np.array(p[1:4], float) + t)
        np.testing.assert_allclose(o[0, :2].astype(float), x[:2] / x[2], atol=1e-3)
    assert "reconstruct.py" in doc["command"] and json.loads((out / "sdfleap" / "scan.json").read_text())
    import zipfile                                                            # what sdfleap_remote.py unpacks
    names = set(zipfile.ZipFile(doc["archive"]).namelist())
    assert {"sparse/0/cameras.txt", "sparse/0/images.txt", "sparse/0/points3D.txt"} <= names
    assert {f"images/{p.name}" for p in (scan / "images").iterdir()} <= names


def test_turntable_masks_become_alpha_in_the_scan_camera(scene, tmp_path):  # noqa: F811
    out = tmp_path / "out"
    _consistent_model(scene, out)
    cut = out / "_work" / "masks" / "rgba_cutouts"
    cut.mkdir(parents=True)
    for im in scene.images.values():
        a = np.zeros((H, W, 4), np.uint8)
        a[60:180, 100:220, 3] = 255
        cv2.imwrite(str(cut / im.name), a)
    doc = export_sdfleap_scan(scene, out)
    assert doc["config"] == "object_masked.json" and doc["masked_images"] == 3
    img = cv2.imread(str(next((Path(doc["scan"]) / "images").iterdir())), cv2.IMREAD_UNCHANGED)
    assert img.shape[2] == 4
    assert img[120, 160, 3] == 255 and img[10, 10, 3] == 0                    # pinhole camera: same pixels


def test_import_labels_poisson_closure_and_rejects_a_foreign_mesh(scene, tmp_path):  # noqa: F811
    out = tmp_path / "out"
    v = np.vstack([scene.mesh_vertices, [[0.0, 0.0, 4.3], [0.05, 0.0, 4.3], [0.0, 0.05, 4.3]]])
    f = np.vstack([scene.mesh_faces, [[len(v) - 3, len(v) - 2, len(v) - 1]]])
    import trimesh

    trimesh.Trimesh(v, f, process=False).export(tmp_path / "mesh.ply")
    res = import_sdfleap(scene, out, tmp_path / "mesh.ply", resolution=48)
    assert res["status"] == "done" and res["agreement"]["within_tolerance"] > 0.9
    from test_completion import _read_provenance_ply
    rec = _read_provenance_ply(Path(res["labelled_mesh"]))
    assert set(rec["p"][:-3]) == {OBSERVED} and list(rec["p"][-3:]) == [GENERATED] * 3
    trimesh.Trimesh(v + [3.0, 0, 0], f, process=False).export(tmp_path / "far.ply")   # another frame
    assert import_sdfleap(scene, out, tmp_path / "far.ply", resolution=48)["status"] == "rejected"


def test_an_oversized_mesh_is_decimated_from_disk_and_still_agrees(scene, tmp_path):  # noqa: F811
    import trimesh

    v, f = scene.mesh_vertices, scene.mesh_faces
    for _ in range(5):
        v, f = trimesh.remesh.subdivide(v, f)
    cell = float(np.ptp(v, axis=0).max()) / 32
    trimesh.Trimesh(v, f, process=False).export(tmp_path / "dense.ply")
    _, nv, nf, plain = ply_header(tmp_path / "dense.ply")
    assert plain and nv == len(v) and nf == len(f)
    mv, mf = memmap_ply(tmp_path / "dense.ply")
    assert np.allclose(mv, v, atol=1e-6) and np.array_equal(mf["i"], f)
    dv, df = cluster_decimate(mv, mf, cell, v.min(0), chunk=1000)   # chunking must not change the result
    dv2, df2 = cluster_decimate(v, f, cell, v.min(0))
    assert np.allclose(dv, dv2) and np.array_equal(df, df2)
    assert len(df) < len(f) / 2 and df.min() >= 0 and df.max() < len(dv)
    from scipy.spatial import cKDTree
    assert cKDTree(v).query(dv)[0].max() < cell * np.sqrt(3)            # every cluster centre stays near the surface
    res = import_sdfleap(scene, tmp_path / "out", tmp_path / "dense.ply", resolution=48, max_faces=len(f) // 8)
    assert res["status"] == "done" and res["decimation"]["decimated"]
    assert res["faces"] <= len(f) // 8 and res["agreement"]["within_tolerance"] > 0.9
    assert res["agreement"]["measured_on"] == "full-resolution vertices"
