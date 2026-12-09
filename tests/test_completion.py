# SPDX-License-Identifier: Apache-2.0
"""Scan-completion hand-off: observation volume semantics, posed-frame convention, provenance of generated geometry."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from vid2sfm.colmap_io import BinCamera, BinImage, BinPoint3D
from vid2sfm.completion import (CONFLICT, FREE, GENERATED, OBSERVED, OCCUPIED, UNKNOWN, complete_scene,
                                read_observation_volume)
from vid2sfm.geometry import rotmat_to_qvec
from vid2sfm.scene import MutableSceneStore

F, W, H = 400.0, 320, 240
PLATE = 0.3  # occluder half-size at z = 3
CAM_X = (-0.2, 0.0, 0.2)


def _quad(x0, x1, y0, y1, z0, z1, axis):
    """Two triangles spanning an axis-aligned rectangle (axis = the constant coordinate)."""
    if axis == "z":
        v = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]]
    else:  # floor, constant y
        v = [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]]
    return np.array(v, float), np.array([[0, 1, 2], [0, 2, 3]])


def _occluded(cam_c, p):
    """Does the segment camera -> p cross the occluder plate (z = 3, |x|,|y| < PLATE) before p?"""
    if p[2] <= 3.0 + 1e-9:
        return False
    t = (3.0 - cam_c[2]) / (p[2] - cam_c[2])
    q = cam_c + t * (p - cam_c)
    return abs(q[0]) < PLATE and abs(q[1]) < PLATE


@pytest.fixture()
def scene(tmp_path: Path) -> MutableSceneStore:
    """Back wall z = 5, floor y = 1 (z 2..5), occluder plate at z = 3; three cameras at z = 0 looking +z."""
    parts = [_quad(-1, 1, -1, 1, 5, 5, "z"), _quad(-1, 1, 1, 1, 2, 5, "y"),
             _quad(-PLATE, PLATE, -PLATE, PLATE, 3, 3, "z")]
    verts, faces, off = [], [], 0
    for v, f in parts:
        verts.append(v)
        faces.append(f + off)
        off += len(v)
    cams = {1: BinCamera(1, 1, W, H, np.array([F, F, W / 2, H / 2]))}
    kf = tmp_path / "kf"
    kf.mkdir()
    images = {}
    centres = {}
    for i, cx in enumerate(CAM_X, start=1):
        C = np.array([cx, 0.0, 0.0])
        R = np.eye(3)
        name = f"kf_{i:03d}.png"
        cv2.imwrite(str(kf / name), np.full((H, W, 3), 40 * i, np.uint8))
        images[i] = BinImage(i, rotmat_to_qvec(R), -R @ C, 1, name, np.zeros((0, 2)), np.zeros(0, np.int64))
        centres[i] = C
    pts = {}
    grid = np.linspace(-0.9, 0.9, 13)
    samples = [np.array([x, y, 5.0]) for x in grid for y in grid] + \
              [np.array([x, 1.0, z]) for x in grid for z in np.linspace(2.1, 4.9, 9)] + \
              [np.array([x, y, 3.0]) for x in np.linspace(-0.25, 0.25, 4) for y in np.linspace(-0.25, 0.25, 4)]
    for pid, p in enumerate(samples, start=1):
        vis = np.array([i for i, c in centres.items() if not _occluded(c, p)], np.uint32)
        if len(vis) >= 2:
            pts[pid] = BinPoint3D(pid, p, np.array([200, 200, 200], np.uint8), 0.1, vis, np.zeros(len(vis), np.uint32))
    st = MutableSceneStore.from_model(cams, images, pts, kf)
    st.mesh_vertices = np.vstack(verts)
    st.mesh_faces = np.vstack(faces)
    st.mesh_colors = np.full((len(st.mesh_vertices), 3), 0.7, np.float32)
    return st


def test_observation_volume_labels_free_occupied_and_occluded_space(scene, tmp_path):
    info = complete_scene(scene, tmp_path / "out", resolution=48, n_frames=0)
    pkg = Path(str(info["package"]))
    vol = read_observation_volume(pkg / "observation_volume.npz")
    lab = vol.label_at(np.array([
        [0.5, 0.5, 5.0],    # back wall
        [0.0, 1.0, 3.6],    # floor
        [0.4, 0.0, 2.5],    # in front of everything, seen through
        [0.0, 0.0, 4.3],    # in the occluder's shadow from every camera
    ]))
    assert lab[0] == OCCUPIED and lab[1] == OCCUPIED
    assert lab[2] == FREE
    assert lab[3] == UNKNOWN
    c = vol.counts()
    assert c["free"] > 0 and c["unknown"] > 0 and c["occupied"] > 0
    meta = json.loads((pkg / "package.json").read_text())
    assert meta["labels"] == {"0": "unknown", "1": "free", "2": "occupied"}
    assert meta["frames"]["count"] == 3 and meta["frames"]["missing_images"] == 0


def _plane_samples(n=60):
    g = np.linspace(-1, 1, n)
    wall = np.array([[x, y, 5.0] for x in g for y in g])
    floor = np.array([[x, 1.0, z] for x in g for z in np.linspace(2, 5, n)])
    p = np.linspace(-PLATE, PLATE, n // 3)
    plate = np.array([[x, y, 3.0] for x in p for y in p])
    return np.vstack([wall, floor, plate])


def test_dense_zbuffer_carves_more_but_respects_occlusion(scene):
    from vid2sfm.completion import build_observation_volume, observed_surface_samples

    surf, _ = observed_surface_samples(scene)
    sparse_only = build_observation_volume(scene, surf, resolution=48)
    scene.dense_points = _plane_samples()
    scene.dense_colors = np.full((len(scene.dense_points), 3), 128, np.uint8)
    dense = build_observation_volume(scene, surf, resolution=48)
    assert dense.counts()["free"] > sparse_only.counts()["free"]
    lab = dense.label_at(np.array([[0.4, 0.0, 2.5], [0.0, 0.0, 4.3]]))
    assert lab[0] == FREE and lab[1] == UNKNOWN


def test_zbuffer_needs_dense_points_not_the_interpolated_mesh(scene):
    """Without a dense cloud the z-buffer must not run on mesh samples (it carves through unreconstructed
    surfaces): the default volume equals the tracks-only volume."""
    from vid2sfm.completion import build_observation_volume, observed_surface_samples

    surf, _ = observed_surface_samples(scene)
    default = build_observation_volume(scene, surf, resolution=40)
    tracks = build_observation_volume(scene, surf, resolution=40, zbuffer_xyz=np.zeros((0, 3)))
    on_mesh = build_observation_volume(scene, surf, resolution=40, zbuffer_xyz=surf)
    assert np.array_equal(default.labels, tracks.labels)
    assert not np.array_equal(on_mesh.labels, tracks.labels)  # the gate is reachable: mesh z-buffer differs


def test_transforms_json_reproduces_colmap_projection(scene, tmp_path):
    info = complete_scene(scene, tmp_path / "out", resolution=32, n_frames=2)
    tj = json.loads((Path(str(info["package"])) / "frames" / "transforms.json").read_text())
    assert len(tj["frames"]) == 2  # evenly spaced subset
    X = np.array([0.4, -0.3, 4.0])
    for fr in tj["frames"]:
        assert (Path(str(info["package"])) / "frames" / fr["file_path"]).is_file()
        im = scene.images[fr["colmap_image_id"]]
        from vid2sfm.geometry import qvec_to_rotmat

        Xc = qvec_to_rotmat(im.qvec) @ X + im.tvec
        uv_colmap = np.array([F * Xc[0] / Xc[2] + W / 2, F * Xc[1] / Xc[2] + H / 2])
        w2c_gl = np.linalg.inv(np.array(fr["transform_matrix"]))
        Xg = w2c_gl[:3, :3] @ X + w2c_gl[:3, 3]          # OpenGL: y up, z back
        uv_gl = np.array([fr["fl_x"] * Xg[0] / -Xg[2] + fr["cx"], fr["fl_y"] * -Xg[1] / -Xg[2] + fr["cy"]])
        np.testing.assert_allclose(uv_gl, uv_colmap, atol=1e-9)


def _read_provenance_ply(path: Path):
    raw = path.read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode("ascii")
    nv = int(header.split("element vertex ")[1].split()[0])
    dt = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("r", "u1"), ("g", "u1"), ("b", "u1"), ("p", "u1")])
    return np.frombuffer(raw[end:end + nv * dt.itemsize], dtype=dt)


def test_completion_tool_output_is_labelled_not_merged(scene, tmp_path):
    tool = tmp_path / "fake_complete.py"
    tool.write_text(
        "import sys, pathlib\n"
        "out = pathlib.Path(sys.argv[1])\n"
        "tris = [((0.5,0.5,5.0),(0.6,0.5,5.0),(0.5,0.6,5.0)),\n"      # on the measured wall
        "        ((0.0,0.0,4.3),(0.05,0.0,4.3),(0.0,0.05,4.3)),\n"    # in the occluder's shadow
        "        ((0.4,0.0,2.5),(0.45,0.0,2.5),(0.4,0.05,2.5))]\n"    # in space the cameras saw through
        "v = [p for t in tris for p in t]\n"
        "lines = ['ply','format ascii 1.0',f'element vertex {len(v)}','property float x','property float y',\n"
        "         'property float z',f'element face {len(tris)}','property list uchar int vertex_indices','end_header']\n"
        "lines += [' '.join(map(str, p)) for p in v] + [f'3 {3*i} {3*i+1} {3*i+2}' for i in range(len(tris))]\n"
        "(out / 'completed.ply').write_text('\\n'.join(lines) + '\\n')\n", encoding="utf-8")
    out = tmp_path / "out"
    info = complete_scene(scene, out, template=f'"{sys.executable}" "{tool}" {{output}}', resolution=48, n_frames=0)
    res = info["result"]
    rec = _read_provenance_ply(Path(res["labelled_mesh"]))
    assert list(rec["p"]) == [OBSERVED] * 3 + [GENERATED] * 3 + [CONFLICT] * 3
    assert res["observed_fraction"] == pytest.approx(1 / 3, abs=1e-3)
    assert res["conflict_fraction"] == pytest.approx(1 / 3, abs=1e-3)
    assert not (out / "meshes").exists()  # the measured model is never overwritten by completion


def test_completion_tool_without_mesh_fails_loudly(scene, tmp_path):
    with pytest.raises(RuntimeError, match="wrote no mesh"):
        complete_scene(scene, tmp_path / "out", template=f'"{sys.executable}" -c "pass"', resolution=24)
