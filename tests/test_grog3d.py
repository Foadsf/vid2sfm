# SPDX-License-Identifier: Apache-2.0
"""Grog3D adapter: view choice, registration of a camera-frame mesh in arbitrary units, provenance, gates.

Grog3D itself is not run (it needs an 80 GB Linux GPU).  A stand-in reads the views it is given and writes what
Grog3D would: the true scene in the first view's OpenCV camera frame, in different units, slightly rotated,
plus generated geometry in unseen space and in space the cameras saw through."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from test_completion import _read_provenance_ply, scene  # noqa: F401  (fixture)

from vid2sfm.completion import CONFLICT, GENERATED, OBSERVED
from vid2sfm.geometry import qvec_to_rotmat
from vid2sfm.grog3d import build_command, run_grog3d, select_views

K_UNITS = 0.37      # Grog3D units per (transformed) scene unit
TILT_DEG = 0.7      # pose error of Grog3D's reference frame, to be absorbed by ICP

FAKE = r'''
import sys, pathlib, numpy as np
args = sys.argv[1:]
out = pathlib.Path(args[args.index("--out") + 1]); gt = np.load(args[args.index("--gt") + 1])
images = [a for a in args[:args.index("--out")]]
(out / "views.txt").write_text("\n".join(images))
names = [str(n) for n in gt["names"]]
ref = names.index(pathlib.Path(images[0]).stem.split("_", 1)[1])
V, F = gt["V"], gt["F"]
if gt["mode"] == "sphere":
    rng = np.random.default_rng(1); V = rng.normal(size=(400, 3)); V /= np.linalg.norm(V, axis=1)[:, None]
    V = V * 0.4 + [3.0, -2.0, 1.0]; F = np.array([[i, i + 1, i + 2] for i in range(0, 396, 3)])
else:
    Vc = V @ gt["R"][ref].T + gt["t"][ref]
    a = np.radians(float(gt["tilt"])); Rp = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    V = float(gt["k"]) * Vc @ Rp.T
lines = ["ply", "format ascii 1.0", f"element vertex {len(V)}", "property double x", "property double y",
         "property double z", f"element face {len(F)}", "property list uchar int vertex_indices", "end_header"]
lines += [" ".join(f"{c:.12g}" for c in p) for p in V] + ["3 " + " ".join(map(str, f)) for f in F]
(out / "single_repaired.ply").write_text("\n".join(lines) + "\n")
'''


def _rot(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.radians(deg)
    Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * Kx + (1 - np.cos(a)) * Kx @ Kx


S_W, R_W, T_W = 2.5, _rot([1, 2, -1], 30), np.array([1.0, -2.0, 3.0])


def _tri(c, h=0.05):
    c = np.asarray(c, float)
    return np.array([c, c + [h, 0, 0], c + [0, h, 0]])


@pytest.fixture()
def posed(scene, tmp_path):  # noqa: F811
    """The occluder room moved by a non-trivial similarity, plus the stand-in's ground truth."""
    scene.apply_similarity(S_W, R_W, T_W)
    world = lambda p: S_W * np.asarray(p, float) @ R_W.T + T_W  # noqa: E731
    gen = world(_tri([0.0, 0.0, 4.3]))     # in the occluder's shadow from every camera
    bad = world(_tri([0.4, 0.0, 2.5]))     # in space every camera saw through
    V = np.vstack([scene.mesh_vertices, gen, bad])
    n0 = len(scene.mesh_vertices)
    F = np.vstack([scene.mesh_faces, [[n0, n0 + 1, n0 + 2]], [[n0 + 3, n0 + 4, n0 + 5]]])
    ims = sorted(scene.images.values(), key=lambda im: im.name)
    gt = tmp_path / "gt.npz"

    def write(mode="scene"):
        np.savez(gt, V=V, F=F, mode=np.str_(mode), k=K_UNITS, tilt=TILT_DEG,
                 names=np.array([Path(im.name).stem for im in ims]),
                 R=np.array([qvec_to_rotmat(im.qvec) for im in ims]), t=np.array([im.tvec for im in ims]))
    write()
    tool = tmp_path / "fake_grog3d.py"
    tool.write_text(FAKE, encoding="utf-8")
    cmd = f'"{sys.executable}" "{tool}" {{images}} --out {{output}} --gt "{gt}"'
    return scene, cmd, V, n0, write


def test_views_reference_sees_most_points_and_comes_first(scene):  # noqa: F811
    ids = select_views(scene, 4)
    counts = {i: 0 for i in scene.images}
    for p in scene.points3D.values():
        for i in p.image_ids:
            counts[int(i)] += 1
    assert counts[ids[0]] == max(counts.values())
    assert sorted(ids) == sorted(scene.images)            # only three images: all used, no repeats
    assert select_views(scene, 4, reference="kf_003.png")[0] == 3


def test_images_placeholder_expands_to_one_argument_per_view(tmp_path):
    views = [tmp_path / "a dir" / "00_x.png", tmp_path / "a dir" / "01_y.png"]
    cmd = build_command('grog3d {images} --out "{output}"', views, {"output": str(tmp_path / "o u t")})
    assert cmd == ["grog3d", str(views[0]), str(views[1]), "--out", str(tmp_path / "o u t")]


def test_grog3d_mesh_is_registered_to_the_sfm_frame_and_labelled(posed, tmp_path):
    store, cmd, V, n0, _ = posed
    res = run_grog3d(store, tmp_path / "out", cmd, n_views=4, allow_noncommercial=True, resolution=48, n_frames=0)
    assert res["status"] == "done"
    fit = res["registration"]
    assert fit["scale"] == pytest.approx(1 / K_UNITS, rel=0.01)
    assert fit["rotation_deg"] == pytest.approx(TILT_DEG, abs=0.15)
    assert fit["inlier_fraction"] > 0.95
    rec = _read_provenance_ply(Path(res["labelled_mesh"]))
    xyz = np.column_stack([rec["x"], rec["y"], rec["z"]])
    np.testing.assert_allclose(xyz, V, atol=0.01 * S_W)   # back in world coordinates
    assert set(rec["p"][:n0]) == {OBSERVED}
    assert list(rec["p"][n0:n0 + 3]) == [GENERATED] * 3
    assert list(rec["p"][n0 + 3:]) == [CONFLICT] * 3
    sent = (Path(res["tool_output"]).parent / "views.txt").read_text().splitlines()
    assert Path(sent[0]).name.startswith("00_") and Path(sent[0]).stem.split("_", 1)[1] == Path(res["reference"]).stem
    assert not (tmp_path / "out" / "meshes").exists()     # the measured model is untouched


def test_prepare_then_import_matches_the_one_shot_run(posed, tmp_path):
    """The split used for a remote GPU: prepare here, run Grog3D elsewhere, import here."""
    import subprocess

    from vid2sfm.grog3d import import_grog3d, prepare_grog3d

    store, cmd, V, n0, _ = posed
    out = tmp_path / "out"
    with pytest.raises(FileNotFoundError, match="prepare"):
        import_grog3d(store, out, tmp_path / "nothing.ply", resolution=48, n_frames=0)
    views = prepare_grog3d(store, out, 4)
    remote = tmp_path / "remote"
    remote.mkdir()
    tool = cmd.split('"')[3]
    gt = cmd.split('"')[-2]
    subprocess.run([sys.executable, tool, *map(str, views), "--out", str(remote), "--gt", gt], check=True)
    res = import_grog3d(store, out, remote / "single_repaired.ply", resolution=48, n_frames=0)
    assert res["status"] == "done"
    assert res["registration"]["scale"] == pytest.approx(1 / K_UNITS, rel=0.01)
    rec = _read_provenance_ply(Path(res["labelled_mesh"]))
    assert list(rec["p"][n0:]) == [GENERATED] * 3 + [CONFLICT] * 3


def test_unrelated_mesh_is_rejected_not_labelled(posed, tmp_path):
    store, cmd, _, _, write = posed
    write("sphere")
    res = run_grog3d(store, tmp_path / "out", cmd, allow_noncommercial=True, resolution=32, n_frames=0)
    assert res["status"] == "rejected"
    assert not res["registration"]["accepted"]
    assert not list((tmp_path / "out").rglob("completed_provenance.ply"))


def test_noncommercial_weights_need_explicit_consent(posed, tmp_path):
    store, cmd, _, _, _ = posed
    with pytest.raises(PermissionError, match="FAIR Noncommercial"):
        run_grog3d(store, tmp_path / "out", cmd, resolution=24)
    assert not (tmp_path / "out").exists()                # refused before writing or running anything
