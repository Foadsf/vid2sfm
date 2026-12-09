# SPDX-License-Identifier: Apache-2.0
"""GaussianDiT export/import: metric gravity frame, GaussianDiT's translation rule, 3DGS PLY, lattice labels, the
per-token known mask (checked against GaussianDiT's tokenize arithmetic), provenance of completed splats."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from test_completion import scene  # noqa: F401  (fixture)

from vid2sfm.completion import CONFLICT, GENERATED, OBSERVED
from vid2sfm.gaussiandit import (CELL, FLOOR_Z, ORIGIN, export_gaussiandit, import_gaussiandit, known_token_mask,
                                 read_3dgs_ply, write_3dgs_ply)

S_W, T_W = 2.5, np.array([1.0, -2.0, 3.0])


def _rot(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


R_W = _rot([1, 2, -1], 30)
CAM_HEIGHT_M = 1.5  # the cameras are 1 room unit above the floor


def world(p):
    return S_W * np.asarray(p, float) @ R_W.T + T_W


@pytest.fixture()
def moved(scene):  # noqa: F811
    scene.apply_similarity(S_W, R_W, T_W)
    return scene


def _to_eval(doc, x):
    T = doc["sfm_to_eval"]
    return T["scale"] * np.asarray(x) @ np.array(T["rotation"]).T + np.array(T["translation"])


def test_up_to_scale_scene_is_refused_without_a_metric_basis(moved, tmp_path):
    with pytest.raises(ValueError, match="metric"):
        export_gaussiandit(moved, tmp_path / "out", resolution=32)


def test_export_is_metric_gravity_aligned_and_follows_gaussiandit_translation(moved, tmp_path):
    res = export_gaussiandit(moved, tmp_path / "out", camera_height_m=CAM_HEIGHT_M, resolution=48)
    doc = json.loads((Path(res["package"]) / "transform.json").read_text())
    floor = _to_eval(doc, world([[0.3, 1.0, 3.5], [-0.6, 1.0, 2.4]]))
    np.testing.assert_allclose(floor[:, 2], FLOOR_Z, atol=0.02)                   # floor at -1.28 m
    a, b = world([0, 0, 5.0]), world([0.8, 0.0, 5.0])
    assert np.linalg.norm(_to_eval(doc, a) - _to_eval(doc, b)) == pytest.approx(0.8 * CAM_HEIGHT_M, rel=1e-3)
    up = _to_eval(doc, world([0, -1.0, 4])) - _to_eval(doc, world([0, 0.0, 4]))  # room up is -y before the move
    assert np.degrees(np.arccos(up[2] / np.linalg.norm(up))) < 1.0
    g = read_3dgs_ply(Path(res["package"]) / "scene.ply")
    lo, hi = g["means"].min(0), g["means"].max(0)
    assert abs(lo[0] + hi[0]) < 1e-5 and abs(lo[1] + hi[1]) < 1e-5 and lo[2] == pytest.approx(FLOOR_Z, abs=1e-5)
    assert res["room_extent_m"][2] == pytest.approx(2.0 * CAM_HEIGHT_M, rel=0.05)  # floor y=1 to ceiling of wall y=-1
    from vid2sfm.export import gaussian_ply_to_splat                                # an independent reader
    assert gaussian_ply_to_splat(Path(res["package"]) / "scene.ply", tmp_path / "x.splat") == len(g["means"])


def test_lattice_cells_mark_shadow_unknown_and_seen_through_space_free(moved, tmp_path):
    res = export_gaussiandit(moved, tmp_path / "out", camera_height_m=CAM_HEIGHT_M, resolution=48)
    doc = json.loads((Path(res["package"]) / "transform.json").read_text())
    cells = np.load(Path(res["package"]) / "cells.npz")
    table = {tuple(c): i for i, c in enumerate(cells["cells32"].tolist())}

    def cell_of(p):
        return tuple(np.floor((_to_eval(doc, world(p)) - ORIGIN) / CELL).astype(int).tolist())

    shadow, free = table.get(cell_of([0.0, 0.0, 4.3])), table.get(cell_of([0.4, 0.0, 2.5]))
    assert shadow is None or cells["unknown"][shadow] > 0.5
    assert free is not None and cells["free"][free] > 0.5


def test_token_mask_uses_gaussiandit_block_layout_and_volume():
    rng = np.random.default_rng(0)
    lo = np.array([10, -3, 2])
    for phase in ([0, 0, 0], [1, 0, 1]):
        p = np.array(phase)
        rel = rng.integers(0, 12, size=(50, 3))
        b, sub = (rel + p) // 2, (((rel + p) % 2) * [4, 2, 1]).sum(1)          # GaussianDiT tokenize()
        # a table where exactly one cell is unobserved: only its block becomes unknown
        cells = np.unique(np.vstack([2 * bb + np.array([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)]) - p + lo
                                     for bb in b]), axis=0)
        target = rel[0] + lo
        unk = np.array([1.0 if (c == target).all() else 0.0 for c in cells])
        m = known_token_mask(b, lo, p, cells, unk, max_unknown=0.1)
        for i in range(len(b)):
            assert m[i] == (not (b[i] == b[0]).all()), (phase, i)
        # the cell GaussianDiT puts at (b, sub) is the one the mask reads
        from vid2sfm.gaussiandit import SUBS
        np.testing.assert_array_equal(2 * b + SUBS[sub] - p + lo, rel + lo)
    assert not known_token_mask(np.array([[100, 100, 100]]), lo, [0, 0, 0], cells, unk).any()  # outside: unknown


def test_completed_splats_come_back_to_the_sfm_frame_labelled(moved, tmp_path):
    out = tmp_path / "out"
    res = export_gaussiandit(moved, out, camera_height_m=CAM_HEIGHT_M, resolution=48)
    pkg = Path(res["package"])
    doc = json.loads((pkg / "transform.json").read_text())
    g = read_3dgs_ply(pkg / "scene.ply")
    n0 = len(g["means"])

    def blob(p, n=20):
        c = _to_eval(doc, world(p))
        return c + np.random.default_rng(1).normal(scale=0.01, size=(n, 3))
    add = np.vstack([blob([0.0, 0.0, 4.3]), blob([0.4, 0.0, 2.5])])                # shadow, then seen-through
    done = {k: np.concatenate([v, np.repeat(v[:1], len(add), 0)]) for k, v in g.items()}
    done["means"] = np.vstack([g["means"], add])
    write_3dgs_ply(tmp_path / "completed.ply", done)                                # GaussianDiT's output stand-in
    st = import_gaussiandit(moved, out, tmp_path / "completed.ply", resolution=48)
    back = read_3dgs_ply(Path(st["labelled_splats"]))
    assert np.mean(back["provenance"][:n0] == OBSERVED) > 0.98
    assert np.all(back["provenance"][n0:n0 + 20] == GENERATED)
    assert np.all(back["provenance"][n0 + 20:] == CONFLICT)
    np.testing.assert_allclose(back["means"][n0:n0 + 20].mean(0), world([0.0, 0.0, 4.3]), atol=0.02 * S_W)
    assert np.all(np.abs(np.abs(back["quats"][:n0, 0]) - 1.0) < 1e-6)             # identity orientations survive
