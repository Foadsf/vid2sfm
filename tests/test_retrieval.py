# SPDX-License-Identifier: Apache-2.0
"""Pair retrieval: tiling, licence gate, retrieved pairs, and (when installed) the aViT backend."""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from vid2sfm.retrieval import (avit_weight_licence, fixation_grid, resolve_avit_checkpoint, retrieval_pairs,
                               square_tiles)


def test_square_tiles_cover_landscape_and_portrait_frames():
    for w, h in ((1920, 1080), (1080, 1920), (640, 640)):
        tiles = square_tiles(w, h)
        covered = np.zeros(max(w, h), bool)
        for x0, y0, x1, y1 in tiles:
            assert x1 - x0 == y1 - y0 == min(w, h)
            lo, hi = (x0, x1) if w >= h else (y0, y1)
            covered[lo:hi] = True
        assert covered.all()
    assert len(square_tiles(1920, 1080)) == 2 and len(square_tiles(640, 640)) == 1


def test_fixation_grid_inside_scene():
    for k in (1, 4, 9):
        f = np.array(fixation_grid(512, k))
        assert len(f) == k and f.min() > 0 and f.max() < 512


def test_retrieval_pairs_find_revisit_and_skip_the_sequential_window():
    rng = np.random.default_rng(0)
    G = rng.normal(size=(30, 64))
    G[25] = G[2] + 0.01 * rng.normal(size=64)  # the camera comes back to where frame 2 was
    pairs = retrieval_pairs(G, topk=1, skip_window=5)
    assert (2, 25) in pairs
    assert all(j - i > 5 for i, j in pairs)


def test_noncommercial_checkpoints_are_gated(tmp_path):
    ck = tmp_path / "avit_vggt_omega_enc_512.pt"
    ck.write_bytes(b"x")
    with pytest.raises(PermissionError, match="noncommercial"):
        resolve_avit_checkpoint(str(ck))
    assert resolve_avit_checkpoint(str(ck), allow_noncommercial=True) == ck
    assert avit_weight_licence("avit_dinov2_vitb14_reg_512.pt") == ("Apache-2.0", True)
    with pytest.raises(FileNotFoundError, match="huggingface"):
        resolve_avit_checkpoint(str(tmp_path / "missing_dinov2.pt"))


@pytest.mark.skipif(importlib.util.find_spec("avit") is None, reason="avit package not installed")
def test_avit_descriptor_separates_scenes(tmp_path):
    from PIL import Image

    from vid2sfm.retrieval import AvitDescriber, normalise

    try:
        ck = resolve_avit_checkpoint()
    except FileNotFoundError:
        pytest.skip("aViT checkpoint not downloaded")
    rng = np.random.default_rng(1)
    a = (rng.random((96, 160, 3)) * 255).astype(np.uint8).repeat(4, 0).repeat(4, 1)   # coarse texture A
    b = np.zeros((384, 640, 3), np.uint8)
    b[:, ::32] = 255
    b[::32] = 255                                                                    # grid B
    paths = []
    for k, img in enumerate((a, np.roll(a, 8, axis=1), b, np.roll(b, 8, axis=1))):
        p = tmp_path / f"{k}.png"
        Image.fromarray(img).save(p)
        paths.append(p)
    G = normalise(AvitDescriber(ck, glimpses=1).describe(paths))
    S = G @ G.T
    assert S[0, 1] > S[0, 2] and S[0, 1] > S[0, 3] and S[2, 3] > S[2, 0] and S[2, 3] > S[2, 1]
