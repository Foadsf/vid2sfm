# SPDX-License-Identifier: Apache-2.0
"""The design document's own verification oracles (verify_vid2sfm.py), plus negative controls."""

import tempfile
import time
from pathlib import Path

import numpy as np

from vid2sfm import (BinCamera, BinImage, BinPoint3D, _rotmat_to_qvec, _so3_exp_batch, bundle_adjust_rs,
                     read_colmap_binary_model, refine_rolling_shutter_and_breathing_ba,
                     verify_two_view_gric_and_segment, write_colmap_binary_model)


def _turntable_correspondences(seed=42, n_bg=120, n_fg=60):
    rng = np.random.default_rng(seed)
    bg1 = rng.uniform(50, 950, size=(n_bg, 2))
    bg2 = bg1 + rng.normal(0.0, 0.25, size=(n_bg, 2))
    obj = rng.uniform([-1.0, -1.0, 4.0], [1.0, 1.0, 6.0], size=(n_fg, 3))
    K = np.array([[900.0, 0.0, 500.0], [0.0, 900.0, 500.0], [0.0, 0.0, 1.0]])
    R2 = _so3_exp_batch(np.array([[0.05, 0.18, -0.03]]))[0]
    t2 = np.array([-0.85, 0.10, 0.15])
    p1 = (K @ obj.T).T
    fg1 = p1[:, :2] / p1[:, 2:3]
    p2 = (K @ ((R2 @ obj.T).T + t2).T).T
    fg2 = p2[:, :2] / p2[:, 2:3] + rng.normal(0.0, 0.2, size=(n_fg, 2))
    return np.vstack([bg1, fg1]), np.vstack([bg2, fg2])


def test_turntable_gric_disambiguation():
    pts1, pts2 = _turntable_correspondences()
    res = verify_two_view_gric_and_segment(pts1, pts2)
    assert res.valid_3d_parallax, res.reason
    assert res.is_turntable_foreground
    assert res.gric_F < res.gric_H
    assert np.all(res.inlier_indices >= 120), "static background leaked into the foreground motion"


def test_gric_rejects_pure_rotation():
    """Negative control: a pure camera rotation (large flow, zero baseline) must fail the gate."""
    rng = np.random.default_rng(3)
    X = rng.uniform([-3, -2, 4], [3, 2, 12], size=(300, 3))
    K = np.array([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]])
    R = _so3_exp_batch(np.array([[0.0, 0.06, 0.01]]))[0]
    a = (K @ X.T).T
    b = (K @ (R @ X.T)).T
    p1 = a[:, :2] / a[:, 2:3] + rng.normal(0, 0.3, (300, 2))
    p2 = b[:, :2] / b[:, 2:3] + rng.normal(0, 0.3, (300, 2))
    assert np.median(np.linalg.norm(p2 - p1, axis=1)) > 20.0
    res = verify_two_view_gric_and_segment(p1, p2)
    assert not res.valid_3d_parallax and res.gric_H < res.gric_F
    # ... and the same scene with a real baseline passes
    c = (K @ (R @ X.T + np.array([[0.6], [0.0], [0.0]]))).T
    p3 = c[:, :2] / c[:, 2:3] + rng.normal(0, 0.3, (300, 2))
    assert verify_two_view_gric_and_segment(p1, p3).valid_3d_parallax


def _rs_scene(seed=7, n_cams=8, n_pts=80, readout=0.85):
    rng = np.random.default_rng(seed)
    W, H = 1280, 720
    gt_pts = rng.uniform([-1.2, -0.8, 3.5], [1.2, 0.8, 5.5], size=(n_pts, 3))
    true_omega = np.array([0.015, -0.035, 0.010])
    true_vel = np.array([0.08, -0.02, 0.01])
    cams, ims, pts3d = {}, {}, {}
    for i in range(n_cams):
        cid = i + 1
        breath = 1.0 + 0.015 * np.sin(i)
        R_true = _so3_exp_batch(np.array([[0.0, -0.08 * (i - 3.5), 0.0]]))[0]
        t_true = np.array([0.30 * (i - 3.5), 0.0, 0.0])
        uv = np.zeros((n_pts, 2))
        for _ in range(6):
            s = readout * ((uv[:, 1] - 0.5 * H) / H)
            dR = _so3_exp_batch(s[:, None] * true_omega)
            Xc = np.einsum("nij,jk,nk->ni", dR, R_true, gt_pts) + t_true + s[:, None] * true_vel
            uv[:, 0] = 1000.0 * breath * Xc[:, 0] / Xc[:, 2] + 640.0
            uv[:, 1] = 1000.0 * breath * Xc[:, 1] / Xc[:, 2] + 360.0
        cams[cid] = BinCamera(cid, 4, W, H, np.array([1000.0, 1000.0, 640.0, 360.0, 0, 0, 0, 0]))
        R_noisy = _so3_exp_batch(rng.normal(0, 0.015, size=(1, 3)))[0] @ R_true
        ims[cid] = BinImage(cid, _rotmat_to_qvec(R_noisy), t_true + rng.normal(0, 0.03, 3), cid,
                            f"kf_{i:06d}.png", uv, np.arange(1, n_pts + 1, dtype=np.int64))
    for j in range(n_pts):
        pts3d[j + 1] = BinPoint3D(j + 1, gt_pts[j] + rng.normal(0, 0.04, 3), np.array([200, 200, 200], np.uint8),
                                  2.0, np.arange(1, n_cams + 1, dtype=np.uint32), np.full(n_cams, j, np.uint32))
    return cams, ims, pts3d


def test_rolling_shutter_ba_convergence_and_binary_io():
    cams, ims, pts3d = _rs_scene()
    with tempfile.TemporaryDirectory() as tmp:
        write_colmap_binary_model(Path(tmp), cams, ims, pts3d)
        c_in, i_in, p_in = read_colmap_binary_model(Path(tmp))
    t0 = time.time()
    rms = refine_rolling_shutter_and_breathing_ba(c_in, i_in, p_in, readout_fraction=0.85, max_nfev=50)
    assert rms < 0.15, f"RS + breathing BA RMS {rms:.4f}px"
    assert time.time() - t0 < 60


def test_global_shutter_model_cannot_explain_rs_data():
    """Negative control: with the rolling-shutter terms disabled the same data stays worse."""
    cams, ims, pts3d = _rs_scene()
    rep = bundle_adjust_rs(cams, ims, pts3d, readout_fraction=0.0, breathing="off", max_nfev=50, two_pass=False)
    cams2, ims2, pts2 = _rs_scene()
    rep_rs = bundle_adjust_rs(cams2, ims2, pts2, readout_fraction=0.85, max_nfev=50, two_pass=False)
    assert rep_rs.rms_final_px < 0.5 * rep.rms_final_px, (rep_rs.rms_final_px, rep.rms_final_px)
