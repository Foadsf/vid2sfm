# SPDX-License-Identifier: Apache-2.0
"""The rolling-shutter model is adopted only when the data needs it (BIC + RMS-gain selection)."""

import numpy as np

from vid2sfm import BinCamera, BinImage, BinPoint3D, _rotmat_to_qvec, _so3_exp_batch, bundle_adjust_rs

W, H, F = 1280, 720, 1000.0


def _orbit_scene(readout: float, seed: int = 5, n_cams: int = 12, n_pts: int = 150, sigma_px: float = 0.3):
    """Hand-held style orbit: the camera arcs 70 degrees around the object with per-frame angular and
    linear velocity of varying direction (constant-omega dolly shots are RS/GS-ambiguous by construction)."""
    rng = np.random.default_rng(seed)
    X = rng.uniform([-1.0, -0.7, -1.0], [1.0, 0.7, 1.0], size=(n_pts, 3))
    cams, ims, pts = {}, {}, {}
    vis_all = []
    for i in range(n_cams):
        th = np.radians(-35 + 70 * i / (n_cams - 1))
        el = np.radians(8 * np.sin(1.3 * i))
        C = 4.5 * np.array([np.sin(th) * np.cos(el), np.sin(el), -np.cos(th) * np.cos(el)])
        z = -C / np.linalg.norm(C)
        x = np.cross([0.0, 1.0, 0.0], z)
        x /= np.linalg.norm(x)
        R = np.vstack([x, np.cross(z, x), z])
        t = -R @ C
        omega = rng.normal(0, 1, 3)
        omega *= 0.04 / np.linalg.norm(omega)
        vel = rng.normal(0, 1, 3)
        vel *= 0.06 / np.linalg.norm(vel)
        uv = np.zeros((n_pts, 2))
        for _ in range(8):
            s = readout * ((uv[:, 1] - 0.5 * H) / H)
            dR = _so3_exp_batch(s[:, None] * omega)
            Xc = np.einsum("nij,jk,nk->ni", dR, R, X) + t + s[:, None] * vel
            uv = F * Xc[:, :2] / Xc[:, 2:3] + np.array([W / 2, H / 2])
        uv = uv + rng.normal(0, sigma_px, uv.shape)
        cams[i + 1] = BinCamera(i + 1, 4, W, H, np.array([F, F, W / 2, H / 2, 0, 0, 0, 0]))
        Rn = _so3_exp_batch(rng.normal(0, 0.01, (1, 3)))[0] @ R
        ims[i + 1] = BinImage(i + 1, _rotmat_to_qvec(Rn), t + rng.normal(0, 0.02, 3), i + 1, f"kf_{i:06d}.png", uv,
                              np.arange(1, n_pts + 1, dtype=np.int64))
        vis_all.append(i + 1)
    for j in range(n_pts):
        pts[j + 1] = BinPoint3D(j + 1, X[j] + rng.normal(0, 0.02, 3), np.array([200, 200, 200], np.uint8), 1.0,
                                np.array(vis_all, np.uint32), np.full(n_cams, j, np.uint32))
    return cams, ims, pts


def test_rs_adopted_on_rolling_shutter_data():
    cams, ims, pts = _orbit_scene(readout=0.85)
    rep = bundle_adjust_rs(cams, ims, pts, readout_fraction=0.85, breathing="off", max_nfev=50)
    assert rep.rolling_shutter, rep.message
    assert rep.rs_rms_gain >= 0.05
    assert rep.rms_final_px < 0.5, rep.rms_final_px


def test_rs_rejected_on_global_shutter_data():
    """Negative control: identical geometry and noise, global shutter: the GS model must be kept."""
    cams, ims, pts = _orbit_scene(readout=0.0)
    rep = bundle_adjust_rs(cams, ims, pts, readout_fraction=0.85, breathing="off", max_nfev=50)
    assert not rep.rolling_shutter, rep.message
    assert rep.rms_final_px < 0.5, rep.rms_final_px


def test_rs_forced_with_always():
    cams, ims, pts = _orbit_scene(readout=0.0)
    rep = bundle_adjust_rs(cams, ims, pts, readout_fraction=0.85, breathing="off", max_nfev=30, rs_selection="always")
    assert rep.rolling_shutter
