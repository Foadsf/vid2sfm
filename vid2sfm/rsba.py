# SPDX-License-Identifier: Apache-2.0
"""
Continuous-scanline rolling-shutter & focus-breathing sparse bundle adjustment.

For a CMOS sensor of height H with readout fraction gamma, scanline v is exposed at
s(v) = gamma (v - H/2) / H.  With intra-frame angular / linear velocities (w_i, v_i):

    X_c = exp([s w_i]x) R_i X_j + t_i + s v_i ,   u = alpha_i * f * distort(X_c) + c

alpha_i (per-frame focus breathing) is regularised by lambda_a (log alpha_i)^2 and the
velocities by temporal smoothness.  Solved with SciPy's sparse trust-region reflective
least squares (explicit block-sparse Jacobian structure, LSMR), two passes:
robust Cauchy -> cull (reprojection error / triangulation angle) -> plain L2 polish.

Breathing needs one camera per image; with shared intrinsics (e.g. turntable mode,
single_camera) it is locked automatically, because a shared focal cannot hold per-frame
values (the spec's v1.0 code multiplied a shared focal by every frame's alpha).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Dict, Optional

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix

from .colmap_io import BinCamera, BinImage, BinPoint3D
from .geometry import (params_to_full, project_points, qvec_to_rotmat,
                       rotmat_to_qvec, scale_focal_in_params, so3_exp_batch, so3_log)

STRIDE = 13  # rvec(3) t(3) omega(3) vel(3) log_alpha(1)


@dataclass
class BAReport:
    rms_initial_px: float = 0.0
    rms_pass1_px: float = 0.0
    rms_final_px: float = 0.0
    n_images: int = 0
    n_points: int = 0
    n_observations: int = 0
    culled_observations: int = 0
    culled_points: int = 0
    rolling_shutter: bool = False
    breathing: bool = False
    approximated_camera_models: int = 0
    mean_abs_log_alpha: float = 0.0
    mean_omega_rad: float = 0.0
    cull_threshold_px: float = 0.0
    culled_by_error: int = 0
    culled_by_angle: int = 0
    bic_global_shutter: float = 0.0
    bic_rolling_shutter: float = 0.0
    rs_rms_gain: float = 0.0
    message: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _collect(cameras, images, points3D):
    iids = sorted(images.keys(), key=lambda k: images[k].name)
    i_of = {iid: n for n, iid in enumerate(iids)}
    pids = sorted(points3D.keys())
    p_of = {pid: n for n, pid in enumerate(pids)}
    oi, op, ouv, ointr, oh, oimg, oidx = [], [], [], [], [], [], []
    approx = 0
    for iid in iids:
        im = images[iid]
        cam = cameras[im.camera_id]
        intr, exact = params_to_full(cam.model_id, cam.params, cam.width, cam.height)
        approx += 0 if exact else 1
        ids = np.asarray(im.point3D_ids, dtype=np.int64)
        sel = np.flatnonzero(ids >= 0)
        sel = np.array([k for k in sel if int(ids[k]) in p_of], dtype=np.int64)
        if len(sel) == 0:
            continue
        oi.append(np.full(len(sel), i_of[iid]))
        op.append(np.array([p_of[int(ids[k])] for k in sel]))
        ouv.append(im.xys[sel])
        ointr.append(np.repeat(intr[None], len(sel), axis=0))
        oh.append(np.full(len(sel), float(cam.height)))
        oimg.append(np.full(len(sel), iid))
        oidx.append(sel)
    if not oi:
        return iids, pids, None
    obs = dict(i=np.concatenate(oi).astype(np.int64), p=np.concatenate(op).astype(np.int64),
               uv=np.concatenate(ouv).astype(np.float64), intr=np.concatenate(ointr),
               h=np.concatenate(oh), img=np.concatenate(oimg).astype(np.int64),
               idx=np.concatenate(oidx).astype(np.int64), approx=approx)
    return iids, pids, obs


def rotate_by_rotvec(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    """exp([w]x) X for row-wise rotation vectors (Rodrigues, no 3x3 matrices)."""
    th = np.linalg.norm(w, axis=1)
    small = th < 1e-8
    safe = np.where(small, 1.0, th)
    k = w / safe[:, None]
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    kx = np.cross(k, X)
    big = X * c + kx * s + k * np.sum(k * X, axis=1, keepdims=True) * (1.0 - c)
    wx = np.cross(w, X)
    taylor = X + wx + 0.5 * np.cross(w, wx)
    return np.where(small[:, None], taylor, big)


def _reproj_errors(R_base, t_base, omega, vel, alpha, pts, obs, s):
    i, p = obs["i"], obs["p"]
    X = np.einsum("nij,nj->ni", R_base[i], pts[p])
    if s is not None:
        X = rotate_by_rotvec(s[:, None] * omega[i], X) + s[:, None] * vel[i]
    X = X + t_base[i]
    uv = project_points(X, obs["intr"], alpha[i])
    return uv - obs["uv"], X[:, 2]


def bundle_adjust_rs(
    cameras: Dict[int, BinCamera],
    images: Dict[int, BinImage],
    points3D: Dict[int, BinPoint3D],
    readout_fraction: float = 0.85,
    breathing: str = "auto",
    max_nfev: int = 40,
    max_reproj_error: Optional[float] = None,
    min_tri_angle_deg: Optional[float] = None,
    two_pass: bool = True,
    lambda_alpha: float = 15.0,
    lambda_smooth: float = 8.0,
    sigma_omega: float = 0.01,
    sigma_vel_rel: float = 0.01,
    rs_selection: str = "bic",
    rs_min_gain: float = 0.05,
) -> BAReport:
    """
    Stage A (global shutter [+ breathing]): graduated Cauchy -> cull -> L2 polish.
    Stage B (rolling shutter, if readout_fraction > 0): started from A on the same observations,
    with zero-mean priors w_i ~ N(0, sigma_omega^2), v_i ~ N(0, (sigma_vel_rel * median depth)^2)
    on every frame plus temporal smoothness.  B replaces A only if it lowers the Bayesian
    information criterion of the reprojection residuals AND the RMS by at least `rs_min_gain`
    (rs_selection="bic"; "always" forces B).

    Why both guards: the spec's frame-0-only anchor left a near-gauge open, and video frames
    share one readout direction, a known rolling-shutter SfM degeneracy (Albl et al., 2016) along
    which small camera-model mismatch is absorbed by distorting poses and structure.  On a
    ground-truth global-shutter test the unguarded model raised rotation error from 0.25 deg to
    4.8 deg; genuine rolling shutter reduces RMS by far more than 5%.
    """
    rep = BAReport()
    iids, pids, obs = _collect(cameras, images, points3D)
    n_img, n_pts = len(iids), len(pids)
    rep.n_images, rep.n_points = n_img, n_pts
    if obs is None or n_img < 2 or n_pts < 10 or len(obs["i"]) < 30:
        rep.message = "skipped: too few images / points / observations"
        return rep
    rep.approximated_camera_models = int(obs["approx"])

    cam_use = Counter(images[iid].camera_id for iid in iids)
    per_image_cams = all(cam_use[images[iid].camera_id] == 1 for iid in iids)
    use_breath = (breathing == "on") or (breathing == "auto" and per_image_cams)
    if breathing == "on" and not per_image_cams:
        use_breath = False
        rep.message = "breathing requested but intrinsics are shared; locked alpha = 1. "
    rep.breathing = use_breath

    full = np.zeros(STRIDE * n_img + 3 * n_pts)
    for n, iid in enumerate(iids):
        im = images[iid]
        full[n * STRIDE:n * STRIDE + 3] = so3_log(qvec_to_rotmat(im.qvec))
        full[n * STRIDE + 3:n * STRIDE + 6] = im.tvec
    off = STRIDE * n_img
    full[off:] = np.array([points3D[pid].xyz for pid in pids]).ravel()

    def masks(rs_on: bool):
        a_img = np.zeros(STRIDE, dtype=bool)
        a_img[0:6] = True
        a_img[6:12] = rs_on
        a_img[12] = use_breath
        act = np.concatenate([np.tile(a_img, n_img), np.ones(3 * n_pts, dtype=bool)])
        col = np.full(len(full), -1, dtype=np.int64)
        col[act] = np.arange(int(act.sum()))
        return a_img, act, col

    def unpack_full(f):
        return f[:off].reshape(n_img, STRIDE), f[off:].reshape(n_pts, 3)

    def build(obs_sel, rs_on: bool, sigma_vel: float):
        a_img, act, col_of = masks(rs_on)
        o = {k: (v[obs_sel] if isinstance(v, np.ndarray) else v) for k, v in obs.items()}
        s = readout_fraction * (o["uv"][:, 1] - 0.5 * o["h"]) / o["h"] if rs_on else None
        n_obs = len(o["i"])
        img_cols = np.flatnonzero(a_img)
        rows, cols = [], []
        for r in (0, 1):
            rr = 2 * np.arange(n_obs) + r
            rows.append(np.repeat(rr, len(img_cols)))
            cols.append(col_of[o["i"][:, None] * STRIDE + img_cols[None, :]].ravel())
            rows.append(np.repeat(rr, 3))
            cols.append(col_of[off + 3 * o["p"][:, None] + np.arange(3)[None, :]].ravel())
        row = 2 * n_obs
        rr_, cc_ = [], []
        if use_breath:
            for n in range(n_img):
                rr_.append(row)
                cc_.append(col_of[n * STRIDE + 12])
                row += 1
        if rs_on:
            for n in range(n_img - 1):
                for d in range(6):
                    rr_ += [row, row]
                    cc_ += [col_of[n * STRIDE + 6 + d], col_of[(n + 1) * STRIDE + 6 + d]]
                    row += 1
            for n in range(n_img):
                for d in range(6):
                    rr_.append(row)
                    cc_.append(col_of[n * STRIDE + 6 + d])
                    row += 1
        rows.append(np.array(rr_, dtype=np.int64))
        cols.append(np.array(cc_, dtype=np.int64))
        r_all, c_all = np.concatenate(rows), np.concatenate(cols)
        sp = coo_matrix((np.ones(len(r_all), dtype=np.int8), (r_all, c_all)), shape=(row, int(act.sum()))).tocsr()
        sp.data[:] = 1
        prior_scale = np.array([1.0 / sigma_omega] * 3 + [1.0 / max(sigma_vel, 1e-12)] * 3)

        def residuals(x):
            f = full_ref[0].copy()
            f[act] = x
            ip, pts = unpack_full(f)
            alpha = np.exp(ip[:, 12])
            err, _z = _reproj_errors(so3_exp_batch(ip[:, 0:3]), ip[:, 3:6], ip[:, 6:9], ip[:, 9:12], alpha, pts, o, s)
            parts = [err.ravel()]
            if use_breath:
                parts.append(lambda_alpha * ip[:, 12])
            if rs_on:
                parts.append(lambda_smooth * (ip[1:, 6:12] - ip[:-1, 6:12]).ravel())
                parts.append((ip[:, 6:12] * prior_scale).ravel())
            return np.concatenate(parts)

        def obs_err(x):
            f = full_ref[0].copy()
            f[act] = x
            ip, pts = unpack_full(f)
            err, z = _reproj_errors(so3_exp_batch(ip[:, 0:3]), ip[:, 3:6], ip[:, 6:9], ip[:, 9:12],
                                    np.exp(ip[:, 12]), pts, o, s)
            return np.linalg.norm(err, axis=1), z

        return dict(o=o, sp=sp, act=act, residuals=residuals, obs_err=obs_err, n_obs=n_obs)

    full_ref = [full]

    # ---------------- Stage A: global shutter (+ breathing) ----------------
    sel = np.ones(len(obs["i"]), dtype=bool)
    A = build(sel, False, 1.0)
    x = full[A["act"]].copy()
    e0, _ = A["obs_err"](x)
    rep.rms_initial_px = float(np.sqrt(np.mean(e0 ** 2)))
    rep.n_observations = A["n_obs"]
    # Graduated robust scale: a Cauchy kernel at 1 px on residuals that start at tens of pixels
    # down-weights the whole problem and stalls; anneal from the robust spread down to 1 px.
    scale = max(1.0, 1.4826 * float(np.median(e0)) * 2.0)
    while True:
        x = least_squares(A["residuals"], x, jac_sparsity=A["sp"], method="trf", loss="cauchy", f_scale=scale,
                          x_scale="jac", max_nfev=max_nfev).x
        if scale <= 1.0:
            break
        scale = max(1.0, scale / 4.0)
    e1, z1 = A["obs_err"](x)
    rep.rms_pass1_px = float(np.sqrt(np.mean(e1 ** 2)))
    full = full.copy()
    full[A["act"]] = x
    full_ref[0] = full

    if two_pass:
        keep = z1 > 0
        if max_reproj_error is not None and max_reproj_error > 0:
            thr = float(max_reproj_error)
            # Noise-adaptive floor: |e| of 2-D Gaussian noise is Rayleigh, sigma ~= median/1.1774 and its 99 %
            # point is 3.035 sigma.  A fixed 0.6 px suits clean renders; on real 1080p phone video (median ~0.5 px)
            # it threw away 38 % of the observations and 45 % of the points.
            sigma = float(np.median(e1)) / 1.1774 if len(e1) else 0.0
            if 3.035 * sigma > thr:
                thr = 3.035 * sigma
                rep.message += f"cull threshold raised to {thr:.3f}px (99 % of measured noise, sigma {sigma:.3f}px). "
            rep.cull_threshold_px = thr
            before = int(keep.sum())
            keep &= e1 <= thr
            rep.culled_by_error = before - int(keep.sum())
        if min_tri_angle_deg is not None and min_tri_angle_deg > 0:
            ip, pts = unpack_full(full)
            R = so3_exp_batch(ip[:, 0:3])
            centers = -np.einsum("nji,nj->ni", R, ip[:, 3:6])
            before = int(keep.sum())
            keep &= _tri_angle_ok(A["o"], centers, pts, keep, min_tri_angle_deg)[A["o"]["p"]]
            rep.culled_by_angle = before - int(keep.sum())
        cnt = np.bincount(A["o"]["p"][keep], minlength=n_pts)
        keep &= cnt[A["o"]["p"]] >= 2
        if keep.sum() < 30:
            keep[:] = True
        rep.culled_observations = int((~keep).sum())
        sel = keep
    A2 = build(sel, False, 1.0)
    x = least_squares(A2["residuals"], full[A2["act"]], jac_sparsity=A2["sp"], method="trf", loss="linear",
                      x_scale="jac", max_nfev=max_nfev).x
    full = full.copy()
    full[A2["act"]] = x
    full_ref[0] = full
    eA, _ = A2["obs_err"](x)
    final_err = eA
    n_res = 2 * len(eA)
    k_A = 6 * n_img + 3 * n_pts + (n_img if use_breath else 0)
    rss_A = float(np.sum(eA ** 2))
    rep.bic_global_shutter = float(n_res * math.log(max(rss_A, 1e-300) / n_res) + k_A * math.log(n_res))

    # ---------------- Stage B: rolling shutter ----------------
    if readout_fraction > 0.0:
        ip, pts = unpack_full(full)
        R = so3_exp_batch(ip[:, 0:3])
        depth = np.einsum("nij,nj->ni", R[A2["o"]["i"]], pts[A2["o"]["p"]])[:, 2] + ip[A2["o"]["i"], 5]
        sigma_vel = sigma_vel_rel * float(np.median(np.abs(depth)))
        B = build(sel, True, sigma_vel)
        xB = least_squares(B["residuals"], full[B["act"]], jac_sparsity=B["sp"], method="trf", loss="linear",
                           x_scale="jac", max_nfev=max_nfev).x
        eB, _ = B["obs_err"](xB)
        rss_B = float(np.sum(eB ** 2))
        rep.bic_rolling_shutter = float(n_res * math.log(max(rss_B, 1e-300) / n_res)
                                        + (k_A + 6 * n_img) * math.log(n_res))
        rms_A = math.sqrt(rss_A / max(1, len(eA)))
        rms_B = math.sqrt(rss_B / max(1, len(eB)))
        rep.rs_rms_gain = float(1.0 - rms_B / max(rms_A, 1e-300))
        take = rs_selection == "always" or (rep.bic_rolling_shutter < rep.bic_global_shutter
                                            and rep.rs_rms_gain >= rs_min_gain)
        if take:
            full = full.copy()
            full[B["act"]] = xB
            final_err = eB
        rep.rolling_shutter = bool(take)
        if take:
            rep.message += f"rolling shutter selected (RMS gain {100 * rep.rs_rms_gain:.1f}%). "
        else:
            why = []
            if rep.bic_rolling_shutter >= rep.bic_global_shutter:
                why.append(f"BIC {rep.bic_rolling_shutter:.1f} >= global-shutter {rep.bic_global_shutter:.1f}")
            if rep.rs_rms_gain < rs_min_gain:
                why.append(f"RMS gain {100 * rep.rs_rms_gain:.1f}% < {100 * rs_min_gain:.0f}%")
            rep.message += (f"rolling-shutter model rejected ({'; '.join(why)}): "
                            f"global-shutter solution kept. ")
    rep.rms_final_px = float(np.sqrt(np.mean(final_err ** 2)))
    ef = final_err

    # ---- write back -------------------------------------------------------
    ip = full[:off].reshape(n_img, STRIDE)
    pts = full[off:].reshape(n_pts, 3)
    R = so3_exp_batch(ip[:, 0:3])
    for n, iid in enumerate(iids):
        im = images[iid]
        im.qvec = rotmat_to_qvec(R[n])
        im.tvec = ip[n, 3:6].copy()
        if use_breath:
            cam = cameras[im.camera_id]
            cam.params = scale_focal_in_params(cam.model_id, cam.params, float(math.exp(ip[n, 12])))
    rep.mean_abs_log_alpha = float(np.mean(np.abs(ip[:, 12])))
    rep.mean_omega_rad = float(np.mean(np.linalg.norm(ip[:, 6:9], axis=1)))
    for n, pid in enumerate(pids):
        points3D[pid].xyz = pts[n].copy()

    # remove culled observations from tracks / images; update per-point errors
    full_obs = obs
    if two_pass and (~sel).any():
        for k in np.flatnonzero(~sel):
            iid, idx = int(full_obs["img"][k]), int(full_obs["idx"][k])
            images[iid].point3D_ids[idx] = -1
    surv_img, surv_idx, surv_p = full_obs["img"][sel], full_obs["idx"][sel], full_obs["p"][sel]
    err_sum = np.bincount(surv_p, weights=ef, minlength=n_pts)
    err_cnt = np.bincount(surv_p, minlength=n_pts)
    order = np.argsort(surv_p, kind="stable")
    bounds = np.searchsorted(surv_p[order], np.arange(n_pts + 1))
    dead = []
    for n, pid in enumerate(pids):
        a, b = bounds[n], bounds[n + 1]
        if b - a < 2:
            dead.append(pid)
            continue
        ks = order[a:b]
        pt = points3D[pid]
        pt.image_ids = surv_img[ks].astype(np.uint32)
        pt.point2D_idxs = surv_idx[ks].astype(np.uint32)
        pt.error = float(err_sum[n] / max(err_cnt[n], 1))
    if dead:
        dead_arr = np.array(dead, dtype=np.int64)
        for im in images.values():
            im.point3D_ids[np.isin(im.point3D_ids, dead_arr)] = -1
        for pid in dead:
            del points3D[pid]
    rep.culled_points = len(dead)
    rep.n_points = len(points3D)
    if not rep.message:
        rep.message = "ok"
    return rep


def _tri_angle_ok(o, centers, pts, keep, min_deg) -> np.ndarray:
    n_pts = len(pts)
    ok = np.zeros(n_pts, dtype=bool)
    rays = pts[o["p"]] - centers[o["i"]]
    rays /= np.linalg.norm(rays, axis=1, keepdims=True) + 1e-15
    order = np.argsort(o["p"], kind="stable")
    psorted = o["p"][order]
    bounds = np.searchsorted(psorted, np.arange(n_pts + 1))
    cos_thr = math.cos(math.radians(min_deg))
    for j in range(n_pts):
        ks = order[bounds[j]:bounds[j + 1]]
        ks = ks[keep[ks]]
        if len(ks) < 2:
            continue
        r = rays[ks]
        ok[j] = bool(np.min(r @ r.T) < cos_thr)
    return ok


def refine_rolling_shutter_and_breathing_ba(
    cameras: Dict[int, BinCamera],
    images: Dict[int, BinImage],
    points3D: Dict[int, BinPoint3D],
    readout_fraction: float = 0.85,
    max_nfev: int = 40,
    **kwargs,
) -> float:
    """Spec-compatible wrapper: runs the BA in place and returns the final RMS (px)."""
    return bundle_adjust_rs(cameras, images, points3D, readout_fraction=readout_fraction,
                            max_nfev=max_nfev, **kwargs).rms_final_px
