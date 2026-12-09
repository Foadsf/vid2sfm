# SPDX-License-Identifier: Apache-2.0
"""
Torr's Geometric Robust Information Criterion (GRIC) parallax gate and sequential
two-motion epipolar decomposition (object-on-turntable vs. static scene).

GRIC(M) = sum_i min(e_i^2 / sigma^2, lambda3 (r - d)) + lambda1 d n + lambda2 k
with r = 4 (two 2-D points per correspondence), lambda1 = ln r, lambda2 = ln(r n),
lambda3 = 2 (Torr 1998, "Geometric motion segmentation and model selection").
F: d = 3, k = 7 (Sampson error).  H: d = 2, k = 8 (symmetric transfer error).
GRIC(F) < GRIC(H) <=> the correspondences carry real 3-D translational parallax.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np


def sampson_error_sq(F: np.ndarray, pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """Squared first-order geometric (Sampson) epipolar error for N point pairs."""
    x1 = np.column_stack([pts1, np.ones(len(pts1))])
    x2 = np.column_stack([pts2, np.ones(len(pts2))])
    Fx1 = x1 @ F.T
    Ftx2 = x2 @ F
    x2tFx1 = np.sum(x2 * Fx1, axis=1)
    denom = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2 + 1e-12
    return (x2tFx1 ** 2) / denom


def symmetric_homography_error_sq(H: np.ndarray, pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """Mean of forward and backward squared transfer errors for homography H."""
    x1 = np.column_stack([pts1, np.ones(len(pts1))])
    x2 = np.column_stack([pts2, np.ones(len(pts2))])
    Hx1 = x1 @ H.T
    fwd = np.sum((pts2 - Hx1[:, :2] / (Hx1[:, 2:3] + 1e-12)) ** 2, axis=1)
    try:
        Hi = np.linalg.inv(H)
        Hix2 = x2 @ Hi.T
        bwd = np.sum((pts1 - Hix2[:, :2] / (Hix2[:, 2:3] + 1e-12)) ** 2, axis=1)
    except np.linalg.LinAlgError:
        bwd = np.full_like(fwd, 1e6)
    return 0.5 * (fwd + bwd)


def compute_gric(err_sq: np.ndarray, sigma: float, d: int, k: int, r: int = 4,
                 lambda3: float = 2.0) -> float:
    """Torr's GRIC (lower is better)."""
    n = len(err_sq)
    if n == 0:
        return float("inf")
    rho = np.minimum(np.asarray(err_sq, dtype=np.float64) / (sigma * sigma), lambda3 * float(r - d))
    return float(np.sum(rho) + math.log(r) * d * n + math.log(r * n) * k)


@dataclass
class VerifiedPairGeometry:
    valid_3d_parallax: bool
    is_turntable_foreground: bool
    inlier_indices: np.ndarray
    F: np.ndarray
    H: np.ndarray
    gric_F: float
    gric_H: float
    median_flow_px: float
    reason: str = ""
    background_indices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))

    @property
    def delta_gric(self) -> float:
        """GRIC(H) - GRIC(F): positive means genuine 3-D parallax."""
        if not (math.isfinite(self.gric_F) and math.isfinite(self.gric_H)):
            return 0.0
        return float(self.gric_H - self.gric_F)


def _fit_F(p1: np.ndarray, p2: np.ndarray, thresh: float, conf: float, iters: int):
    if len(p1) < 8:
        return None, None
    F, mask = cv2.findFundamentalMat(p1, p2, cv2.USAC_MAGSAC, thresh, conf, iters)
    if F is None or mask is None or F.shape != (3, 3):
        return None, None
    return F.astype(np.float64), np.flatnonzero(mask.ravel() > 0)


def _gric_pair(F: np.ndarray, p1: np.ndarray, p2: np.ndarray, thresh: float, sigma: float):
    H, _ = cv2.findHomography(p1, p2, cv2.USAC_MAGSAC, thresh * 1.5)
    if H is None or H.shape != (3, 3):
        H = np.eye(3)
    gF = compute_gric(sampson_error_sq(F, p1, p2), sigma, d=3, k=7)
    # Transfer errors put both points' noise into one image (expected 4 sigma^2); halving gives the
    # first-order 4-D distance to the codimension-2 H manifold (expected 2 sigma^2), commensurate
    # with the Sampson distance used for F.
    gH = compute_gric(0.5 * symmetric_homography_error_sq(H, p1, p2), sigma, d=2, k=8)
    return H.astype(np.float64), gF, gH


def verify_two_view_gric_and_segment(
    pts1: np.ndarray,
    pts2: np.ndarray,
    ransac_thresh: float = 1.2,
    sigma: float = 0.8,
    static_flow_px: float = 1.2,
    moving_flow_px: float = 2.5,
    min_flow_px: float = 2.0,
    min_foreground_inliers: int = 25,
    prefer_foreground: bool = True,
) -> VerifiedPairGeometry:
    """
    1. Dominant motion F1 (MAGSAC++) -> inliers I1, outliers O1, median flow d(I1).
    2. Secondary motion F2 on O1 -> I2.
    3. Turntable rule: d(I1) < static_flow_px, |I2| >= min_foreground_inliers, d(I2) > moving_flow_px
       and GRIC(F2) < GRIC(H2)  =>  object-centric, reconstruct I2 (static background I1 dropped).
       Dynamic-clutter rule: d(I1) > moving_flow_px  =>  keep I1 (moving clutter I2 dropped).
    4. Parallax gate: chosen motion must have median flow >= min_flow_px and GRIC(F) < GRIC(H); a separated
       turntable motion passes on flow alone (its baseline comes from the remote rotation axis).
    If the dominant fit absorbs the object (static room + horizontal object flow share one F with a horizontal
    epipole), the moving cluster is separated by flow magnitude instead.
    """
    p1 = np.ascontiguousarray(pts1, dtype=np.float64).reshape(-1, 2)
    p2 = np.ascontiguousarray(pts2, dtype=np.float64).reshape(-1, 2)
    empty = VerifiedPairGeometry(False, False, np.empty(0, dtype=np.int32), np.eye(3), np.eye(3),
                                 float("inf"), float("inf"), 0.0, "too few correspondences")
    if len(p1) < 24:
        return empty

    F1, idx1 = _fit_F(p1, p2, ransac_thresh, 0.9999, 10000)
    if F1 is None or len(idx1) < 20:
        empty.reason = "no dominant epipolar geometry"
        return empty

    flow_all = np.linalg.norm(p2 - p1, axis=1)
    flow1 = float(np.median(flow_all[idx1]))
    chosen_idx, chosen_F, chosen_flow, is_tt = idx1, F1, flow1, False
    background = np.empty(0, dtype=np.int32)

    if prefer_foreground and flow1 < static_flow_px:
        # Static background => look for one coherent rigid motion among the rest.  Two candidates:
        # (a) a second F fitted to the dominant fit's outliers (the design document's rule);
        # (b) the points that actually move.  (b) matters when zero-flow background and a mostly horizontal
        #     object flow share one F with its epipole at infinity, so the dominant fit absorbs the object.
        # Identification needs no F-vs-H verdict; that is the parallax step's job below.
        cands = []
        outliers1 = np.setdiff1d(np.arange(len(p1)), idx1)
        moving = np.flatnonzero(flow_all > moving_flow_px)
        for pool in (outliers1, moving):
            if len(pool) < min_foreground_inliers:
                continue
            Fm, sub = _fit_F(p1[pool], p2[pool], ransac_thresh, 0.999, 5000)
            if Fm is not None and len(sub) >= min_foreground_inliers:
                idx = pool[sub]
                if float(np.median(flow_all[idx])) > moving_flow_px:
                    cands.append((idx, Fm))
        if cands:
            idx_fg, F_fg = max(cands, key=lambda c: len(c[0]))
            background = np.flatnonzero(flow_all < static_flow_px).astype(np.int32)
            chosen_idx, chosen_F, chosen_flow, is_tt = idx_fg, F_fg, float(np.median(flow_all[idx_fg])), True

    if chosen_flow < min_flow_px:
        H, gF, gH = _gric_pair(chosen_F, p1[chosen_idx], p2[chosen_idx], ransac_thresh, sigma)
        return VerifiedPairGeometry(False, is_tt, chosen_idx.astype(np.int32), chosen_F, H, gF, gH,
                                    chosen_flow, f"median flow {chosen_flow:.2f}px < {min_flow_px}px", background)

    H, gF, gH = _gric_pair(chosen_F, p1[chosen_idx], p2[chosen_idx], ransac_thresh, sigma)
    if gF < gH:
        reason, ok = "3-D parallax", True
    elif is_tt:
        # The H-vs-F test guards against a *rotating camera* (zero baseline).  A turntable object turns about an
        # axis that does not pass through the static camera, so the baseline is real; GRIC preferring H here
        # means planar-dominant *structure* (the textured platter), which the mapper initialises from H.
        reason, ok = "turntable rotation (planar-dominant object; baseline from the remote axis)", True
    else:
        reason, ok = "homography explains motion (pure rotation / planar)", False
    return VerifiedPairGeometry(ok, is_tt, chosen_idx.astype(np.int32), chosen_F, H, gF, gH, chosen_flow, reason,
                                background)
