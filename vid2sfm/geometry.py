# SPDX-License-Identifier: Apache-2.0
"""Rotation algebra, COLMAP camera models and similarity alignment (pure NumPy)."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

# COLMAP camera model id -> (name, number of parameters).  Kept complete so the
# binary reader can parse any model COLMAP may emit.
CAMERA_MODELS: Dict[int, Tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
    11: ("RAD_TAN_THIN_PRISM_FISHEYE", 16),
}
CAMERA_MODEL_IDS: Dict[str, int] = {name: mid for mid, (name, _n) in CAMERA_MODELS.items()}
CAMERA_MODEL_NUM_PARAMS: Dict[int, int] = {mid: n for mid, (_name, n) in CAMERA_MODELS.items()}

# Models whose projection the native bundle adjuster reproduces exactly.
EXACT_BA_MODELS = (0, 1, 2, 3, 4, 6)


def qvec_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError(f"quaternion must be 4 finite numbers (got shape {q.shape}, values {q!r})")
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        raise ValueError(f"quaternion has (near-)zero norm ({n:.3g}); a rotation cannot be recovered from it")
    q = q / n
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    """3x3 rotation -> unit quaternion (w, x, y, z) with w >= 0 (Shepperd's method)."""
    R = np.asarray(R, dtype=np.float64)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 1e-300))
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1.0 + R[1, 1] - R[0, 0] - R[2, 2], 1e-300))
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2.0 * math.sqrt(max(1.0 + R[2, 2] - R[0, 0] - R[1, 1], 1e-300))
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    q /= np.linalg.norm(q)
    return q if q[0] >= 0.0 else -q


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)


def so3_exp_batch(omega: np.ndarray) -> np.ndarray:
    """Vectorised Rodrigues exp([w]x) for (K, 3) rotation vectors -> (K, 3, 3)."""
    omega = np.atleast_2d(np.asarray(omega, dtype=np.float64))
    theta = np.linalg.norm(omega, axis=1)
    small = theta < 1e-8
    safe = np.where(small, 1.0, theta)
    k = omega / safe[:, None]
    zero = np.zeros_like(theta)
    K = np.stack(
        [
            np.stack([zero, -k[:, 2], k[:, 1]], axis=-1),
            np.stack([k[:, 2], zero, -k[:, 0]], axis=-1),
            np.stack([-k[:, 1], k[:, 0], zero], axis=-1),
        ],
        axis=-2,
    )
    # Second-order Taylor branch keeps the map smooth for finite-difference Jacobians.
    W = np.stack(
        [
            np.stack([zero, -omega[:, 2], omega[:, 1]], axis=-1),
            np.stack([omega[:, 2], zero, -omega[:, 0]], axis=-1),
            np.stack([-omega[:, 1], omega[:, 0], zero], axis=-1),
        ],
        axis=-2,
    )
    eye = np.broadcast_to(np.eye(3), K.shape)
    sin_t = np.sin(theta)[:, None, None]
    cos_1 = (1.0 - np.cos(theta))[:, None, None]
    big = eye + sin_t * K + cos_1 * (K @ K)
    taylor = eye + W + 0.5 * (W @ W)
    return np.where(small[:, None, None], taylor, big)


def so3_log(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector (axis * angle)."""
    R = np.asarray(R, dtype=np.float64)
    cos_t = max(-1.0, min(1.0, 0.5 * (float(np.trace(R)) - 1.0)))
    theta = math.acos(cos_t)
    if theta < 1e-10:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) * 0.5
    if math.pi - theta < 1e-6:
        # Near pi: axis from the dominant column of (R + I) / 2.
        B = 0.5 * (R + np.eye(3))
        axis = np.sqrt(np.clip(np.diag(B), 0.0, None))
        i = int(np.argmax(axis))
        axis = B[:, i] / max(math.sqrt(B[i, i]), 1e-12)
        return axis / np.linalg.norm(axis) * theta
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w * (theta / (2.0 * math.sin(theta)))


def camera_center(qvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    R = qvec_to_rotmat(qvec)
    return -R.T @ np.asarray(tvec, dtype=np.float64)


def params_to_full(model_id: int, params: np.ndarray, width: int, height: int) -> Tuple[np.ndarray, bool]:
    """
    Normalise COLMAP intrinsics to the 12-vector
    [fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6] of the OpenCV rational model.
    Returns (vector, exact) where exact=False means the model was approximated as pinhole.
    """
    p = np.asarray(params, dtype=np.float64)
    out = np.zeros(12, dtype=np.float64)
    exact = True
    if model_id == 0:
        out[:4] = [p[0], p[0], p[1], p[2]]
    elif model_id == 1:
        out[:4] = p[:4]
    elif model_id == 2:
        out[:5] = [p[0], p[0], p[1], p[2], p[3]]
    elif model_id == 3:
        out[:6] = [p[0], p[0], p[1], p[2], p[3], p[4]]
    elif model_id == 4:
        out[:8] = p[:8]
    elif model_id == 6:
        out[:12] = p[:12]
    else:
        exact = False
        if model_id in (8, 9, 7):
            out[:4] = [p[0], p[0], p[1], p[2]]
        elif len(p) >= 4:
            out[:4] = p[:4]
        else:
            out[:4] = [max(width, height) * 1.2, max(width, height) * 1.2, width * 0.5, height * 0.5]
    return out, exact


def scale_focal_in_params(model_id: int, params: np.ndarray, alpha: float) -> np.ndarray:
    """Multiply the focal length(s) of a COLMAP parameter vector by alpha."""
    p = np.array(params, dtype=np.float64, copy=True)
    if model_id in (0, 2, 3, 7, 8, 9):
        p[0] *= alpha
    else:
        p[0] *= alpha
        p[1] *= alpha
    return p


def distort_normalized(xn: np.ndarray, yn: np.ndarray, intr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Apply the OpenCV rational + tangential model to normalised coordinates.
    `intr` is (N, 12) or (12,) in the params_to_full layout."""
    intr = np.atleast_2d(intr)
    k1, k2, p1, p2 = intr[:, 4], intr[:, 5], intr[:, 6], intr[:, 7]
    k3, k4, k5, k6 = intr[:, 8], intr[:, 9], intr[:, 10], intr[:, 11]
    r2 = xn * xn + yn * yn
    r4 = r2 * r2
    r6 = r4 * r2
    rad = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / (1.0 + k4 * r2 + k5 * r4 + k6 * r6)
    xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
    yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
    return xd, yd


def project_points(Xc: np.ndarray, intr: np.ndarray, alpha: np.ndarray | float = 1.0) -> np.ndarray:
    """Project camera-frame points (N, 3) with intrinsics (N, 12) or (12,) to pixels (N, 2)."""
    Xc = np.asarray(Xc, dtype=np.float64)
    intr = np.atleast_2d(intr)
    z = Xc[:, 2]
    inv_z = 1.0 / np.where(np.abs(z) < 1e-9, np.copysign(1e-9, z + 1e-30), z)
    xd, yd = distort_normalized(Xc[:, 0] * inv_z, Xc[:, 1] * inv_z, intr)
    a = np.asarray(alpha, dtype=np.float64)
    return np.column_stack([a * intr[:, 0] * xd + intr[:, 2], a * intr[:, 1] * yd + intr[:, 3]])


def umeyama_sim3(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> Tuple[float, np.ndarray, np.ndarray]:
    """Least-squares similarity (s, R, t) with dst ~= s * R @ src + t (Umeyama 1991)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if len(src) < 3 or len(src) != len(dst):
        raise ValueError("umeyama_sim3 needs >= 3 corresponding points")
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_s = float(np.mean(np.sum(xs * xs, axis=1)))
    s = float(np.trace(np.diag(D) @ S) / var_s) if with_scale and var_s > 0 else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t
