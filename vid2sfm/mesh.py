# SPDX-License-Identifier: Apache-2.0
"""
Surface reconstruction fall-backs used when OpenMVS is not installed.

* Non-convex 3-D Delaunay alpha-complex boundary (keeps bores / concavities that a convex hull
  destroys), outward orientation against each facet's opposite tetrahedron vertex,
  Taubin lambda/mu volume-preserving fairing and a normalised discrete mean-curvature field.
* Screened Poisson via pycolmap (COLMAP's PoissonRecon) on PCA normals oriented towards the
  observing cameras.
The alpha boundary is a surface of the filtered complex; it is not guaranteed to be manifold or
watertight for arbitrary sparse input.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree


def taubin_smooth_and_curvature(vertices: np.ndarray, faces: np.ndarray, taubin_iters: int = 5,
                                lam: float = 0.45, mu: float = -0.47) -> Tuple[np.ndarray, np.ndarray]:
    v = np.array(vertices, dtype=np.float64, copy=True)
    n_v = len(v)
    faces = np.asarray(faces, dtype=np.int64)
    if n_v == 0 or len(faces) == 0:
        return v, np.zeros(n_v, dtype=np.float32)
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.vstack([e, e[:, [1, 0]]])
    _, ui = np.unique(e[:, 0] * n_v + e[:, 1], return_index=True)
    src, dst = e[ui, 0], e[ui, 1]
    deg = np.bincount(src, minlength=n_v).astype(np.float64)
    safe = np.maximum(deg, 1.0)[:, None]
    active = (deg > 0)[:, None]

    def step(pts: np.ndarray, w: float) -> np.ndarray:
        nb = np.zeros_like(pts)
        np.add.at(nb, src, pts[dst])
        return np.where(active, pts + w * (nb / safe - pts), pts)

    for _ in range(int(taubin_iters)):
        v = step(v, lam)
        v = step(v, mu)
    nb = np.zeros_like(v)
    np.add.at(nb, src, v[dst])
    mag = np.linalg.norm(nb / safe - v, axis=1)
    mag[~active[:, 0]] = 0.0
    ref = float(np.percentile(mag[active[:, 0]], 95)) if np.any(active) else 1.0
    return v, np.clip(mag / max(ref, 1e-12), 0.0, 1.0).astype(np.float32)


# name used by the design document
compute_discrete_mean_curvature_and_taubin_smooth = taubin_smooth_and_curvature


def reconstruct_nonconvex_alpha_mesh(xyz: np.ndarray, rgb_u8: Optional[np.ndarray] = None,
                                     alpha_multiplier: float = 3.4, taubin_iters: int = 5
                                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (vertices (V,3) f64, faces (F,3) i64, colours (V,3) f32 [0..1], curvature (V,) f32)."""
    pts = np.asarray(xyz, dtype=np.float64)
    n = len(pts)
    if n < 5:
        return pts, np.zeros((0, 3), np.int64), np.full((n, 3), 0.75, np.float32), np.zeros(n, np.float32)
    d, _ = cKDTree(pts).query(pts, k=min(7, n))
    h_med = float(np.median(d[:, 1:]))
    alpha_r = max(h_med * alpha_multiplier, 1e-9)
    try:
        simp = Delaunay(pts, qhull_options="Qbb Qc Qz Q12").simplices
    except QhullError:
        # A coplanar / collinear cloud does not span 3-D, so no tetrahedra exist; there is no surface
        # to extract. Return an empty mesh (same shape as the n < 5 early return) instead of dying.
        return pts, np.zeros((0, 3), np.int64), np.full((n, 3), 0.75, np.float32), np.zeros(n, np.float32)
    max_e2 = np.zeros(len(simp))
    for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        diff = pts[simp[:, a]] - pts[simp[:, b]]
        max_e2 = np.maximum(max_e2, np.einsum("ij,ij->i", diff, diff))
    tets = simp[max_e2 <= alpha_r * alpha_r]
    if len(tets) == 0:
        tets = simp
    tri = np.concatenate([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]])
    opp = np.concatenate([tets[:, 3], tets[:, 2], tets[:, 1], tets[:, 0]])
    key = np.sort(tri, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bnd = cnt[inv.ravel()] == 1
    f, o = tri[bnd], opp[bnd]
    nrm = np.cross(pts[f[:, 1]] - pts[f[:, 0]], pts[f[:, 2]] - pts[f[:, 0]])
    flip = np.einsum("ij,ij->i", nrm, pts[o] - pts[f[:, 0]]) > 0.0
    f[flip] = f[flip][:, [0, 2, 1]]
    v, curv = taubin_smooth_and_curvature(pts, f, taubin_iters=taubin_iters)
    if rgb_u8 is not None and len(rgb_u8) == n:
        cols = np.asarray(rgb_u8[:, :3], dtype=np.float32) / 255.0
    else:
        cols = np.full((n, 3), [0.72, 0.79, 0.88], dtype=np.float32)
    return v, f.astype(np.int64), cols, curv


def estimate_normals(xyz: np.ndarray, viewpoints: np.ndarray, k: int = 12) -> np.ndarray:
    """PCA normals; each oriented towards its nearest viewpoint (camera centre)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    n = len(xyz)
    if n < 3:
        return np.tile([0.0, 0.0, 1.0], (n, 1))
    _, idx = cKDTree(xyz).query(xyz, k=min(k, n))
    nb = xyz[idx] - xyz[idx].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    _, vecs = np.linalg.eigh(cov)
    normals = vecs[:, :, 0]
    if len(viewpoints):
        _, vi = cKDTree(np.asarray(viewpoints)).query(xyz, k=1)
        to_cam = np.asarray(viewpoints)[vi] - xyz
        normals[np.einsum("ij,ij->i", normals, to_cam) < 0] *= -1.0
    return normals


def poisson_mesh(xyz: np.ndarray, rgb: np.ndarray, viewpoints: np.ndarray, work_dir: Path,
                 depth: int = 9, trim: float = 7.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Screened Poisson through pycolmap; returns (vertices, faces, colours[0..1])."""
    import pycolmap

    from .export import read_ply_mesh, write_ply_points

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    nrm = estimate_normals(xyz, viewpoints)
    src = work_dir / "poisson_input.ply"
    out = work_dir / "poisson_mesh.ply"
    write_ply_points(src, xyz, rgb, normals=nrm, binary=False, double=False)
    opts = pycolmap.PoissonMeshingOptions()
    opts.depth = depth
    opts.trim = trim
    opts.color = 16.0
    pycolmap.poisson_meshing(str(src), str(out), opts)
    v, f, c = read_ply_mesh(out)
    return v, f, c
