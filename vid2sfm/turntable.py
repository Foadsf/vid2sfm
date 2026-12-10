# SPDX-License-Identifier: Apache-2.0
"""
Turntable photogrammetry (model layer, no Qt).

1. Printable plain-white A4 ArUco ring mat (1:1 metric SVG) + rank-safe calibration and IPPE
   millimetre SE(3) tracking (Z = 0 on the platter, origin at the ring centre).
2. Foreground silhouette (border-seeded temporal variance + hole closure, or an empty-platter
   reference plate) and stationary specular-glare masks, written as COLMAP masks
   (`<mask_dir>/<image>.png`, e.g. kf_000000.png.png) and RGBA cut-outs for 3DGS.
3. Circular modulo-N view graph per elevation ring + cross-ring global-descriptor retrieval.
4. Lie-algebra SVD screw-axis recovery, Kasa orbit-centre fit, canonical +Z-up frame with the
   platter at the origin, optional platter slicing; and Sim(3) fusion with the ArUco mm frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .colmap_io import BinCamera, BinImage
from .geometry import qvec_to_rotmat, rotmat_to_qvec, so3_log, umeyama_sim3
from .mesh import taubin_smooth_and_curvature
from .scene import MutableSceneStore

A4_W_MM = 210.0
A4_H_MM = 297.0
MAT_NUM_MARKERS = 16
MAT_RING_RADIUS_MM = 78.0
MAT_MARKER_SIZE_MM = 18.0
ARUCO_DICT = cv2.aruco.DICT_4X4_50


def _marker_corners_svg_and_world(marker_id: int, num_markers: int = MAT_NUM_MARKERS,
                                  ring_radius_mm: float = MAT_RING_RADIUS_MM,
                                  marker_size_mm: float = MAT_MARKER_SIZE_MM) -> Tuple[float, float, float, np.ndarray]:
    """Single source of truth for printing and PnP.  Returns (mx_svg, my_svg, angle_deg, world 4x3 mm)
    with corners in cv2.aruco order [TL, TR, BR, BL]; world +X right, +Y up-page, +Z out of the platter."""
    cx_svg, cy_svg = A4_W_MM * 0.5, A4_H_MM * 0.5
    phi = 2.0 * math.pi * marker_id / float(num_markers)
    mx = cx_svg + ring_radius_mm * math.cos(phi)
    my = cy_svg + ring_radius_mm * math.sin(phi)
    rot = phi + 0.5 * math.pi
    half = 0.5 * marker_size_mm
    local = np.array([[-half, -half], [half, -half], [half, half], [-half, half]], dtype=np.float64)
    c, s = math.cos(rot), math.sin(rot)
    pts = local @ np.array([[c, -s], [s, c]]).T + np.array([mx, my])
    world = np.zeros((4, 3))
    world[:, 0] = pts[:, 0] - cx_svg
    world[:, 1] = cy_svg - pts[:, 1]
    return mx, my, math.degrees(rot), world


def generate_printable_aruco_turntable_svg(svg_path: Path, num_markers: int = MAT_NUM_MARKERS,
                                           ring_radius_mm: float = MAT_RING_RADIUS_MM,
                                           marker_size_mm: float = MAT_MARKER_SIZE_MM) -> Path:
    """1:1 metric A4 vector mat on a plain white background (ink-saving hairlines)."""
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    cx, cy = A4_W_MM * 0.5, A4_H_MM * 0.5
    inner = ring_radius_mm - 0.85 * marker_size_mm
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{A4_W_MM}mm" height="{A4_H_MM}mm" '
        f'viewBox="0 0 {A4_W_MM} {A4_H_MM}">',
        f'  <rect x="0" y="0" width="{A4_W_MM}" height="{A4_H_MM}" fill="#FFFFFF"/>',
        f'  <circle cx="{cx}" cy="{cy}" r="{inner:.2f}" fill="none" stroke="#000000" stroke-width="0.25" '
        'stroke-dasharray="2,2"/>',
        f'  <line x1="{cx - 6}" y1="{cy}" x2="{cx + 6}" y2="{cy}" stroke="#000000" stroke-width="0.3"/>',
        f'  <line x1="{cx}" y1="{cy - 6}" x2="{cx}" y2="{cy + 6}" stroke="#000000" stroke-width="0.3"/>',
        '  <line x1="55.0" y1="278.0" x2="155.0" y2="278.0" stroke="#000000" stroke-width="0.45"/>',
        '  <line x1="55.0" y1="275.5" x2="55.0" y2="280.5" stroke="#000000" stroke-width="0.45"/>',
        '  <line x1="155.0" y1="275.5" x2="155.0" y2="280.5" stroke="#000000" stroke-width="0.45"/>',
        '  <text x="105.0" y="274.5" font-family="monospace" font-size="3.2" text-anchor="middle" fill="#000000">'
        'VERIFY 100.0 mm AFTER PRINTING AT 100% SCALE (DICT_4X4_50)</text>',
    ]
    cell = marker_size_mm / 6.0
    half = 0.5 * marker_size_mm
    for mid in range(num_markers):
        mx, my, ang, _ = _marker_corners_svg_and_world(mid, num_markers, ring_radius_mm, marker_size_mm)
        grid = cv2.aruco.generateImageMarker(d, mid, 6)
        out.append(f'  <g transform="translate({mx:.4f},{my:.4f}) rotate({ang:.4f})">')
        for r in range(6):
            for c in range(6):
                if grid[r, c] == 0:
                    out.append(f'    <rect x="{-half + c * cell:.4f}" y="{-half + r * cell:.4f}" '
                               f'width="{cell + 0.02:.4f}" height="{cell + 0.02:.4f}" fill="#000000"/>')
        out.append("  </g>")
    out.append("</svg>\n")
    svg_path = Path(svg_path)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text("\n".join(out), encoding="utf-8")
    return svg_path


def calibrate_and_track_aruco_turntable(frame_paths: Sequence[Path], multi_elevation: bool = False
                                        ) -> Optional[Tuple[Dict[int, BinCamera], Dict[int, BinImage]]]:
    """Shared-intrinsics calibration from the mat + per-frame mm poses (IPPE + LM).
    Single-elevation passes lock principal point / aspect / higher distortion terms (critical motion)."""
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), _detector_params())
    lut = {m: _marker_corners_svg_and_world(m)[3].astype(np.float32) for m in range(MAT_NUM_MARKERS)}
    objs, imgs, valid = [], [], []
    size = (0, 0)
    for fp in frame_paths:
        g = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        size = (g.shape[1], g.shape[0])
        corners, ids, _ = det.detectMarkers(g)
        if ids is None:
            continue
        o_f, i_f = [], []
        for quad, mid in zip(corners, ids.ravel()):
            if int(mid) in lut:
                o_f.append(lut[int(mid)])
                i_f.append(quad.reshape(4, 2).astype(np.float32))
        if len(o_f) >= 3:
            objs.append(np.vstack(o_f))
            imgs.append(np.vstack(i_f))
            valid.append(Path(fp))
    if len(valid) < 4 or size == (0, 0):
        return None
    w, h = size
    f0 = 1.2 * max(w, h)
    K0 = np.array([[f0, 0, w * 0.5], [0, f0, h * 0.5], [0, 0, 1.0]])
    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_ZERO_TANGENT_DIST
    if not multi_elevation:
        flags |= cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3
    _rms, K, dist, _, _ = cv2.calibrateCamera(objs, imgs, size, K0, np.zeros(5), flags=flags)
    dd = dist.ravel()
    cams = {1: BinCamera(1, 4, w, h, np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2], dd[0], dd[1], dd[2], dd[3]]))}
    ims: Dict[int, BinImage] = {}
    for idx, (fp, o, i) in enumerate(zip(valid, objs, imgs), start=1):
        ok, rvec, tvec = cv2.solvePnP(o, i, K, dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        rvec, tvec = cv2.solvePnPRefineLM(o, i, K, dist, rvec, tvec)
        R, _ = cv2.Rodrigues(rvec)
        ims[idx] = BinImage(idx, rotmat_to_qvec(R), tvec.ravel().astype(np.float64), 1, fp.name,
                            i.astype(np.float64), np.full(len(i), -1, dtype=np.int64))
    return (cams, ims) if len(ims) >= 4 else None


def _detector_params():
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return p


def detect_mat_quads(gray: np.ndarray) -> List[np.ndarray]:
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), _detector_params())
    corners, ids, _ = det.detectMarkers(gray)
    return [] if ids is None else [c.reshape(4, 2) for c in corners]


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TurntableMaskReport:
    colmap_mask_dir: Path
    rgba_cutout_dir: Path
    mean_foreground_ratio: float
    mean_specular_ratio: float


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill interior holes of a binary mask by flooding the background from the border."""
    h, w = mask.shape
    padded = np.zeros((h + 2, w + 2), np.uint8)
    padded[1:-1, 1:-1] = mask
    flood = padded.copy()
    cv2.floodFill(flood, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 255)
    return (padded | cv2.bitwise_not(flood))[1:-1, 1:-1]


def compute_turntable_mask(bgr: np.ndarray, bg_small: np.ndarray, hull_small: np.ndarray, fg_diff_thresh: float,
                           mask_dilation_px: int, filter_specular: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (solid_silhouette, colmap_mask, glare) for one frame."""
    H, W = bgr.shape[:2]
    bg = cv2.resize(bg_small, (W, H), interpolation=cv2.INTER_LINEAR)
    hull = cv2.resize(hull_small, (W, H), interpolation=cv2.INTER_NEAREST)
    diff = np.max(np.abs(bgr.astype(np.float32) - bg), axis=2)
    fg = ((diff > fg_diff_thresh) & (hull > 0)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(1, 2 * mask_dilation_px + 1),) * 2)
    fg = cv2.dilate(cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k), k)
    solid = _fill_holes(fg)
    if np.count_nonzero(solid) < 0.02 * H * W:  # macro shot filling the frame: keep everything
        solid[:] = 255
    glare = np.zeros_like(solid)
    colmap = solid.copy()
    if filter_specular:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        glare = ((hsv[:, :, 2] > 246) & (hsv[:, :, 1] < 28) & (solid > 0)).astype(np.uint8) * 255
        glare = cv2.dilate(glare, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        colmap[glare > 0] = 0
    return solid, colmap, glare


def temporal_background_model(frame_paths: Sequence[Path], bg_plate_path: Optional[Path] = None,
                              fg_diff_thresh: float = 18.0) -> Tuple[np.ndarray, np.ndarray]:
    small = []
    for fp in frame_paths:
        bgr = cv2.imread(str(fp), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Unreadable frame: {fp}")
        small.append(cv2.resize(bgr, (320, 240), interpolation=cv2.INTER_AREA).astype(np.float32))
    stack = np.stack(small)
    if bg_plate_path and Path(bg_plate_path).is_file():
        bg = cv2.resize(cv2.imread(str(bg_plate_path), cv2.IMREAD_COLOR), (320, 240),
                        interpolation=cv2.INTER_AREA).astype(np.float32)
    else:
        bg = np.median(stack, axis=0)
    std = np.max(np.std(stack, axis=0), axis=2)
    env = (std > 0.55 * fg_diff_thresh).astype(np.uint8) * 255
    hull = cv2.morphologyEx(env, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    if hull[0, 0] == 0:
        hull = _fill_holes(hull)
    if bg_plate_path and Path(bg_plate_path).is_file():
        hull[:] = 255  # exact subtraction: no need to restrict to the swept envelope
    return bg, hull


def generate_turntable_masks(frame_paths: Sequence[Path], work_dir: Path, bg_plate_path: Optional[Path] = None,
                             filter_specular: bool = True, fg_diff_thresh: float = 18.0,
                             mask_dilation_px: int = 7) -> TurntableMaskReport:
    work_dir = Path(work_dir)
    cm_dir, rgba_dir = work_dir / "colmap_masks", work_dir / "rgba_cutouts"
    cm_dir.mkdir(parents=True, exist_ok=True)
    rgba_dir.mkdir(parents=True, exist_ok=True)
    bg, hull = temporal_background_model(frame_paths, bg_plate_path, fg_diff_thresh)
    fg_r, sp_r = [], []
    for fp in frame_paths:
        fp = Path(fp)
        bgr = cv2.imread(str(fp), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Unreadable frame: {fp}")
        solid, colmap, glare = compute_turntable_mask(bgr, bg, hull, fg_diff_thresh, mask_dilation_px, filter_specular)
        fg_r.append(np.count_nonzero(solid) / solid.size)
        sp_r.append(np.count_nonzero(glare) / max(1, np.count_nonzero(solid)))
        cv2.imwrite(str(cm_dir / f"{fp.name}.png"), colmap)
        bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        bgra[solid == 0] = (0, 0, 0, 0)
        bgra[:, :, 3] = solid
        cv2.imwrite(str(rgba_dir / fp.name), bgra)
    return TurntableMaskReport(cm_dir, rgba_dir, float(np.mean(fg_r)), float(np.mean(sp_r)))


def preview_mask_overlay(frame_path: Path, bg: np.ndarray, hull: np.ndarray, fg_diff_thresh: float = 18.0,
                         mask_dilation_px: int = 7, filter_specular: bool = True) -> np.ndarray:
    """BGR overlay for UI preview: emerald silhouette outline, magenta glare, amber ArUco quads."""
    bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    solid, _cm, glare = compute_turntable_mask(bgr, bg, hull, fg_diff_thresh, mask_dilation_px, filter_specular)
    out = (bgr.astype(np.float32) * np.where(solid[..., None] > 0, 1.0, 0.35)).astype(np.uint8)
    out[glare > 0] = (0.4 * out[glare > 0] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
    cnts, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (129, 185, 16), max(2, bgr.shape[1] // 400))
    for q in detect_mat_quads(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)):
        cv2.polylines(out, [q.astype(np.int32)], True, (36, 191, 251), 2)
    return out


# ---------------------------------------------------------------------------
# View graph
# ---------------------------------------------------------------------------

def build_turntable_circular_and_crossring_pairs(ring_frame_counts: Sequence[int], global_descriptors: np.ndarray,
                                                 intra_window: int = 8, cross_ring_topk: int = 5
                                                 ) -> List[Tuple[int, int]]:
    pairs = set()
    offsets = []
    cur = 0
    for cnt in ring_frame_counts:
        offsets.append((cur, cnt))
        for li in range(cnt):
            for step in range(1, min(intra_window + 1, cnt)):
                a, b = cur + li, cur + (li + step) % cnt
                if a != b:
                    pairs.add((min(a, b), max(a, b)))
        cur += cnt
    if len(offsets) > 1 and len(global_descriptors) == cur:
        g = np.asarray(global_descriptors, dtype=np.float64)
        g = g / np.where(np.linalg.norm(g, axis=1, keepdims=True) < 1e-9, 1.0, np.linalg.norm(g, axis=1, keepdims=True))
        for r in range(len(offsets)):
            s0, n0 = offsets[r]
            for q in range(r + 1, len(offsets)):
                s1, n1 = offsets[q]
                sim = g[s0:s0 + n0] @ g[s1:s1 + n1].T
                k = min(cross_ring_topk, n1)
                for i in range(n0):
                    for j in np.argpartition(-sim[i], k - 1)[:k]:
                        pairs.add((s0 + i, s1 + int(j)))
    return sorted(pairs)


def global_descriptor(desc_rootsift: np.ndarray) -> np.ndarray:
    """Mean RootSIFT descriptor (cheap global retrieval signature)."""
    if len(desc_rootsift) == 0:
        return np.zeros(128)
    return np.asarray(desc_rootsift, dtype=np.float64).mean(axis=0)


# ---------------------------------------------------------------------------
# Canonical frame
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TurntableAxisCalibration:
    axis_world_before: Tuple[float, float, float]
    pivot_world_before: Tuple[float, float, float]
    mean_orbit_radius: float
    radial_circularity_rms: float


def canonicalize_turntable_frame_and_crop_platter(store: MutableSceneStore,
                                                  ring_frame_counts: Optional[Sequence[int]] = None,
                                                  enforce_circular_heights: bool = False,
                                                  platter_cut_z: Optional[float] = None) -> TurntableAxisCalibration:
    ims = sorted(store.images.values(), key=lambda im: im.name)
    m = len(ims)
    if m < 4:
        raise ValueError("Need at least 4 registered views for turntable axis estimation.")
    counts = list(ring_frame_counts) if ring_frame_counts else [m]
    if sum(counts) != m:
        counts = [m]
    Rs = [qvec_to_rotmat(im.qvec) for im in ims]
    C = np.array([-R.T @ im.tvec for R, im in zip(Rs, ims)])

    omegas, ups = [], []
    cur = 0
    for cnt in counts:
        for k in range(cnt - 1):
            i = cur + k
            w = so3_log(Rs[i].T @ Rs[i + 1])
            if np.linalg.norm(w) > 1e-4:
                omegas.append(w)
            ups.append(-Rs[i].T @ np.array([0.0, 1.0, 0.0]))
        cur += cnt
    if len(omegas) >= 3:
        W = np.vstack(omegas)
        signs = np.where(W @ W[0] >= 0.0, 1.0, -1.0)[:, None]
        a = np.linalg.svd(W * signs, full_matrices=False)[2][0]
    else:
        a = np.linalg.svd(C - C.mean(axis=0), full_matrices=False)[2][-1]
    a /= np.linalg.norm(a)
    if ups and float(np.dot(a, np.mean(ups, axis=0))) < 0.0:
        a = -a

    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ref, a)
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    xy = np.column_stack([C @ u, C @ v])
    A = np.zeros((m, 2 + len(counts)))
    A[:, 0], A[:, 1] = 2.0 * xy[:, 0], 2.0 * xy[:, 1]
    cur = 0
    for r, cnt in enumerate(counts):
        A[cur:cur + cnt, 2 + r] = 1.0
        cur += cnt
    sol = np.linalg.lstsq(A, xy[:, 0] ** 2 + xy[:, 1] ** 2, rcond=None)[0]
    x0, y0 = float(sol[0]), float(sol[1])
    radii = np.hypot(xy[:, 0] - x0, xy[:, 1] - y0)

    geom = store.mesh_vertices if len(store.mesh_vertices) else store.sparse_arrays()[0]
    z0 = float(np.percentile(geom @ a, 2.0)) if len(geom) else float(np.mean(C @ a))
    pivot = x0 * u + y0 * v + z0 * a
    R_align = np.vstack([u, v, a])

    store.apply_similarity(1.0, R_align, -R_align @ pivot)
    if enforce_circular_heights and len(counts) == 1:
        zmed = float(np.median((C - pivot) @ a))
        for im in store.images.values():
            Rw = qvec_to_rotmat(im.qvec)
            Cn = -Rw.T @ im.tvec
            Cn[2] = zmed
            im.tvec = -Rw @ Cn
    store.up_axis = "+Z"
    geom_after = store.mesh_vertices if len(store.mesh_vertices) else store.sparse_arrays()[0]
    if len(geom_after):
        store.platter_radius = float(np.percentile(np.hypot(geom_after[:, 0], geom_after[:, 1]), 98)) * 1.2
    if platter_cut_z is not None:
        crop_platter(store, float(platter_cut_z))
    store.refresh_records()
    return TurntableAxisCalibration(tuple(float(x) for x in a), tuple(float(x) for x in pivot),
                                    float(np.mean(radii)), float(np.std(radii)))


def crop_platter(store: MutableSceneStore, z_cut: float) -> Tuple[int, int]:
    """Remove sparse points and mesh triangles below z = z_cut (canonical frame). Returns removed counts."""
    n_p0, n_f0 = len(store.points3D), len(store.mesh_faces)
    kept = {pid: p for pid, p in store.points3D.items() if p.xyz[2] >= z_cut}
    if len(kept) >= 4:
        dead = np.array([pid for pid in store.points3D if pid not in kept], dtype=np.int64)
        store.points3D = kept
        if len(dead):
            for im in store.images.values():
                im.point3D_ids[np.isin(im.point3D_ids, dead)] = -1
    if len(store.dense_points):
        keep_d = store.dense_points[:, 2] >= z_cut
        store.dense_points = store.dense_points[keep_d]
        if len(store.dense_colors) == len(keep_d):
            store.dense_colors = store.dense_colors[keep_d]
    if len(store.mesh_vertices) >= 3 and len(store.mesh_faces):
        keep_v = store.mesh_vertices[:, 2] >= z_cut
        F = store.mesh_faces
        fk = keep_v[F[:, 0]] & keep_v[F[:, 1]] & keep_v[F[:, 2]]
        if np.any(fk):
            Fs = F[fk]
            used = np.unique(Fs.ravel())
            remap = np.full(len(store.mesh_vertices), -1, np.int64)
            remap[used] = np.arange(len(used))
            store.mesh_vertices = store.mesh_vertices[used]
            store.mesh_faces = remap[Fs]
            if len(store.mesh_colors):
                store.mesh_colors = store.mesh_colors[used]
            _, store.vertex_curvature = taubin_smooth_and_curvature(store.mesh_vertices, store.mesh_faces, 0)
    return n_p0 - len(store.points3D), n_f0 - len(store.mesh_faces)


def fuse_aruco_metric_frame(store: MutableSceneStore, aruco_images: Dict[int, BinImage]) -> Dict[str, float]:
    """Sim(3)-align SfM camera centres onto the ArUco millimetre poses (Umeyama): the model lands in
    true mm with Z = 0 on the mat and +Z up.  Needs >= 3 frames tracked by both."""
    by_name = {im.name: -qvec_to_rotmat(im.qvec).T @ im.tvec for im in aruco_images.values()}
    src, dst = [], []
    for im in store.images.values():
        if im.name in by_name:
            src.append(-qvec_to_rotmat(im.qvec).T @ im.tvec)
            dst.append(by_name[im.name])
    if len(src) < 3:
        raise ValueError(f"only {len(src)} keyframes tracked by both SfM and the ArUco mat (need >= 3)")
    src, dst = np.array(src), np.array(dst)
    s, R, t = umeyama_sim3(src, dst)
    resid = np.linalg.norm((s * src @ R.T + t) - dst, axis=1)
    store.apply_similarity(s, R, t)
    store.is_metric_calibrated = True
    store.unit_name = "mm"
    store.up_axis = "+Z"
    store.platter_radius = MAT_RING_RADIUS_MM + MAT_MARKER_SIZE_MM
    return {"scale": float(s), "frames": int(len(src)), "center_rms_mm": float(np.sqrt(np.mean(resid ** 2)))}
