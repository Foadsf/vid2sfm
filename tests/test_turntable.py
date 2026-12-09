# SPDX-License-Identifier: Apache-2.0
"""Turntable path: printable mat + metric calibration, temporal masks, circular pairs, +Z canonical frame."""

import math
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

from vid2sfm import BinCamera, BinImage, BinPoint3D, _rotmat_to_qvec
from vid2sfm.geometry import qvec_to_rotmat
from vid2sfm.scene import MutableSceneStore
from vid2sfm.turntable import (A4_H_MM, A4_W_MM, ARUCO_DICT, MAT_NUM_MARKERS, _marker_corners_svg_and_world,
                               build_turntable_circular_and_crossring_pairs, calibrate_and_track_aruco_turntable,
                               canonicalize_turntable_frame_and_crop_platter, crop_platter, generate_printable_aruco_turntable_svg,
                               generate_turntable_masks)


def test_mat_svg_is_a4_metric(tmp_path):
    p = generate_printable_aruco_turntable_svg(tmp_path / "mat.svg")
    root = ET.parse(p).getroot()
    assert root.get("width") == f"{A4_W_MM}mm" and root.get("height") == f"{A4_H_MM}mm"
    assert root.get("viewBox") == f"0 0 {A4_W_MM} {A4_H_MM}"


def _mat_canvas(px_per_mm: float = 5.0) -> np.ndarray:
    """Raster the mat from the same corner model used for printing and PnP."""
    W, H = int(A4_W_MM * px_per_mm), int(A4_H_MM * px_per_mm)
    canvas = np.full((H, W), 255, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    for m in range(MAT_NUM_MARKERS):
        _mx, _my, _ang, world = _marker_corners_svg_and_world(m)
        quad = np.c_[(world[:, 0] + A4_W_MM / 2) * px_per_mm, (A4_H_MM / 2 - world[:, 1]) * px_per_mm].astype(np.float32)
        img = cv2.aruco.generateImageMarker(d, m, 240, borderBits=1)
        src = np.float32([[0, 0], [240, 0], [240, 240], [0, 240]])
        Hm = cv2.getPerspectiveTransform(src, quad)
        warped = cv2.warpPerspective(img, Hm, (W, H), flags=cv2.INTER_AREA, borderValue=255)
        mask = cv2.warpPerspective(np.full_like(img, 255), Hm, (W, H), flags=cv2.INTER_NEAREST)
        canvas[mask > 0] = warped[mask > 0]
    return canvas


def _look_at(C, target=np.zeros(3), up=np.array([0.0, 0.0, 1.0])):
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.vstack([x, y, z])


def test_aruco_calibration_recovers_focal_and_metric_poses(tmp_path):
    s = 5.0
    canvas = _mat_canvas(s)
    W, H, f_true = 1280, 960, 1150.0
    K = np.array([[f_true, 0, W / 2], [0, f_true, H / 2], [0, 0, 1]])
    # mat pixel -> mat world (mm, z = 0)
    A = np.array([[1 / s, 0, -A4_W_MM / 2], [0, -1 / s, A4_H_MM / 2], [0, 0, 1]])
    paths, centers = [], []
    for k in range(10):
        az = 2 * math.pi * k / 10
        el = math.radians(38 + 6 * math.sin(k))
        C = 330.0 * np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
        R = _look_at(C)
        t = -R @ C
        Hw = K @ np.c_[R[:, 0], R[:, 1], t] @ A
        img = cv2.warpPerspective(canvas, Hw, (W, H), flags=cv2.INTER_AREA, borderValue=120)
        p = tmp_path / f"kf_{k:06d}.png"
        cv2.imwrite(str(p), img)
        paths.append(p)
        centers.append(C)
    res = calibrate_and_track_aruco_turntable(paths)
    assert res is not None
    cams, ims = res
    fx = cams[1].params[0]
    assert abs(fx - f_true) / f_true < 0.02, fx
    by_name = {im.name: -qvec_to_rotmat(im.qvec).T @ im.tvec for im in ims.values()}
    err = [np.linalg.norm(by_name[p.name] - C) for p, C in zip(paths, centers) if p.name in by_name]
    assert len(err) >= 8
    assert np.median(err) < 3.0, err  # millimetres at 330 mm stand-off


def _turntable_frames(tmp_path, n=16):
    """Static textured room; a textured object spins in place (its silhouette sweeps a disc)."""
    rng = np.random.default_rng(1)
    H, W = 360, 480
    bg = cv2.GaussianBlur(rng.integers(40, 200, (H, W, 3), dtype=np.uint8), (0, 0), 3)
    tex = cv2.GaussianBlur(rng.integers(0, 256, (H, W, 3), dtype=np.uint8), (0, 0), 1.5)
    paths, truths = [], []
    for k in range(n):
        ang = 360.0 * k / n
        Rm = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
        t = cv2.warpAffine(tex, Rm, (W, H))
        truth = np.zeros((H, W), np.uint8)
        cv2.ellipse(truth, (W // 2, H // 2), (50, 95), ang, 0, 360, 255, -1)
        img = np.where(truth[..., None] > 0, t, bg)
        p = tmp_path / f"f_{k:03d}.png"
        cv2.imwrite(str(p), img)
        paths.append(p)
        truths.append(truth)
    plate = tmp_path / "plate.png"
    cv2.imwrite(str(plate), bg)
    return paths, truths, plate


def _mask_scores(rep, paths, truths):
    recall, iou, outside = [], [], []
    sweep = np.zeros_like(truths[0])
    for t in truths:
        sweep |= t
    sweep = cv2.dilate(sweep, np.ones((15, 15), np.uint8))
    for p, truth in zip(paths, truths):
        m = cv2.imread(str(rep.colmap_mask_dir / f"{p.name}.png"), cv2.IMREAD_GRAYSCALE) > 0
        inter = np.count_nonzero(m & (truth > 0))
        recall.append(inter / np.count_nonzero(truth))
        iou.append(inter / np.count_nonzero(m | (truth > 0)))
        outside.append(np.count_nonzero(m & (sweep == 0)) / m.size)
    return np.array(recall), np.array(iou), np.array(outside)


def test_auto_temporal_masks_are_conservative(tmp_path):
    """Without a clean plate the temporal median keeps the swept zone (never cuts the object) but must
    reject the static room."""
    paths, truths, _ = _turntable_frames(tmp_path)
    rep = generate_turntable_masks(paths, tmp_path / "work", filter_specular=False, mask_dilation_px=2)
    recall, _iou, outside = _mask_scores(rep, paths, truths)
    assert recall.min() > 0.95, recall  # measured 0.96-0.99: object texture matching the median notches edges
    assert outside.max() < 0.01, outside
    assert (rep.rgba_cutout_dir / paths[0].name).is_file()


def test_clean_plate_masks_are_tight(tmp_path):
    paths, truths, plate = _turntable_frames(tmp_path)
    rep = generate_turntable_masks(paths, tmp_path / "work", bg_plate_path=plate, filter_specular=False,
                                   mask_dilation_px=2)
    recall, iou, _ = _mask_scores(rep, paths, truths)
    assert recall.min() > 0.97, recall
    assert np.median(iou) > 0.85, iou


def test_gric_gate_separates_small_turntable_step_from_static_room():
    """Regression: static room (zero flow) + small object rotation seen side-on (mostly horizontal flow).
    One F with a horizontal epipole explains both, so the dominant-motion fit swallows the object; the gate
    must still find the moving cluster instead of rejecting the pair as 'no flow'."""
    from vid2sfm import verify_two_view_gric_and_segment

    rng = np.random.default_rng(4)
    K = np.array([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]])
    bg = rng.uniform([0, 0], [1280, 720], (400, 2))
    obj = rng.uniform([-0.25, -0.3, -0.25], [0.25, 0.3, 0.25], (120, 3))
    a = math.radians(4.0)  # one sampled turntable step
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    t = np.array([0.0, 0.0, 2.5])
    p1 = (K @ (obj + t).T).T
    p2 = (K @ (obj @ Ry.T + t).T).T
    o1, o2 = p1[:, :2] / p1[:, 2:], p2[:, :2] / p2[:, 2:]
    pts1 = np.vstack([bg, o1]) + rng.normal(0, 0.2, (520, 2))
    pts2 = np.vstack([bg, o2]) + rng.normal(0, 0.2, (520, 2))
    g = verify_two_view_gric_and_segment(pts1, pts2)
    assert g.is_turntable_foreground and g.valid_3d_parallax, g.reason
    assert np.mean(g.inlier_indices >= 400) > 0.95, "static room leaked into the object motion"


def test_gric_gate_accepts_planar_dominant_turntable_step():
    """A textured platter (a plane) dominates the moving features, so GRIC prefers H for the object cluster.
    The turntable baseline is real (remote axis), so the gate must accept; a rotating camera must not be."""
    from vid2sfm import verify_two_view_gric_and_segment

    rng = np.random.default_rng(9)
    K = np.array([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]])
    th = math.radians(35)  # camera looks down at the platter
    Rc = np.array([[1, 0, 0], [0, math.cos(th), -math.sin(th)], [0, math.sin(th), math.cos(th)]])
    t = np.array([0.0, 0.2, 2.6])
    r = np.sqrt(rng.uniform(0, 1, 300)) * 0.6
    phi = rng.uniform(0, 2 * math.pi, 300)
    platter = np.c_[r * np.cos(phi), np.zeros(300), r * np.sin(phi)]      # y = 0 plane
    box = rng.uniform([-0.12, -0.25, -0.12], [0.12, 0.0, 0.12], (40, 3))  # small object on top
    obj = np.vstack([platter, box])
    a = math.radians(6.0)
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])

    def proj(X):
        q = (K @ (X @ Rc.T + t).T).T
        return q[:, :2] / q[:, 2:]

    bg = rng.uniform([0, 0], [1280, 720], (500, 2))
    pts1 = np.vstack([bg, proj(obj)]) + rng.normal(0, 0.2, (840, 2))
    pts2 = np.vstack([bg, proj(obj @ Ry.T)]) + rng.normal(0, 0.2, (840, 2))
    g = verify_two_view_gric_and_segment(pts1, pts2)
    assert g.is_turntable_foreground and g.valid_3d_parallax, g.reason
    assert g.gric_H <= g.gric_F, "fixture should be planar-dominant (otherwise it does not test this rule)"


def test_circular_and_cross_ring_pairs():
    pairs = build_turntable_circular_and_crossring_pairs([12], np.zeros((12, 128)), intra_window=3)
    assert (0, 11) in pairs and (0, 9) in pairs  # wrap-around closure
    assert (0, 4) not in pairs
    g = np.random.default_rng(0).normal(size=(20, 128))
    g[10:] = g[:10] + 0.01  # ring 2 views look like ring 1 views
    pairs2 = build_turntable_circular_and_crossring_pairs([10, 10], g, intra_window=2, cross_ring_topk=1)
    assert all((i, 10 + i) in pairs2 for i in range(10))


def _orbit_store(axis, pivot, scale=1.0, n=24):
    a = np.asarray(axis, float)
    a /= np.linalg.norm(a)
    u = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    pivot = np.asarray(pivot, float)
    cams, ims, pts = {}, {}, {}
    for k in range(n):
        th = 2 * math.pi * k / n
        C = pivot + scale * (3.0 * (math.cos(th) * u + math.sin(th) * v) + 1.2 * a)
        z = pivot - C
        z /= np.linalg.norm(z)
        x = np.cross(z, a)  # camera +y (image down) points to world -a
        x /= np.linalg.norm(x)
        R = np.vstack([x, np.cross(z, x), z])
        cams[k + 1] = BinCamera(k + 1, 1, 640, 480, np.array([500.0, 500.0, 320.0, 240.0]))
        ims[k + 1] = BinImage(k + 1, _rotmat_to_qvec(R), -R @ C, k + 1, f"kf_{k:06d}.png", np.zeros((0, 2)),
                              np.zeros(0, np.int64))
    rng = np.random.default_rng(2)
    for j in range(300):
        h = rng.uniform(-0.1, 1.0)  # object above the platter; a few points below it
        r = rng.uniform(0, 0.8)
        th = rng.uniform(0, 2 * math.pi)
        X = pivot + scale * (r * math.cos(th) * u + r * math.sin(th) * v + h * a)
        pts[j + 1] = BinPoint3D(j + 1, X, np.array([128, 128, 128], np.uint8), 0.5, np.zeros(0, np.uint32),
                                np.zeros(0, np.uint32))
    return MutableSceneStore.from_model(cams, ims, pts)


def test_canonical_frame_puts_axis_on_z_and_trims_platter():
    st = _orbit_store(axis=[0.3, -0.8, 0.5], pivot=[2.0, -1.0, 7.0], scale=0.37)
    cal = canonicalize_turntable_frame_and_crop_platter(st)
    assert st.up_axis == "+Z"
    C = st.camera_centers()
    assert np.std(C[:, 2]) < 1e-6 * max(1.0, np.abs(C).max()) + 1e-9, "orbit must lie in a z = const plane"
    rad = np.linalg.norm(C[:, :2], axis=1)
    assert np.std(rad) / np.mean(rad) < 1e-6, "axis must pass through the origin"
    assert C[:, 2].mean() > 0, "cameras look down on the platter (+Z up)"
    assert cal.radial_circularity_rms < 1e-6
    z = np.array([p.xyz[2] for p in st.points3D.values()])
    removed, _ = crop_platter(st, float(np.percentile(z, 10)))
    assert removed > 0 and min(p.xyz[2] for p in st.points3D.values()) >= np.percentile(z, 10) - 1e-12


def test_canonicalization_rejects_too_few_views():
    st = _orbit_store(axis=[0, 0, 1], pivot=[0, 0, 0], n=3)
    with pytest.raises(ValueError):
        canonicalize_turntable_frame_and_crop_platter(st)
