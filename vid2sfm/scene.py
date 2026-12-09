# SPDX-License-Identifier: Apache-2.0
"""
Live reconstruction state shared by the CLI pipeline, the turntable engine and the Studio model:
sparse COLMAP model + surface mesh, camera inspection records, vectorised Moller-Trumbore ray
picking and exact Sim(3) -> SE(3) metric rescaling / rigid re-framing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .colmap_io import BinCamera, BinImage, BinPoint3D
from .geometry import qvec_to_rotmat, rotmat_to_qvec
from .keyframes import KeyframeDiagnostic


@dataclass(frozen=True)
class CameraInspectionRecord:
    index: int
    image_id: int
    name: str
    image_path: str
    optical_center: Tuple[float, float, float]
    focal_px: Tuple[float, float]
    principal_px: Tuple[float, float]
    resolution: Tuple[int, int]
    sharpness: float
    delta_gric: float


@dataclass
class MutableSceneStore:
    cameras: Dict[int, BinCamera]
    images: Dict[int, BinImage]
    points3D: Dict[int, BinPoint3D]
    mesh_vertices: np.ndarray
    mesh_faces: np.ndarray
    mesh_colors: np.ndarray
    vertex_curvature: np.ndarray
    camera_records: List[CameraInspectionRecord]
    rms_reproj_px: float = 0.0
    turntable_detected: bool = False
    is_metric_calibrated: bool = False
    unit_name: str = "Sim(3)"
    up_axis: str = "-Y"  # "-Y": COLMAP camera convention (y down); "+Z": canonical turntable frame
    keyframes_dir: str = ""
    diagnostics: List[KeyframeDiagnostic] = field(default_factory=list)
    platter_radius: float = 0.0
    dense_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    dense_colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.uint8))

    @staticmethod
    def from_model(cameras, images, points3D, keyframes_dir: Optional[Path] = None,
                   diagnostics: Sequence[KeyframeDiagnostic] = ()) -> "MutableSceneStore":
        diags = list(diagnostics)
        st = MutableSceneStore(cameras, images, points3D, np.zeros((0, 3)), np.zeros((0, 3), np.int64),
                               np.zeros((0, 3), np.float32), np.zeros(0, np.float32), [],
                               keyframes_dir=str(keyframes_dir or ""), diagnostics=diags)
        st.refresh_records()
        return st

    def sparse_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.points3D:
            return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
        return (np.array([p.xyz for p in self.points3D.values()], dtype=np.float64),
                np.array([p.rgb for p in self.points3D.values()], dtype=np.uint8))

    def camera_centers(self) -> np.ndarray:
        ims = sorted(self.images.values(), key=lambda im: im.name)
        if not ims:
            return np.zeros((0, 3))
        return np.array([-qvec_to_rotmat(im.qvec).T @ im.tvec for im in ims])

    def refresh_records(self) -> None:
        self.camera_records = build_camera_inspection_records(
            self.cameras, self.images, Path(self.keyframes_dir) if self.keyframes_dir else None, self.diagnostics)

    def apply_similarity(self, s: float, R: np.ndarray, t: np.ndarray) -> None:
        """X' = s R X + t applied to cameras, sparse points and mesh (exact Sim(3) action)."""
        R = np.asarray(R, dtype=np.float64)
        t = np.asarray(t, dtype=np.float64)
        for im in self.images.values():
            Rw = qvec_to_rotmat(im.qvec)
            C = -Rw.T @ im.tvec
            C2 = s * R @ C + t
            Rw2 = Rw @ R.T
            im.qvec = rotmat_to_qvec(Rw2)
            im.tvec = -Rw2 @ C2
        for p in self.points3D.values():
            p.xyz = s * R @ p.xyz + t
        if len(self.mesh_vertices):
            self.mesh_vertices = s * self.mesh_vertices @ R.T + t
        if len(self.dense_points):
            self.dense_points = s * self.dense_points @ R.T + t
        self.refresh_records()


def build_camera_inspection_records(cameras: Dict[int, BinCamera], images: Dict[int, BinImage],
                                    keyframes_dir: Optional[Path],
                                    diagnostics: Sequence[KeyframeDiagnostic]) -> List[CameraInspectionRecord]:
    by_name = {d.filename: d for d in diagnostics}
    recs: List[CameraInspectionRecord] = []
    for idx, im in enumerate(sorted(images.values(), key=lambda x: x.name)):
        C = -qvec_to_rotmat(im.qvec).T @ im.tvec
        cam = cameras.get(im.camera_id)
        if cam is not None and len(cam.params) >= 3:
            p = cam.params
            if cam.model_id in (0, 2, 3, 7, 8, 9):
                fx = fy = float(p[0])
                cx, cy = float(p[1]), float(p[2])
            else:
                fx, fy, cx, cy = float(p[0]), float(p[1]), float(p[2]), float(p[3])
            w, h = cam.width, cam.height
        else:
            fx, fy, cx, cy, w, h = 1500.0, 1500.0, 960.0, 540.0, 1920, 1080
        d = by_name.get(im.name)
        img_p = ""
        if keyframes_dir is not None and (Path(keyframes_dir) / im.name).is_file():
            img_p = str(Path(keyframes_dir) / im.name)
        recs.append(CameraInspectionRecord(idx, im.image_id, im.name, img_p, (float(C[0]), float(C[1]), float(C[2])),
                                           (round(fx, 2), round(fy, 2)), (round(cx, 2), round(cy, 2)), (w, h),
                                           d.sharpness if d else 0.0, d.delta_gric if d else 0.0))
    return recs


def ray_pick_scene_point(store: MutableSceneStore, ray_origin: np.ndarray, ray_dir: np.ndarray) -> Optional[np.ndarray]:
    """Nearest hit of a world ray with the mesh (vectorised Moller-Trumbore); falls back to the
    sparse point closest to the ray within an adaptive cylinder."""
    o = np.asarray(ray_origin, dtype=np.float64)
    d = np.asarray(ray_dir, dtype=np.float64)
    nd = np.linalg.norm(d)
    if nd < 1e-12:
        return None
    d = d / nd
    V, F = store.mesh_vertices, store.mesh_faces
    if len(V) >= 3 and len(F):
        v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        e1, e2 = v1 - v0, v2 - v0
        h = np.cross(d[None, :], e2)
        a = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(a) > 1e-12
        if np.any(ok):
            inv = np.zeros_like(a)
            inv[ok] = 1.0 / a[ok]
            s = o[None, :] - v0
            u = inv * np.einsum("ij,ij->i", s, h)
            q = np.cross(s, e1)
            v = inv * (q @ d)
            t = inv * np.einsum("ij,ij->i", e2, q)
            hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
            if np.any(hit):
                return o + float(np.min(t[hit])) * d
    if store.points3D:
        pts, _ = store.sparse_arrays()
        rel = pts - o
        tp = rel @ d
        fr = tp > 1e-9
        if np.any(fr):
            perp = np.linalg.norm(rel[fr] - np.outer(tp[fr], d), axis=1)
            span = float(np.max(np.ptp(pts, axis=0))) if len(pts) > 1 else 1.0
            close = perp <= max(span * 0.035, 1e-9)
            if np.any(close):
                cand = pts[fr][close]
                return cand[int(np.argmin(tp[fr][close]))].copy()
    return None


def ray_pick_camera_frustum(store: MutableSceneStore, ray_origin: np.ndarray, ray_dir: np.ndarray,
                            pick_radius_world: float) -> Optional[CameraInspectionRecord]:
    if not store.camera_records:
        return None
    o = np.asarray(ray_origin, dtype=np.float64)
    d = np.asarray(ray_dir, dtype=np.float64)
    d = d / max(np.linalg.norm(d), 1e-12)
    C = np.array([c.optical_center for c in store.camera_records])
    rel = C - o
    tp = rel @ d
    dist = np.linalg.norm(rel - np.outer(tp, d), axis=1)
    ok = (tp > 1e-9) & (dist <= pick_radius_world)
    if not np.any(ok):
        return None
    cand = np.flatnonzero(ok)
    return store.camera_records[int(cand[np.argmin(dist[cand])])]


def apply_metric_scale_to_store(store: MutableSceneStore, scale_factor: float, unit_name: str = "mm") -> None:
    s = float(scale_factor)
    if not (s > 0.0 and math.isfinite(s)):
        raise ValueError(f"Invalid metric scale factor: {scale_factor}")
    for im in store.images.values():
        im.tvec = im.tvec * s
    for p in store.points3D.values():
        p.xyz = p.xyz * s
    if len(store.mesh_vertices):
        store.mesh_vertices = store.mesh_vertices * s
    if len(store.dense_points):
        store.dense_points = store.dense_points * s
    store.platter_radius *= s
    store.camera_records = [replace(r, optical_center=tuple(float(x) * s for x in r.optical_center))
                            for r in store.camera_records]
    store.is_metric_calibrated = True
    store.unit_name = unit_name
