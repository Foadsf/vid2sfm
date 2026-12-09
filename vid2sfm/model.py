# SPDX-License-Identifier: Apache-2.0
"""
Studio Model layer (zero Qt imports): workflow presets, GPU buffer packing, the synthetic
metrology specimen and the pipeline adapter used by the ViewModel's worker thread.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from .colmap_io import BinCamera, BinImage, BinPoint3D
from .export import ALL_MESH_FORMATS, ALL_PC_FORMATS
from .geometry import qvec_to_rotmat, rotmat_to_qvec
from .keyframes import KeyframeDiagnostic, VideoMetadata, probe_video
from .mesh import taubin_smooth_and_curvature
from .pipeline import (PipelineCallbacks, PipelineConfig, StageProgressEvent, export_store, run_pipeline)
from .runtime import CancelToken
from .scene import (CameraInspectionRecord, MutableSceneStore, apply_metric_scale_to_store,
                    build_camera_inspection_records, ray_pick_camera_frustum, ray_pick_scene_point)

__all__ = [
    "ALL_MESH_FORMATS", "ALL_PC_FORMATS", "CameraInspectionRecord", "KeyframeDiagnostic", "MutableSceneStore",
    "PipelineConfig", "SceneGeometryPayload", "StageProgressEvent", "VideoMetadata", "WORKFLOW_PRESETS",
    "WorkflowPreset", "apply_metric_scale_to_store", "execute_pipeline_with_callbacks",
    "export_calibrated_store_artifacts", "generate_synthetic_metrology_demo", "pack_store_to_gpu_payload",
    "probe_video_metadata", "ray_pick_camera_frustum", "ray_pick_scene_point",
]


@dataclass(frozen=True)
class WorkflowPreset:
    preset_id: str
    label: str
    subtitle: str
    sfm_algo: str
    matcher: str
    compute_backend: str
    splat_algo: str
    readout_fraction: float
    fps_cap: float
    keyframe_window: int
    pc_formats: Tuple[str, ...]
    mesh_formats: Tuple[str, ...]
    turntable: bool = False
    mesher: str = "auto"


WORKFLOW_PRESETS: Dict[str, WorkflowPreset] = {
    "metrology_cad": WorkflowPreset("metrology_cad", "Metrological CAD",
                                    "GLOMAP + rolling-shutter BA + AP242 STEP & E57", "glomap", "rootsift", "auto",
                                    "none", 0.85, 6.0, 3, ("ply", "e57", "laz"), ("step", "stl", "ply", "glb")),
    "turntable_object": WorkflowPreset("turntable_object", "Turntable Object",
                                       "Masks + circular pairs + +Z platter frame + 3DGS", "glomap", "rootsift",
                                       "auto", "brush", 0.0, 8.0, 2, ("ply", "pcd"), ("step", "glb", "obj", "3mf"),
                                       turntable=True),
    "rapid_neural": WorkflowPreset("rapid_neural", "Rapid Neural",
                                   "Feed-forward VGGT (commercial weights) + 3DGS", "vggt-omega", "rootsift",
                                   "auto", "brush", 0.75, 4.0, 4, ("ply",), ("glb", "ply")),
    "specular_lowtex": WorkflowPreset("specular_lowtex", "Specular / Low-Tex",
                                      "MP-SfM priors (adapter) + Poisson surface", "mpsfm", "rootsift", "auto",
                                      "none", 0.85, 5.0, 3, ("ply", "e57"), ("step", "vtk", "stl", "glb"),
                                      mesher="poisson"),
    "dynamic_video": WorkflowPreset("dynamic_video", "Dynamic Video",
                                    "Sequential DPV-SLAM (adapter) for handheld walkarounds", "dpv-slam", "rootsift",
                                    "auto", "opensplat", 0.90, 10.0, 2, ("ply", "laz"), ("glb", "obj")),
}


@dataclass(frozen=True)
class SceneGeometryPayload:
    """Contiguous float32 VBOs.  mesh_vbo stride = 13 floats (52 bytes):
    [px py pz nx ny nz r g b bx by bz curvature]; point_vbo 6 floats; frustum_vbo 7 floats (xyz rgba)."""
    point_vbo: np.ndarray
    mesh_vbo: np.ndarray
    frustum_vbo: np.ndarray
    camera_centers: np.ndarray
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]
    bbox_center: Tuple[float, float, float]
    bbox_radius: float
    camera_count: int
    point_count: int
    triangle_count: int
    rms_reproj_px: float
    turntable_detected: bool
    is_metric_calibrated: bool
    unit_name: str
    up_axis: str = "-Y"
    platter_radius: float = 0.0


def probe_video_metadata(path: Path) -> VideoMetadata:
    return probe_video(Path(path))


def pack_store_to_gpu_payload(store: MutableSceneStore) -> SceneGeometryPayload:
    if len(store.dense_points):
        xyz = store.dense_points.astype(np.float32)
        rgb = (store.dense_colors.astype(np.float32) / 255.0 if len(store.dense_colors) == len(xyz)
               else np.full((len(xyz), 3), 0.75, np.float32))
    else:
        x64, c8 = store.sparse_arrays()
        xyz, rgb = x64.astype(np.float32), c8.astype(np.float32) / 255.0
    point_vbo = np.ascontiguousarray(np.hstack([xyz, rgb]) if len(xyz) else np.zeros((0, 6)), dtype=np.float32)

    ref = store.mesh_vertices.astype(np.float32) if len(store.mesh_vertices) else xyz
    if len(ref) >= 4:
        b_min, b_max = ref.min(axis=0), ref.max(axis=0)
        lo, hi = np.percentile(ref, 4, axis=0), np.percentile(ref, 96, axis=0)
        center = 0.5 * (lo + hi)
        radius = float(max(np.linalg.norm(hi - lo) * 0.62, 1e-6))
    else:
        b_min, b_max = np.full(3, -1.0, np.float32), np.full(3, 1.0, np.float32)
        center, radius = np.zeros(3, np.float32), 2.5

    segs: List[np.ndarray] = []
    centers: List[np.ndarray] = []
    ims = sorted(store.images.values(), key=lambda im: im.name)
    fs = radius * 0.11
    for idx, im in enumerate(ims):
        R = qvec_to_rotmat(im.qvec)
        C = (-R.T @ im.tvec).astype(np.float32)
        centers.append(C)
        cam = store.cameras.get(im.camera_id)
        if cam is not None and len(cam.params) >= 3:
            fx = float(cam.params[0])
            fy = float(cam.params[1]) if cam.model_id in (1, 4, 5, 6, 10, 11) else fx
            hx, hy = 0.5 * cam.width / max(fx, 1.0) * fs, 0.5 * cam.height / max(fy, 1.0) * fs
        else:
            hx, hy = 0.65 * fs, 0.42 * fs
        cc = np.array([[-hx, -hy, fs], [hx, -hy, fs], [hx, hy, fs], [-hx, hy, fs], [0, -1.35 * hy, fs]], np.float32)
        cw = cc @ R.astype(np.float32) + C  # R^T applied to row vectors
        t = idx / max(1, len(ims) - 1)
        col = np.array([0.22 * (1 - t) + 0.06 * t, 0.74 * (1 - t) + 0.73 * t, 0.97 * (1 - t) + 0.51 * t, 0.92], np.float32)
        for a, b in ((C, cw[0]), (C, cw[1]), (C, cw[2]), (C, cw[3]), (cw[0], cw[1]), (cw[1], cw[2]),
                     (cw[2], cw[3]), (cw[3], cw[0]), (cw[0], cw[4]), (cw[1], cw[4])):
            segs += [np.concatenate([a, col]), np.concatenate([b, col])]
    traj = np.array([0.96, 0.62, 0.04, 0.85], np.float32)
    for k in range(len(centers) - 1):
        segs += [np.concatenate([centers[k], traj]), np.concatenate([centers[k + 1], traj])]
    frustum_vbo = np.ascontiguousarray(np.vstack(segs) if segs else np.zeros((0, 7)), dtype=np.float32)

    n_tris = len(store.mesh_faces)
    if len(store.mesh_vertices) >= 3 and n_tris:
        v = store.mesh_vertices.astype(np.float32)
        F = store.mesh_faces
        fn = np.cross(v[F[:, 1]] - v[F[:, 0]], v[F[:, 2]] - v[F[:, 0]])
        vn = np.zeros_like(v)
        for k in range(3):
            np.add.at(vn, F[:, k], fn)
        vn /= np.where(np.linalg.norm(vn, axis=1, keepdims=True) < 1e-12, 1.0, np.linalg.norm(vn, axis=1, keepdims=True))
        flat = F.ravel()
        cols = (store.mesh_colors[flat] if len(store.mesh_colors) == len(v)
                else np.full((3 * n_tris, 3), [0.74, 0.80, 0.88], np.float32))
        curv = (store.vertex_curvature[flat, None] if len(store.vertex_curvature) == len(v)
                else np.zeros((3 * n_tris, 1), np.float32))
        bary = np.tile(np.eye(3, dtype=np.float32), (n_tris, 1))
        mesh_vbo = np.ascontiguousarray(np.hstack([v[flat], vn[flat], cols, bary, curv]), dtype=np.float32)
    else:
        mesh_vbo = np.zeros((0, 13), np.float32)

    return SceneGeometryPayload(
        point_vbo, mesh_vbo, frustum_vbo,
        np.ascontiguousarray(np.vstack(centers) if centers else np.zeros((0, 3)), dtype=np.float32),
        tuple(float(x) for x in b_min), tuple(float(x) for x in b_max), tuple(float(x) for x in center), radius,
        len(store.images), len(point_vbo), n_tris, store.rms_reproj_px, store.turntable_detected,
        store.is_metric_calibrated, store.unit_name, store.up_axis, float(store.platter_radius))


def generate_synthetic_metrology_demo() -> Tuple[MutableSceneStore, List[KeyframeDiagnostic]]:
    """Machined fluted torus (genus 1, central bore) with curvature field and 24 orbit poses."""
    nu, nv = 72, 36
    u = np.linspace(0.0, 2 * math.pi, nu, endpoint=False)
    w = np.linspace(0.0, 2 * math.pi, nv, endpoint=False)
    uu, vv = np.meshgrid(u, w, indexing="ij")
    R_major = 1.15
    r_minor = 0.42 + 0.058 * np.cos(12.0 * uu) * np.cos(3.0 * vv)
    x = (R_major + r_minor * np.cos(vv)) * np.cos(uu)
    y = 0.65 * r_minor * np.sin(vv)
    z = (R_major + r_minor * np.cos(vv)) * np.sin(uu)
    verts = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    shade = (0.5 + 0.5 * np.cos(12.0 * uu.ravel())).astype(np.float32)
    vcol = np.column_stack([0.62 + 0.16 * shade, 0.70 + 0.15 * shade, 0.80 + 0.14 * shade]).astype(np.float32)
    faces = []
    for i in range(nu):
        i2 = (i + 1) % nu
        for j in range(nv):
            j2 = (j + 1) % nv
            a, b, c, d = i * nv + j, i2 * nv + j, i2 * nv + j2, i * nv + j2
            faces += [(a, b, c), (a, c, d)]
    faces = np.array(faces, np.int64)
    _, curv = taubin_smooth_and_curvature(verts, faces, taubin_iters=0)

    rng = np.random.default_rng(2026)
    pts = {}
    for pid, k in enumerate(rng.choice(len(verts), size=1800, replace=False), start=1):
        pts[pid] = BinPoint3D(pid, verts[k] + rng.normal(0, 0.003, 3), np.clip(vcol[k] * 255, 0, 255).astype(np.uint8),
                              0.12, np.zeros(0, np.uint32), np.zeros(0, np.uint32))
    cams, ims, diags = {}, {}, []
    for i in range(24):
        az = 2 * math.pi * i / 24
        el = 0.38 + 0.16 * math.sin(2 * az)
        C = np.array([3.35 * math.cos(el) * math.cos(az), -3.35 * math.sin(el), 3.35 * math.cos(el) * math.sin(az)])
        fwd = -C / np.linalg.norm(C)
        right = np.cross(np.array([0.0, -1.0, 0.0]), fwd)
        right /= np.linalg.norm(right)
        Rw = np.vstack([right, np.cross(fwd, right), fwd])
        cams[i + 1] = BinCamera(i + 1, 4, 1920, 1080, np.array([1650.0, 1650.0, 960.0, 540.0, 0, 0, 0, 0]))
        ims[i + 1] = BinImage(i + 1, rotmat_to_qvec(Rw), -Rw @ C, i + 1, f"kf_{i:06d}.png", np.zeros((0, 2)),
                              np.zeros(0, np.int64))
        rejected = i in (7, 17)
        diags.append(KeyframeDiagnostic(i, f"kf_{i:06d}.png", "", round(0.042 + 0.014 * math.sin(i * 0.7) * math.cos(i * 0.3), 5),
                                        -48.0 if rejected else round(185.0 + 75.0 * math.cos(i * 0.5), 1),
                                        not rejected, True, reason="synthetic"))
    store = MutableSceneStore(cams, ims, pts, verts, faces, vcol, curv,
                              build_camera_inspection_records(cams, ims, None, diags), rms_reproj_px=0.134,
                              turntable_detected=True, diagnostics=diags)
    return store, diags


def export_calibrated_store_artifacts(store: MutableSceneStore, out_dir: Path, pc_formats: Sequence[str],
                                      mesh_formats: Sequence[str]) -> Tuple[List[str], List[str]]:
    pcs, meshes, _sk = export_store(store, Path(out_dir), pc_formats, mesh_formats)
    return pcs, meshes


def execute_pipeline_with_callbacks(cfg: PipelineConfig, on_stage: Callable[[StageProgressEvent], None],
                                    on_diagnostic: Callable[[KeyframeDiagnostic], None],
                                    on_store_ready: Callable[[MutableSceneStore], None],
                                    on_log: Callable[[str], None], cancel: CancelToken) -> str:
    import copy

    # The worker keeps mutating its store; hand the GUI thread an immutable snapshot.
    return str(run_pipeline(cfg, PipelineCallbacks(on_stage, on_diagnostic, lambda s: on_store_ready(copy.deepcopy(s)),
                                                   on_log), cancel))
