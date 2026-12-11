# SPDX-License-Identifier: Apache-2.0
"""
End-to-end DAG shared by the CLI and the Studio (one implementation, two front-ends).

  01 Keyframe Gate        lossless decode, OpenCL/NumPy Tenengrad, GRIC parallax gate (+ turntable masks / ArUco)
  02 GRIC Epipolar SfM    two-motion verified view graph -> selected SfM engine
  03 Rolling-Shutter BA   scanline RS + focus breathing BA, cull, L2 polish
  04 Dense & 3DGS         OpenMVS | Poisson | alpha-complex surface; Brush / OpenSplat; turntable frame
  05 Universal Export     point clouds, meshes, STEP, COLMAP model, manifest

Every expensive stage is content-addressed (SHA-256 of inputs + parameters) under _work/_dag so a
re-run with unchanged inputs resumes instead of recomputing.
"""

from __future__ import annotations

import json
import math
import platform
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import __version__
from .colmap_io import read_colmap_binary_model, write_colmap_binary_model
from .dense import openmvs_available, prepare_rgba_workspace, run_gaussian_splatting, run_openmvs, undistort_workspace
from .export import ALL_MESH_FORMATS, ALL_PC_FORMATS, export_mesh_suite, export_pointcloud_suite
from .features import HybridFeatureMatcher
from .keyframes import (KeyframeDiagnostic, diag_from_dict, diag_to_dict, extract_frames, probe_video,
                        select_keyframes)
from .mesh import poisson_mesh, reconstruct_nonconvex_alpha_mesh, taubin_smooth_and_curvature
from .rsba import bundle_adjust_rs
from .runtime import CancelToken, DAGCheckpoint, file_sha256
from .scene import MutableSceneStore, apply_metric_scale_to_store
from .sfm import (ALGO_CATALOG, build_verified_database, license_gate, run_sfm_solver, sequential_pairs,
                  split_shared_cameras)
from .compute import resolve_backend
from .sharpness import HeterogeneousSharpnessScorer

STAGE_TITLES = ("01 Keyframe Gate", "02 GRIC Epipolar SfM", "03 Rolling-Shutter BA", "04 Dense & 3DGS",
                "05 Universal Export")


@dataclass(frozen=True)
class PipelineConfig:
    video_paths: Tuple[str, ...] = ()
    output_dir: str = ""
    preset_id: str = "custom"
    sfm_algo: str = "glomap"
    matcher: str = "rootsift"
    onnx_matcher_path: str = ""
    compute_backend: str = "auto"
    opencl_device: str = ""
    splat_algo: str = "none"
    splat_iters: int = 12000
    readout_fraction: float = 0.85
    breathing: str = "auto"
    fps_cap: float = 6.0
    keyframe_window: int = 3
    gric_gate: bool = True
    min_flow_px: float = 2.0
    max_gap: int = 6
    max_features: int = 8192
    match_window: int = 12
    camera_model: str = "OPENCV"
    camera_mode: str = "single"
    max_reproj_error: float = 0.6
    min_tri_angle: float = 2.0
    ba_iterations: int = 40
    mesher: str = "auto"
    alpha_multiplier: float = 3.4
    poisson_depth: int = 9
    refine_scales: int = 2
    mvs_resolution_level: int = 1
    allow_noncommercial: bool = False
    force_rebuild: bool = False
    adapter_cmd: str = ""
    pc_formats: Tuple[str, ...] = ALL_PC_FORMATS
    mesh_formats: Tuple[str, ...] = ALL_MESH_FORMATS
    turntable: bool = False
    bg_mask: str = "auto-temporal"
    bg_plate: str = ""
    specular_filter: bool = True
    platter_cut_z: Optional[float] = None
    metric_scale: Optional[float] = None
    metric_unit: str = "mm"
    # Known intrinsics: focal in pixels at video resolution, or focal_mm with sensor_width_mm (resolved from the
    # probed frame width).  Fixes the focal through SfM and BA; breathing 'auto' is then off.
    focal_px: Optional[float] = None
    focal_mm: Optional[float] = None
    sensor_width_mm: Optional[float] = None
    principal_px: Optional[Tuple[float, float]] = None
    # Scan completion (vid2sfm.completion): write the conditioning package and optionally run a completion tool.
    completion_package: bool = False
    completion_cmd: str = ""
    completion_resolution: int = 128
    completion_frames: int = 32
    # Grog3D (vid2sfm.grog3d): choose views, run it, register its mesh to the SfM frame, label provenance.
    grog3d: bool = False
    grog3d_cmd: str = "grog3d {images} --out {output}"
    grog3d_views: int = 4
    grog3d_reference: str = ""
    # Pair retrieval (vid2sfm.retrieval): auto = RootSIFT signature for turntable cross-ring pairs, none for hand-held.
    retrieval: str = "auto"
    retrieval_topk: int = 5
    avit_checkpoint: str = ""
    avit_glimpses: int = 4

    @property
    def video_path(self) -> str:  # single-ring convenience (Studio v2 naming)
        return self.video_paths[0] if self.video_paths else ""


@dataclass(frozen=True)
class StageProgressEvent:
    stage_index: int
    stage_name: str
    status: str  # running | cached | done | error | skipped
    overall_pct: int
    message: str


@dataclass
class PipelineCallbacks:
    on_stage: Callable[[StageProgressEvent], None] = lambda e: None
    on_diagnostic: Callable[[KeyframeDiagnostic], None] = lambda d: None
    on_store_ready: Callable[[MutableSceneStore], None] = lambda s: None
    on_log: Callable[[str], None] = lambda m: None


def default_output_dir(video: Path) -> Path:
    return video.parent / f"{video.stem}_3d"


def run_pipeline(cfg: PipelineConfig, cb: Optional[PipelineCallbacks] = None,
                 cancel: Optional[CancelToken] = None) -> Path:
    cb = cb or PipelineCallbacks()
    cancel = cancel or CancelToken()
    if not cfg.video_paths:
        raise ValueError("At least one input video is required.")
    if cfg.sfm_algo not in ALGO_CATALOG:
        raise ValueError(f"Unknown SfM algorithm '{cfg.sfm_algo}'")
    blocked = license_gate(cfg.sfm_algo, cfg.allow_noncommercial)
    if blocked:
        raise PermissionError(f"[LICENSE GATE] {blocked}")
    if cfg.grog3d:
        from .grog3d import licence_check

        blocked = licence_check(cfg.allow_noncommercial)
        if blocked:
            raise PermissionError(f"[LICENSE GATE] {blocked}")
    videos =[Path(v).expanduser().resolve(strict=True) for v in cfg.video_paths]
    out_dir = Path(cfg.output_dir).expanduser().resolve() if cfg.output_dir else default_output_dir(videos[0])
    work = out_dir / "_work"
    dag_dir = work / "_dag"
    if cfg.force_rebuild and dag_dir.exists():
        shutil.rmtree(dag_dir)
    dag = DAGCheckpoint(dag_dir)
    t_start = time.time()
    log = cb.on_log
    stage = cb.on_stage

    # ------------------------------------------------------------------ 01
    stage(StageProgressEvent(0, STAGE_TITLES[0], "running", 4, "Hashing inputs, decoding lossless frames..."))
    shas = [file_sha256(v) for v in videos]
    kf_dir = work / "keyframes"
    compute_plan = resolve_backend(cfg.compute_backend, cfg.opencl_device)
    log(f"[COMPUTE] requested {cfg.compute_backend}: {compute_plan.summary()}")
    for note in compute_plan.notes:
        log(f"[COMPUTE] {note}")
    s1_key = {"v": __version__, "sha": shas, "fps": cfg.fps_cap, "win": cfg.keyframe_window, "gate": cfg.gric_gate,
              "flow": cfg.min_flow_px, "gap": cfg.max_gap}
    s1_cached = dag.is_cached("01_keyframes", s1_key) and kf_dir.is_dir()
    s1_recomputed = False
    if not kf_dir.is_dir():
        for stale in dag_dir.glob("01_keyframes_*.done.json"):
            stale.unlink()

    def _stage1() -> Dict[str, object]:
        nonlocal s1_recomputed
        s1_recomputed = True
        scorer = HeterogeneousSharpnessScorer(plan=compute_plan)
        log(f"[ACCEL] Keyframe sharpness backend: {scorer.device_name}")
        rings, metas = [], []
        for r, v in enumerate(videos):
            cancel.check("decode")
            meta = probe_video(v)
            metas.append(asdict(meta))
            log(f"[MEDIA] {meta.filename}: {meta.width}x{meta.height} @ {meta.fps} Hz, {meta.codec} ({meta.pix_fmt}), "
                f"{'16-bit' if meta.is_high_bitdepth else '8-bit'} lossless PNG")
            rings.append(extract_frames(v, work / "raw" / f"ring{r + 1}", cfg.fps_cap, meta, cancel, log))
        diags = select_keyframes(rings, kf_dir, cfg.fps_cap, cfg.keyframe_window, scorer, cfg.gric_gate,
                                 cfg.min_flow_px, cfg.max_gap, cancel=cancel, on_diag=cb.on_diagnostic)
        per_ring = [sum(1 for d in diags if d.ring == r and d.accepted_3d) for r in range(len(rings))]
        return {"keyframes": [d.filename for d in diags if d.accepted_3d], "ring_counts": per_ring,
                "diagnostics": [diag_to_dict(d) for d in diags], "device": scorer.device_name, "videos": metas,
                "decoded_frames": [len(r) for r in rings], "sharpness_dispatch": scorer.report()}

    kf = dag.run_stage("01_keyframes", s1_key, _stage1)
    if s1_cached and not all((kf_dir / n).is_file() for n in kf["keyframes"]):  # type: ignore[arg-type]
        # The marker says the stage is cached, but a keyframe file was deleted since; later stages
        # would fail on the missing file, so drop the marker and recompute the stage once.
        dag.marker("01_keyframes", s1_key).unlink(missing_ok=True)
        kf = dag.run_stage("01_keyframes", s1_key, _stage1)
    diags = [diag_from_dict(d) for d in kf["diagnostics"]]  # type: ignore[union-attr]
    if s1_cached and not s1_recomputed:
        # select_keyframes already emitted these live if the stage recomputed (including after a
        # corrupt marker or a missing cached keyframe); replay only for a genuine cache hit.
        for d in diags:
            cb.on_diagnostic(d)
    names: List[str] = list(kf["keyframes"])  # type: ignore[arg-type]
    ring_counts: List[int] = list(kf["ring_counts"])  # type: ignore[arg-type]
    frames = [kf_dir / n for n in names]
    if len(frames) < 3:
        raise RuntimeError(f"Only {len(frames)} keyframes survived the gate; raise --fps-cap or lower --min-flow-px.")
    tt_votes = sum(1 for d in diags if d.turntable_fg)
    turntable_detected = cfg.turntable or tt_votes > 2

    mask_dir: Optional[Path] = None
    aruco: Dict[str, object] = {}
    if cfg.turntable and cfg.bg_mask != "none":
        from .turntable import calibrate_and_track_aruco_turntable, generate_turntable_masks

        m_key = {"kf": s1_key, "mode": cfg.bg_mask, "plate": cfg.bg_plate, "spec": cfg.specular_filter}

        def _masks() -> Dict[str, object]:
            plate = Path(cfg.bg_plate) if (cfg.bg_mask == "bg-plate" and cfg.bg_plate) else None
            rep = generate_turntable_masks(frames, work / "masks", plate, cfg.specular_filter)
            res: Dict[str, object] = {"mask_dir": str(rep.colmap_mask_dir), "rgba_dir": str(rep.rgba_cutout_dir),
                                      "fg_ratio": rep.mean_foreground_ratio, "specular_ratio": rep.mean_specular_ratio}
            if cfg.bg_mask == "aruco-mat":
                tr = calibrate_and_track_aruco_turntable(frames, multi_elevation=len(videos) > 1)
                if tr is not None:
                    cams_a, ims_a = tr
                    res["aruco"] = {"camera": cams_a[1].params.tolist(),
                                    "images": {im.name: {"q": im.qvec.tolist(), "t": im.tvec.tolist()}
                                               for im in ims_a.values()}}
            return res

        mres = dag.run_stage("01b_turntable_masks", m_key, _masks)
        mask_dir = Path(str(mres["mask_dir"]))
        aruco = dict(mres.get("aruco") or {})  # type: ignore[arg-type]
        log(f"[TURNTABLE] masks: foreground {100 * float(mres['fg_ratio']):.1f}% of frame, glare "
            f"{100 * float(mres['specular_ratio']):.2f}% of silhouette; ArUco frames tracked: "
            f"{len(aruco.get('images', {})) if aruco else 0}")
    stage(StageProgressEvent(0, STAGE_TITLES[0], "cached" if s1_cached and not s1_recomputed else "done", 22,
                             f"{len(frames)} keyframes from {sum(kf['decoded_frames'])} decoded frames "  # type: ignore
                             f"({kf['device']})."))

    # ------------------------------------------------------------------ 02
    cancel.check()
    sfm_dir = work / "sfm"
    camera_mode = "single" if cfg.turntable else cfg.camera_mode
    h0, w0 = cv2.imread(str(frames[0]), cv2.IMREAD_UNCHANGED).shape[:2]
    focal_px = resolve_focal_px(cfg, max(w0, h0))
    if focal_px:
        log(f"[INTRINSICS] known focal {focal_px:.2f} px at {w0}x{h0} "
            f"({focal_px / max(w0, h0) * 36.0:.1f} mm full-frame-width equivalent); held fixed in SfM and BA.")
    s2_key = {"kf": s1_key, "algo": cfg.sfm_algo, "matcher": cfg.matcher, "onnx": cfg.onnx_matcher_path,
              "feat": cfg.max_features, "win": cfg.match_window, "cam": [cfg.camera_model, camera_mode],
              "tt": cfg.turntable, "mask": str(mask_dir), "adapter": cfg.adapter_cmd,
              "f": focal_px, "pp": list(cfg.principal_px) if cfg.principal_px else None}
    if cfg.retrieval != "auto" or cfg.retrieval_topk != 5:  # keeps earlier caches valid for the default
        s2_key["ret"] = [cfg.retrieval, cfg.retrieval_topk, cfg.avit_checkpoint, cfg.avit_glimpses]
    s2_cached = dag.is_cached("02_sfm", s2_key)
    stage(StageProgressEvent(1, STAGE_TITLES[1], "running", 30,
                             f"Verifying view graph & solving {cfg.sfm_algo.upper()}..."))

    def _stage2() -> Dict[str, object]:
        graph: Dict[str, object] = {}
        if cfg.sfm_algo in ("glomap", "colmap"):
            matcher = HybridFeatureMatcher(cfg.matcher, Path(cfg.onnx_matcher_path) if cfg.onnx_matcher_path else None,
                                           cfg.compute_backend, max_features=cfg.max_features)
            method = cfg.retrieval if cfg.retrieval != "auto" else ("rootsift" if cfg.turntable else "none")

            def _globals(descs):
                from .retrieval import global_descriptors

                g, info = global_descriptors(method, frames, descs, cfg.avit_checkpoint, cfg.allow_noncommercial,
                                             cfg.avit_glimpses, log, device=compute_plan.torch_device or "cpu")
                graph_extra["retrieval"] = info
                return g

            graph_extra: Dict[str, object] = {"retrieval": {"method": method}}
            if cfg.turntable:
                from .turntable import build_turntable_circular_and_crossring_pairs

                def pairs(descs):
                    return build_turntable_circular_and_crossring_pairs(ring_counts, _globals(descs),
                                                                        cfg.match_window, cfg.retrieval_topk)
            elif method != "none":
                from .retrieval import retrieval_pairs

                def pairs(descs):
                    seq = set(sequential_pairs(len(frames), cfg.match_window))
                    extra = set(retrieval_pairs(_globals(descs), cfg.retrieval_topk, cfg.match_window)) - seq
                    graph_extra["retrieval"]["added_pairs"] = len(extra)  # type: ignore[index]
                    log(f"[RETRIEVAL] {method}: +{len(extra)} loop-closure candidate pairs beyond the sequential window")
                    return sorted(seq | extra)
            else:
                pairs = sequential_pairs(len(frames), cfg.match_window)
            graph = build_verified_database(frames, sfm_dir / "database.db", matcher, pairs, camera_mode,
                                            cfg.camera_model, mask_dir, cfg.turntable, cancel=cancel,
                                            on_log=log, focal_px=focal_px, principal_px=cfg.principal_px).to_dict()
            graph.update(graph_extra)
        model = run_sfm_solver(cfg.sfm_algo, kf_dir, sfm_dir / "database.db", sfm_dir, names, cancel, log,
                               cfg.adapter_cmd or None, refine_focal=focal_px is None)
        c, i, p = read_colmap_binary_model(model)
        return {"model_dir": str(model), "graph": graph, "registered_images": len(i), "points": len(p)}

    sfm_res = dag.run_stage("02_sfm", s2_key, _stage2)
    cams, ims, pts = read_colmap_binary_model(Path(str(sfm_res["model_dir"])))
    store = MutableSceneStore.from_model(cams, ims, pts, kf_dir, diags)
    store.turntable_detected = turntable_detected
    cb.on_store_ready(store)
    stage(StageProgressEvent(1, STAGE_TITLES[1], "cached" if s2_cached else "done", 50,
                             f"Registered {len(ims)}/{len(frames)} cameras, {len(pts)} sparse points."))

    # ------------------------------------------------------------------ 03
    cancel.check()
    rs_dir = sfm_dir / "sparse_rs_refined"
    s3_key = {"sfm": s2_key, "rs": cfg.readout_fraction, "breath": cfg.breathing, "err": cfg.max_reproj_error,
              "ang": cfg.min_tri_angle, "it": cfg.ba_iterations, "tt": cfg.turntable}
    s3_cached = dag.is_cached("03_rs_ba", s3_key) and (rs_dir / "images.bin").is_file()
    stage(StageProgressEvent(2, STAGE_TITLES[2], "running", 58,
                             f"Rolling-shutter BA (gamma={cfg.readout_fraction:.2f}, breathing={cfg.breathing})..."))

    def _stage3() -> Dict[str, object]:
        c, i, p = read_colmap_binary_model(Path(str(sfm_res["model_dir"])))
        breathing = "off" if cfg.turntable else cfg.breathing  # critical-motion guard: lock alpha on turntables
        if focal_px and breathing == "auto":
            breathing = "off"  # a known focal is a fixed-focus claim; only an explicit --breathing on overrides it
        split = 0
        if breathing in ("auto", "on"):
            split = split_shared_cameras(c, i)
        rep = bundle_adjust_rs(c, i, p, readout_fraction=cfg.readout_fraction, breathing=breathing,
                               max_nfev=cfg.ba_iterations, max_reproj_error=cfg.max_reproj_error,
                               min_tri_angle_deg=cfg.min_tri_angle)
        write_colmap_binary_model(rs_dir, c, i, p)
        d = rep.to_dict()
        d["cameras_split_for_breathing"] = split
        return d

    if cfg.sfm_algo == "vggt-omega" and all(len(im.xys) == 0 for im in ims.values()):
        ba = {"message": "skipped: feed-forward model without 2-D tracks", "rms_final_px": 0.0}
        write_colmap_binary_model(rs_dir, cams, ims, pts)
    else:
        ba = dag.run_stage("03_rs_ba", s3_key, _stage3)
    cams, ims, pts = read_colmap_binary_model(rs_dir)
    store = MutableSceneStore.from_model(cams, ims, pts, kf_dir, diags)
    store.turntable_detected = turntable_detected
    store.rms_reproj_px = float(ba.get("rms_final_px", 0.0))  # type: ignore[arg-type]
    cb.on_store_ready(store)
    log(f"[BA] RMS {float(ba.get('rms_initial_px', 0)):.3f} -> {store.rms_reproj_px:.3f} px; "  # type: ignore[arg-type]
        f"culled {ba.get('culled_observations', 0)} obs / {ba.get('culled_points', 0)} points; {ba.get('message')}")
    stage(StageProgressEvent(2, STAGE_TITLES[2], "cached" if s3_cached else "done", 70,
                             f"BA converged to RMS = {store.rms_reproj_px:.3f} px."))

    # ------------------------------------------------------------------ 04
    cancel.check()
    stage(StageProgressEvent(3, STAGE_TITLES[3], "running", 76, "Dense surface reconstruction..."))
    mvs_dir = work / "mvs"
    mesher = cfg.mesher
    if mesher == "auto":
        mesher = "openmvs" if openmvs_available() else "alpha"
    undist: Optional[Path] = None
    xyz, rgb = store.sparse_arrays()
    surface_note = ""
    if mesher == "openmvs" or cfg.splat_algo != "none":
        undist = undistort_workspace(rs_dir, kf_dir, mvs_dir / "undistorted", cancel, log)
    if mesher == "openmvs":
        if not openmvs_available() or undist is None:
            raise FileNotFoundError("--mesher openmvs needs OpenMVS binaries (InterfaceCOLMAP, DensifyPointCloud, ...) "
                                    "and pycolmap or colmap for undistortion")
        s4_key = {"ba": s3_key, "rl": cfg.mvs_resolution_level, "rs": cfg.refine_scales}
        mv = dag.run_stage("04_openmvs", s4_key, lambda: run_openmvs(undist, mvs_dir, cfg.refine_scales,
                                                                       cfg.mvs_resolution_level, cancel, log))
        from .export import read_ply_mesh

        mv_v, mv_f, mv_c = read_ply_mesh(Path(str(mv["mesh_ply"])))
        dv, _df, dc = read_ply_mesh(Path(str(mv["dense_ply"])))
        store.dense_points, store.dense_colors = dv, (dc * 255).astype(np.uint8)
        store.mesh_vertices, store.mesh_faces, store.mesh_colors = mv_v, mv_f, mv_c
        _, store.vertex_curvature = taubin_smooth_and_curvature(mv_v, mv_f, 0)
        surface_note = "OpenMVS DensifyPointCloud + ReconstructMesh + RefineMesh + TextureMesh"
    elif mesher == "poisson":
        centers = store.camera_centers()
        v, f, c = poisson_mesh(xyz, rgb, centers, mvs_dir / "poisson", depth=cfg.poisson_depth)
        store.mesh_vertices, store.mesh_faces, store.mesh_colors = v, f, c
        _, store.vertex_curvature = taubin_smooth_and_curvature(v, f, 0)
        surface_note = f"screened Poisson (pycolmap, depth {cfg.poisson_depth}) on sparse points"
    elif mesher == "alpha":
        v, f, c, k = reconstruct_nonconvex_alpha_mesh(xyz, rgb, cfg.alpha_multiplier)
        store.mesh_vertices, store.mesh_faces, store.mesh_colors, store.vertex_curvature = v, f, c, k
        surface_note = f"3-D Delaunay alpha complex (x{cfg.alpha_multiplier} spacing) + Taubin on sparse points"
    log(f"[SURFACE] {surface_note or 'disabled'}: {len(store.mesh_faces):,} triangles")

    splat_info: Dict[str, object] = {"status": "skipped", "reason": "splat_algo=none"}
    if cfg.splat_algo != "none" and undist is not None:
        ws = undist
        if cfg.turntable and mask_dir is not None:
            ws = prepare_rgba_workspace(undist, mask_dir.parent / "rgba_cutouts", mvs_dir / "undistorted_rgba")
        splat_info = run_gaussian_splatting(cfg.splat_algo, ws, out_dir / "splats", cfg.splat_iters, cancel, log)
        log(f"[3DGS] {cfg.splat_algo}: {splat_info}")

    frame_info: Dict[str, object] = {"up_axis": store.up_axis}
    if cfg.turntable:
        from .colmap_io import BinImage
        from .turntable import canonicalize_turntable_frame_and_crop_platter, crop_platter, fuse_aruco_metric_frame

        if aruco.get("images"):
            a_ims = {k: BinImage(k, np.array(v["q"]), np.array(v["t"]), 1, n, np.zeros((0, 2)), np.zeros(0, np.int64))
                     for k, (n, v) in enumerate(dict(aruco["images"]).items(), start=1)}  # type: ignore[arg-type]
            try:
                frame_info["aruco_fusion"] = fuse_aruco_metric_frame(store, a_ims)
                if cfg.platter_cut_z is not None:
                    crop_platter(store, float(cfg.platter_cut_z))
            except ValueError as exc:
                log(f"[TURNTABLE] ArUco fusion skipped: {exc}")
        if not store.is_metric_calibrated:
            cal = canonicalize_turntable_frame_and_crop_platter(store, ring_counts if len(ring_counts) > 1 else None,
                                                                platter_cut_z=cfg.platter_cut_z)
            frame_info["axis_calibration"] = asdict(cal)
        frame_info["up_axis"] = store.up_axis
        frame_info["platter_radius"] = float(store.platter_radius)
        if focal_px:
            frame_info["focal_observability"] = f"fixed: known focal {focal_px:.2f} px"
        elif not aruco.get("images") and len(ring_counts) < 2:
            # Rotation about one axis is a critical motion for self-calibration: focal length and camera
            # elevation trade off at equal reprojection cost (measured: 5 % focal / 8 deg tilt on a synthetic
            # turntable; the true focal removes it).  Say so instead of exporting a silently distorted model.
            frame_info["focal_observability"] = (
                "ambiguous: single-ring turntable without the ArUco mat; focal length and elevation are not "
                "separable. Use the printed mat (--generate-turntable-mat), a second elevation ring, or known "
                "intrinsics for metrology.")
            log("[WARN] Turntable focal length is unobservable (single ring, no ArUco mat): shape may be "
                "affinely distorted. Add the printed mat or a second elevation ring for metrology.")
        log(f"[TURNTABLE] canonical frame: {frame_info}")
    if cfg.metric_scale is not None:
        apply_metric_scale_to_store(store, float(cfg.metric_scale), cfg.metric_unit)
        frame_info["manual_scale"] = float(cfg.metric_scale)
    cb.on_store_ready(store)
    stage(StageProgressEvent(3, STAGE_TITLES[3], "done", 88,
                             f"{len(store.mesh_faces):,} triangles ({mesher}); 3DGS: {splat_info.get('status')}."))

    # ------------------------------------------------------------------ 05
    cancel.check()
    stage(StageProgressEvent(4, STAGE_TITLES[4], "running", 94, "Exporting point clouds, meshes, STEP..."))
    final_sparse = out_dir / "sparse"
    write_colmap_binary_model(final_sparse, store.cameras, store.images, store.points3D)
    pcs, meshes, skipped = export_store(store, out_dir, cfg.pc_formats, cfg.mesh_formats)
    for k, why in skipped.items():
        log(f"[EXPORT] {k}: {why}")

    completion_info: Dict[str, object] = {"status": "skipped", "reason": "not requested"}
    if cfg.completion_package or cfg.completion_cmd:
        from .completion import complete_scene

        cancel.check()
        completion_info = {"status": "done", **complete_scene(
            store, out_dir, cfg.completion_cmd, cfg.completion_resolution, cfg.completion_frames, cancel, log)}
    if cfg.grog3d:
        from .grog3d import run_grog3d

        cancel.check()
        res = run_grog3d(store, out_dir, cfg.grog3d_cmd, cfg.grog3d_views, cfg.grog3d_reference,
                         cfg.allow_noncommercial, cfg.completion_resolution, cfg.completion_frames, cancel=cancel,
                         log=log)
        completion_info = {**completion_info, "status": "done", "grog3d": res}
        completion_info.pop("reason", None)

    manifest = {
        "tool": f"vid2sfm {__version__}",
        "license": "Apache-2.0",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t_start, 2),
        "platform": f"{platform.system()}-{platform.machine()} Python {sys.version.split()[0]}",
        "inputs": [{"path": str(v), "sha256": s} for v, s in zip(videos, shas)],
        "config": _jsonable(asdict(cfg)),
        "keyframes": {"count": len(frames), "decoded": kf["decoded_frames"], "ring_counts": ring_counts,
                      "accel": kf["device"], "sharpness_dispatch": kf.get("sharpness_dispatch"),
                      "turntable_votes": tt_votes},
        "compute": compute_plan.to_dict(),
        "sfm": {"algo": cfg.sfm_algo, "spdx": ALGO_CATALOG[cfg.sfm_algo].spdx, **sfm_res},
        "bundle_adjustment": ba,
        "surface": {"mesher": mesher, "note": surface_note, "triangles": int(len(store.mesh_faces)),
                    "dense_points": int(len(store.dense_points))},
        "splats": splat_info,
        "frame": frame_info,
        "unit": store.unit_name,
        "intrinsics": {"known_focal_px": focal_px, "principal_px": list(cfg.principal_px) if cfg.principal_px else None,
                       "estimated": [{"camera_id": c.camera_id, "model_id": c.model_id, "params": c.params.tolist()}
                                     for c in store.cameras.values()][:8]},
        "sparse_model": str(final_sparse),
        "pointclouds": pcs,
        "meshes_and_cad": meshes,
        "skipped": skipped,
        "completion": completion_info,
    }
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    stage(StageProgressEvent(4, STAGE_TITLES[4], "done", 100,
                             f"Exported {len(pcs) + len(meshes)} files ({store.unit_name}) -> {out_dir}"))
    return mpath


def export_store(store: MutableSceneStore, out_dir: Path, pc_formats: Sequence[str], mesh_formats: Sequence[str]
                 ) -> Tuple[List[str], List[str], Dict[str, str]]:
    if len(store.dense_points):
        xyz, rgb = store.dense_points, store.dense_colors
        if len(rgb) != len(xyz):
            rgb = np.full((len(xyz), 3), 180, np.uint8)
    else:
        xyz, rgb = store.sparse_arrays()
    pcs, sk1 = export_pointcloud_suite(xyz, rgb, Path(out_dir) / "pointclouds", pc_formats)
    meshes, sk2 = export_mesh_suite(store.mesh_vertices, store.mesh_faces, store.mesh_colors,
                                    Path(out_dir) / "meshes", mesh_formats, unit=store.unit_name)
    return pcs, meshes, {**{f"pointcloud.{k}": v for k, v in sk1.items()}, **{f"mesh.{k}": v for k, v in sk2.items()}}


def resolve_focal_px(cfg: PipelineConfig, frame_long_side_px: int) -> Optional[float]:
    """Known focal in pixels: --focal-px directly, or --focal-mm / --sensor-width-mm x the frame's long side
    (sensor width = the sensor's long side, matching landscape or auto-rotated portrait frames)."""
    if cfg.focal_px is not None:
        if cfg.focal_px <= 0:
            raise ValueError(f"focal_px must be positive (got {cfg.focal_px})")
        return float(cfg.focal_px)
    if cfg.focal_mm is not None:
        if not cfg.sensor_width_mm or cfg.sensor_width_mm <= 0 or cfg.focal_mm <= 0:
            raise ValueError("focal_mm needs a positive sensor_width_mm (the sensor's long side in mm)")
        return float(cfg.focal_mm) / float(cfg.sensor_width_mm) * float(frame_long_side_px)
    return None


def _jsonable(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, float) and not math.isfinite(v):
            out[k] = str(v)
        elif isinstance(v, tuple):
            out[k] = list(v)
        else:
            out[k] = v
    return out


__all__ = ["PipelineCallbacks", "PipelineConfig", "STAGE_TITLES", "StageProgressEvent", "default_output_dir",
           "export_store", "run_pipeline", "replace", "field"]
