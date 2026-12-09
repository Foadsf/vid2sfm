# SPDX-License-Identifier: Apache-2.0
"""
Studio ViewModel: presentation state and commands.  Imports PySide6.QtCore only (no QtWidgets /
QtGui / QtOpenGL), so every preset, licence-gate rule, picking and calibration path is testable
headless.
"""

from __future__ import annotations

import copy
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import Property, QObject, QSettings, QThread, Signal, Slot

from .model import (ALL_MESH_FORMATS, ALL_PC_FORMATS, WORKFLOW_PRESETS, CameraInspectionRecord, KeyframeDiagnostic,
                    MutableSceneStore, PipelineConfig, SceneGeometryPayload, StageProgressEvent, VideoMetadata,
                    apply_metric_scale_to_store, execute_pipeline_with_callbacks, export_calibrated_store_artifacts,
                    generate_synthetic_metrology_demo, pack_store_to_gpu_payload, probe_video_metadata,
                    ray_pick_camera_frustum, ray_pick_scene_point)
from .pipeline import STAGE_TITLES
from .runtime import CancelToken
from .sfm import ALGO_CATALOG


class _FnWorker(QObject):
    """Runs one callable on a QThread; results come back through queued signals."""
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[[], object]) -> None:
        super().__init__()
        self._fn = fn

    @Slot()
    def run(self) -> None:
        try:
            self.done.emit(self._fn())
        except Exception as exc:  # surfaced to the user through the status banner / log
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class _PipelineWorker(QObject):
    stageEvent = Signal(object)
    diagnosticEvent = Signal(object)
    storeEvent = Signal(object)
    logEvent = Signal(str)
    finishedOk = Signal(str)
    failedError = Signal(str)
    doneSignal = Signal()

    def __init__(self, cfg: PipelineConfig) -> None:
        super().__init__()
        self._cfg = cfg
        self.cancel = CancelToken()

    @Slot()
    def run(self) -> None:
        try:
            self.finishedOk.emit(execute_pipeline_with_callbacks(
                self._cfg, self.stageEvent.emit, self.diagnosticEvent.emit, self.storeEvent.emit,
                self.logEvent.emit, self.cancel))
        except Exception as exc:
            self.failedError.emit(f"{type(exc).__name__}: {exc}" if not str(exc).startswith("[") else str(exc))
        finally:
            self.doneSignal.emit()


class MainViewModel(QObject):
    configChanged = Signal()
    mediaProbed = Signal()
    licenseStateChanged = Signal()
    executionStateChanged = Signal()
    stagesUpdated = Signal()
    diagnosticsUpdated = Signal()
    geometryUpdated = Signal(object)
    viewportModeChanged = Signal()
    measurementChanged = Signal()
    cameraSelectionChanged = Signal()
    logAppended = Signal(str)
    maskPreviewReady = Signal(list)

    STAGE_TITLES = STAGE_TITLES
    SHADER_MODES = ("cad_lit_wire", "pbr_metallic", "normals", "heatmap", "xray_hologram", "points")
    COMPUTE_BACKENDS = ("auto", "opencl", "vulkan-spirv", "webgpu", "rocm", "openvino", "directml", "cuda", "cpu")
    MESHERS = ("auto", "openmvs", "poisson", "alpha", "none")
    BG_MASKS = ("auto-temporal", "aruco-mat", "bg-plate", "none")

    def __init__(self, parent: Optional[QObject] = None, persist_settings: bool = False) -> None:
        super().__init__(parent)
        self._settings = QSettings("vid2sfm", "Vid2SfMStudio") if persist_settings else None
        self._cfg = PipelineConfig(preset_id="metrology_cad")
        self._video_meta: Optional[VideoMetadata] = None
        self._store: Optional[MutableSceneStore] = None
        self._latest_payload: Optional[SceneGeometryPayload] = None
        self._is_running = False
        self._overall_pct = 0
        self._status_banner = "Drop a video capture, or load the synthetic genus-1 metrology specimen."
        self._stage_states: List[str] = ["idle"] * len(STAGE_TITLES)
        self._diagnostics: List[KeyframeDiagnostic] = []
        self._render_style = "cad_lit_wire"
        self._show_frustums = True
        self._show_grid = True
        self._ortho = False
        self._point_size = 4.5
        self._clip_enabled = False
        self._clip_axis = "Y"
        self._clip_offset = 0.0
        self._clip_invert = False
        self._active_tool = "orbit"
        self._ruler_a: Optional[Tuple[float, float, float]] = None
        self._ruler_b: Optional[Tuple[float, float, float]] = None
        self._selected_camera: Optional[CameraInspectionRecord] = None
        self._platter_cut_enabled = False
        self._platter_cut_z = 0.0
        self._threads: List[Tuple[QThread, QObject]] = []
        self._worker: Optional[_PipelineWorker] = None
        self.applyPresetCommand("metrology_cad")
        if self._settings is not None:
            saved = str(self._settings.value("preset_id", "metrology_cad"))
            if saved in WORKFLOW_PRESETS:
                self.applyPresetCommand(saved)

    # ------------------------------------------------------------------ helpers
    def _update(self, notify: Signal, **changes) -> None:
        new = replace(self._cfg, **changes)
        if new != self._cfg:
            self._cfg = new
            notify.emit()

    def _custom(self, **changes) -> None:
        self._update(self.configChanged, preset_id="custom", **changes)

    def _spawn(self, fn: Callable[[], object], on_done: Callable[[object], None],
               on_fail: Callable[[str], None]) -> None:
        thread = QThread(self)
        worker = _FnWorker(fn)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.done.connect(on_done)
        worker.failed.connect(on_fail)
        worker.done.connect(thread.quit)
        worker.failed.connect(thread.quit)
        pair = (thread, worker)
        self._threads.append(pair)
        thread.finished.connect(lambda: self._threads.remove(pair) if pair in self._threads else None)
        thread.start()

    def wait_for_background(self, ms: int = 30000) -> None:
        """Block until helper threads finish (used by headless tests and on shutdown)."""
        for thread, _w in list(self._threads):
            thread.wait(ms)

    # ------------------------------------------------------------------ config properties
    @Property(str, notify=configChanged)
    def videoPath(self) -> str:
        return self._cfg.video_path

    @Property(list, notify=configChanged)
    def ringPaths(self) -> list:
        return list(self._cfg.video_paths)

    def _get_out(self) -> str:
        return self._cfg.output_dir

    def _set_out(self, v: str) -> None:
        self._update(self.configChanged, output_dir=v.strip())

    outputDir = Property(str, _get_out, _set_out, notify=configChanged)

    @Property(str, notify=configChanged)
    def presetId(self) -> str:
        return self._cfg.preset_id

    def _get_algo(self) -> str:
        return self._cfg.sfm_algo

    def _set_algo(self, a: str) -> None:
        if a in ALGO_CATALOG and a != self._cfg.sfm_algo:
            self._custom(sfm_algo=a)
            self.licenseStateChanged.emit()
            self.executionStateChanged.emit()

    sfmAlgo = Property(str, _get_algo, _set_algo, notify=configChanged)

    def _prop(name: str, field_name: str, typ: type, clamp: Optional[Callable] = None,  # noqa: N805
              allowed: Optional[tuple] = None, notify=None):
        def getter(self):
            return getattr(self._cfg, field_name)

        def setter(self, v):
            v = typ(v)
            if clamp is not None:
                v = clamp(v)
            if allowed is not None and v not in allowed:
                return
            if v != getattr(self._cfg, field_name):
                self._custom(**{field_name: v})
        return Property(typ, getter, setter, notify=notify)

    matcher = _prop("matcher", "matcher", str, allowed=("rootsift", "onnx-lightglue"), notify=configChanged)
    computeBackend = _prop("computeBackend", "compute_backend", str, allowed=COMPUTE_BACKENDS, notify=configChanged)
    splatAlgo = _prop("splatAlgo", "splat_algo", str, allowed=("none", "brush", "opensplat"), notify=configChanged)
    mesher = _prop("mesher", "mesher", str, allowed=MESHERS, notify=configChanged)
    readoutFraction = _prop("readoutFraction", "readout_fraction", float, lambda v: round(max(0.0, min(1.0, v)), 2), notify=configChanged)
    fpsCap = _prop("fpsCap", "fps_cap", float, lambda v: round(max(0.5, min(60.0, v)), 1), notify=configChanged)
    keyframeWindow = _prop("keyframeWindow", "keyframe_window", int, lambda v: max(1, min(30, v)), notify=configChanged)
    turntableMode = _prop("turntableMode", "turntable", bool, notify=configChanged)
    bgMask = _prop("bgMask", "bg_mask", str, allowed=BG_MASKS, notify=configChanged)
    onnxMatcherPath = _prop("onnxMatcherPath", "onnx_matcher_path", str, notify=configChanged)
    del _prop

    def _get_focal(self) -> float:
        return float(self._cfg.focal_px or 0.0)

    def _set_focal(self, v: float) -> None:
        """Known focal in pixels at video resolution; 0 = estimate it (self-calibration)."""
        f = float(v) if v and float(v) > 0 else None
        if f != self._cfg.focal_px:
            self._custom(focal_px=f, focal_mm=None, sensor_width_mm=None)

    focalPx = Property(float, _get_focal, _set_focal, notify=configChanged)

    def _get_nc(self) -> bool:
        return self._cfg.allow_noncommercial

    def _set_nc(self, v: bool) -> None:
        self._update(self.licenseStateChanged, allow_noncommercial=bool(v))
        self.executionStateChanged.emit()

    allowNonCommercial = Property(bool, _get_nc, _set_nc, notify=licenseStateChanged)

    @Property(bool, notify=licenseStateChanged)
    def isLicenseBlocked(self) -> bool:
        m = ALGO_CATALOG[self._cfg.sfm_algo]
        return not m.commercial_safe and not self._cfg.allow_noncommercial

    @Property(str, notify=licenseStateChanged)
    def spdxBadgeText(self) -> str:
        m = ALGO_CATALOG[self._cfg.sfm_algo]
        if m.commercial_safe:
            return f"SPDX: {m.spdx} · Commercial FLOSS"
        if self._cfg.allow_noncommercial:
            return f"SPDX: {m.spdx} · Non-Commercial Override"
        return f"BLOCKED: {m.spdx} · Enable Override"

    @Property(bool, notify=executionStateChanged)
    def canStart(self) -> bool:
        ok = bool(self._cfg.video_paths) and all(Path(p).is_file() for p in self._cfg.video_paths)
        return ok and not self._is_running and not self.isLicenseBlocked

    @Property(bool, notify=executionStateChanged)
    def isRunning(self) -> bool:
        return self._is_running

    @Property(int, notify=executionStateChanged)
    def overallPct(self) -> int:
        return self._overall_pct

    @Property(str, notify=executionStateChanged)
    def statusBanner(self) -> str:
        return self._status_banner

    @Property(str, notify=mediaProbed)
    def mediaSummary(self) -> str:
        if self._video_meta is None:
            return "No capture loaded — drag & drop MP4, MKV, MOV, AVI or WebM anywhere (Shift+drop adds a ring)"
        m = self._video_meta
        pipe = "16-BIT LINEAR PNG" if m.is_high_bitdepth else "8-BIT LOSSLESS PNG"
        rings = f"  ·  {len(self._cfg.video_paths)} rings" if len(self._cfg.video_paths) > 1 else ""
        return f"{m.filename}  ·  {m.width}x{m.height} @ {m.fps} Hz  ·  {m.codec} ({m.pix_fmt})  ·  {pipe}{rings}"

    # ------------------------------------------------------------------ viewport properties
    def _vprop(attr: str, typ: type, clamp: Optional[Callable] = None, allowed: Optional[tuple] = None,  # noqa: N805
               extra: Optional[str] = None, notify=None):
        def getter(self):
            return getattr(self, attr)

        def setter(self, v):
            v = typ(v)
            if clamp is not None:
                v = clamp(v)
            if allowed is not None and v not in allowed:
                return
            if v != getattr(self, attr):
                setattr(self, attr, v)
                if extra:
                    getattr(self, extra).emit()
                self.viewportModeChanged.emit()
        return Property(typ, getter, setter, notify=notify)

    renderStyle = _vprop("_render_style", str, allowed=SHADER_MODES, notify=viewportModeChanged)
    showFrustums = _vprop("_show_frustums", bool, notify=viewportModeChanged)
    showGrid = _vprop("_show_grid", bool, notify=viewportModeChanged)
    orthoProjection = _vprop("_ortho", bool, notify=viewportModeChanged)
    pointSizePx = _vprop("_point_size", float, lambda v: max(1.0, min(16.0, v)), notify=viewportModeChanged)
    clipEnabled = _vprop("_clip_enabled", bool, notify=viewportModeChanged)
    clipAxis = _vprop("_clip_axis", str, allowed=("X", "Y", "Z"), notify=viewportModeChanged)
    clipOffsetNorm = _vprop("_clip_offset", float, lambda v: max(-1.0, min(1.0, v)), notify=viewportModeChanged)
    clipInvert = _vprop("_clip_invert", bool, notify=viewportModeChanged)
    platterCutEnabled = _vprop("_platter_cut_enabled", bool, notify=viewportModeChanged)
    platterCutZ = _vprop("_platter_cut_z", float, notify=viewportModeChanged)
    del _vprop

    def _get_tool(self) -> str:
        return self._active_tool

    def _set_tool(self, t: str) -> None:
        if t in ("orbit", "measure_scale") and t != self._active_tool:
            self._active_tool = t
            self.measurementChanged.emit()
            self.viewportModeChanged.emit()

    activeTool = Property(str, _get_tool, _set_tool, notify=measurementChanged)

    @Property(float, notify=measurementChanged)
    def measuredDistance(self) -> float:
        if self._ruler_a is None or self._ruler_b is None:
            return 0.0
        return float(np.linalg.norm(np.subtract(self._ruler_b, self._ruler_a)))

    @Property(bool, notify=measurementChanged)
    def hasTwoRulerPoints(self) -> bool:
        return self._ruler_a is not None and self._ruler_b is not None and self.measuredDistance > 1e-12

    @Property(bool, notify=measurementChanged)
    def isMetricCalibrated(self) -> bool:
        return bool(self._store and self._store.is_metric_calibrated)

    @Property(str, notify=measurementChanged)
    def unitName(self) -> str:
        return self._store.unit_name if self._store else "Sim(3)"

    @Property(bool, notify=measurementChanged)
    def isCanonicalTurntable(self) -> bool:
        return bool(self._store and self._store.up_axis == "+Z")

    @Property(int, notify=cameraSelectionChanged)
    def selectedCameraIndex(self) -> int:
        return self._selected_camera.index if self._selected_camera is not None else -1

    @Property(int, notify=cameraSelectionChanged)
    def selectedDiagnosticIndex(self) -> int:
        if self._selected_camera is None:
            return -1
        for k, d in enumerate(self._diagnostics):
            if d.filename == self._selected_camera.name:
                return k
        return -1

    # structured read-only accessors for the View
    @property
    def stage_states(self) -> List[str]:
        return list(self._stage_states)

    @property
    def diagnostics(self) -> List[KeyframeDiagnostic]:
        return list(self._diagnostics)

    @property
    def selected_pc_formats(self) -> Tuple[str, ...]:
        return self._cfg.pc_formats

    @property
    def selected_mesh_formats(self) -> Tuple[str, ...]:
        return self._cfg.mesh_formats

    @property
    def latest_payload(self) -> Optional[SceneGeometryPayload]:
        return self._latest_payload

    @property
    def ruler_points(self):
        return self._ruler_a, self._ruler_b

    @property
    def selected_camera_record(self) -> Optional[CameraInspectionRecord]:
        return self._selected_camera

    @property
    def store(self) -> Optional[MutableSceneStore]:
        return self._store

    @property
    def config(self) -> PipelineConfig:
        return self._cfg

    # ------------------------------------------------------------------ commands
    @Slot(str)
    def loadVideoCommand(self, raw_path: str) -> None:
        self._load_videos([raw_path], append=False)

    @Slot(str)
    def addElevationRingCommand(self, raw_path: str) -> None:
        self._load_videos([raw_path], append=True)

    @Slot(int)
    def removeRingCommand(self, index: int) -> None:
        paths = list(self._cfg.video_paths)
        if 0 <= index < len(paths):
            paths.pop(index)
            self._update(self.configChanged, video_paths=tuple(paths))
            self.mediaProbed.emit()
            self.executionStateChanged.emit()

    def _load_videos(self, raw_paths: List[str], append: bool) -> None:
        clean = [p.strip() for p in raw_paths if p and p.strip()]
        if not clean:
            return
        p = Path(clean[0]).expanduser().resolve()
        if not p.is_file():
            self._status_banner = f"File not found: {p}"
            self.executionStateChanged.emit()
            return
        paths = list(self._cfg.video_paths) if append else []
        if str(p) not in paths:
            paths.append(str(p))
        out = self._cfg.output_dir if (append and self._cfg.output_dir) else str(p.parent / f"{p.stem}_3d")
        self._update(self.configChanged, video_paths=tuple(paths), output_dir=out)
        if append and len(paths) > 1:
            self._update(self.configChanged, turntable=True)
            self._status_banner = f"Ring #{len(paths)} added ({p.name}); turntable mode enabled."
            self.executionStateChanged.emit()
            self.mediaProbed.emit()
            return
        self._status_banner = f"Probing stream metadata for '{p.name}'..."
        self.executionStateChanged.emit()
        self._spawn(lambda: probe_video_metadata(p), self._on_media_probed,
                    lambda err: self.logAppended.emit(f"[WARN] ffprobe failed: {err}"))

    def _on_media_probed(self, meta: object) -> None:
        self._video_meta = meta  # type: ignore[assignment]
        self._status_banner = f"Ready to reconstruct '{self._video_meta.filename}' -> {self._cfg.output_dir}"
        self.logAppended.emit(f"[MEDIA] {self.mediaSummary}")
        self.mediaProbed.emit()
        self.executionStateChanged.emit()

    @Slot(str)
    def applyPresetCommand(self, preset_id: str) -> None:
        p = WORKFLOW_PRESETS.get(preset_id)
        if p is None:
            return
        self._cfg = replace(self._cfg, preset_id=p.preset_id, sfm_algo=p.sfm_algo, matcher=p.matcher,
                            compute_backend=p.compute_backend, splat_algo=p.splat_algo,
                            readout_fraction=p.readout_fraction, fps_cap=p.fps_cap, keyframe_window=p.keyframe_window,
                            pc_formats=p.pc_formats, mesh_formats=p.mesh_formats, turntable=p.turntable,
                            mesher=p.mesher)
        if self._settings is not None:
            self._settings.setValue("preset_id", preset_id)
        self._status_banner = f"Preset '{p.label}': {p.subtitle}"
        self.configChanged.emit()
        self.licenseStateChanged.emit()
        self.executionStateChanged.emit()

    @Slot(str, str, bool)
    def toggleExportFormatCommand(self, category: str, fmt: str, enabled: bool) -> None:
        universe, field_name = ((ALL_PC_FORMATS, "pc_formats") if category == "pc" else (ALL_MESH_FORMATS, "mesh_formats"))
        if fmt not in universe:
            return
        cur = list(getattr(self._cfg, field_name))
        if enabled and fmt not in cur:
            cur.append(fmt)
        elif not enabled and fmt in cur:
            cur.remove(fmt)
        self._custom(**{field_name: tuple(cur)})

    @Slot()
    def loadSyntheticDemoCommand(self) -> None:
        store, diags = generate_synthetic_metrology_demo()
        self._diagnostics = diags
        self._stage_states = ["done"] * len(STAGE_TITLES)
        self._overall_pct = 100
        self._ruler_a = self._ruler_b = None
        self._selected_camera = None
        self._ingest_store(store)
        self._status_banner = (f"Loaded genus-1 fluted torus specimen — {len(store.images)} poses, "
                               f"{len(store.mesh_faces):,} triangles, BA RMS = {store.rms_reproj_px:.3f} px")
        self.logAppended.emit("[DEMO] Loaded machined fluted-torus specimen with curvature field.")
        for sig in (self.stagesUpdated, self.diagnosticsUpdated, self.measurementChanged, self.cameraSelectionChanged,
                    self.executionStateChanged):
            sig.emit()

    @Slot(str)
    def loadResultFolderCommand(self, folder: str) -> None:
        """Open a finished vid2sfm output folder: sparse model, mesh, keyframe telemetry, frame and unit."""
        import json

        from .colmap_io import read_colmap_binary_model
        from .export import read_ply_mesh
        from .keyframes import diag_from_dict
        from .mesh import taubin_smooth_and_curvature

        out = Path(folder).expanduser().resolve()
        try:
            cams, ims, pts = read_colmap_binary_model(out / "sparse")
        except Exception as exc:
            self._status_banner = f"Not a vid2sfm output folder ({out / 'sparse'}): {exc}"
            self.executionStateChanged.emit()
            return
        diags: List[KeyframeDiagnostic] = []
        markers = sorted((out / "_work" / "_dag").glob("01_keyframes_*.done.json"), key=lambda p: p.stat().st_mtime)
        if markers:
            diags = [diag_from_dict(d) for d in json.loads(markers[-1].read_text(encoding="utf-8")).get("diagnostics", [])]
        store = MutableSceneStore.from_model(cams, ims, pts, out / "_work" / "keyframes", diags)
        mf = out / "manifest.json"
        if mf.is_file():
            m = json.loads(mf.read_text(encoding="utf-8"))
            store.unit_name = str(m.get("unit", "Sim(3)"))
            store.is_metric_calibrated = store.unit_name not in ("Sim(3)", "")
            frame = m.get("frame", {}) or {}
            store.up_axis = str(frame.get("up_axis", "-Y"))
            store.platter_radius = float(frame.get("platter_radius", 0.0) or 0.0)
            store.turntable_detected = bool((m.get("config") or {}).get("turntable", False))
            store.rms_reproj_px = float((m.get("bundle_adjustment") or {}).get("rms_final_px", 0.0) or 0.0)
        mesh_ply = out / "meshes" / "model.ply"
        if mesh_ply.is_file():
            v, f, c = read_ply_mesh(mesh_ply)
            store.mesh_vertices, store.mesh_faces, store.mesh_colors = v, f, c
            if len(f):
                _, store.vertex_curvature = taubin_smooth_and_curvature(v, f, 0)
        self._diagnostics = diags
        self._stage_states = ["done"] * len(STAGE_TITLES)
        self._overall_pct = 100
        self._ruler_a = self._ruler_b = None
        self._selected_camera = None
        self._update(self.configChanged, output_dir=str(out))
        self._ingest_store(store)
        self._status_banner = (f"Opened {out.name}: {len(ims)} cameras, {len(pts):,} points, "
                               f"{len(store.mesh_faces):,} triangles ({store.unit_name})")
        self.logAppended.emit(f"[OPEN] {out}")
        warn = (json.loads(mf.read_text(encoding="utf-8")).get("frame") or {}).get("focal_observability") \
            if mf.is_file() else None
        if warn:
            self._status_banner += " — focal length unobservable, shape may be distorted"
            self.logAppended.emit(f"[WARN] {warn}")
        for sig in (self.stagesUpdated, self.diagnosticsUpdated, self.measurementChanged, self.cameraSelectionChanged,
                    self.executionStateChanged):
            sig.emit()

    @Slot(object, object)
    def pickViewportRayCommand(self, ray_origin: object, ray_dir: object) -> None:
        if self._store is None:
            return
        o = np.asarray(ray_origin, dtype=np.float64)
        d = np.asarray(ray_dir, dtype=np.float64)
        if self._active_tool == "measure_scale":
            hit = ray_pick_scene_point(self._store, o, d)
            if hit is None:
                self._status_banner = "Measure ray missed the model — click directly on the surface or points."
                self.executionStateChanged.emit()
                return
            pt = (float(hit[0]), float(hit[1]), float(hit[2]))
            if self._ruler_a is None or self._ruler_b is not None:
                self._ruler_a, self._ruler_b = pt, None
                self._status_banner = "Landmark A anchored — click landmark B."
            else:
                self._ruler_b = pt
                self._status_banner = (f"Measured |AB| = {self.measuredDistance:.5f} {self.unitName} — "
                                       "enter the true length to calibrate.")
                self.logAppended.emit(f"[MEASURE] |AB| = {self.measuredDistance:.6f} {self.unitName}")
            self.measurementChanged.emit()
            self.viewportModeChanged.emit()
            self.executionStateChanged.emit()
            return
        radius = max((self._latest_payload.bbox_radius if self._latest_payload else 2.0) * 0.14, 1e-6)
        rec = ray_pick_camera_frustum(self._store, o, d, radius)
        if rec is not None:
            self._selected_camera = rec
            self._status_banner = (f"Camera #{rec.index} ({rec.name}) · f=({rec.focal_px[0]}, {rec.focal_px[1]}) px "
                                   f"· ΔGRIC={rec.delta_gric:+.1f}")
            self.cameraSelectionChanged.emit()
            self.viewportModeChanged.emit()
            self.executionStateChanged.emit()

    @Slot(int)
    def selectCameraByIndexCommand(self, index: int) -> None:
        if self._store is None:
            return
        recs = self._store.camera_records
        self._selected_camera = recs[index] if 0 <= index < len(recs) else None
        self.cameraSelectionChanged.emit()
        self.viewportModeChanged.emit()

    @Slot(int)
    def selectCameraByDiagnosticIndexCommand(self, diag_index: int) -> None:
        if self._store is None or not (0 <= diag_index < len(self._diagnostics)):
            return
        name = self._diagnostics[diag_index].filename
        for r in self._store.camera_records:
            if r.name == name:
                self._selected_camera = r
                break
        else:
            self._status_banner = f"Candidate #{diag_index} was not registered as a camera."
            self.executionStateChanged.emit()
            return
        self.cameraSelectionChanged.emit()
        self.viewportModeChanged.emit()

    @Slot()
    def clearSelectionAndRulerCommand(self) -> None:
        self._ruler_a = self._ruler_b = None
        self._selected_camera = None
        self._active_tool = "orbit"
        self.measurementChanged.emit()
        self.cameraSelectionChanged.emit()
        self.viewportModeChanged.emit()

    @Slot(float)
    def applyMetricScaleCommand(self, target_length: float) -> None:
        """Sim(3) -> SE(3): rescale so |AB| equals the true length (mm) and re-export."""
        if self._store is None or not self.hasTwoRulerPoints or target_length <= 0.0:
            return
        s = float(target_length) / self.measuredDistance
        apply_metric_scale_to_store(self._store, s, "mm")
        self._ruler_a = tuple(x * s for x in self._ruler_a)  # type: ignore[assignment]
        self._ruler_b = tuple(x * s for x in self._ruler_b)  # type: ignore[assignment]
        self._ingest_store(self._store)
        msg = f"Calibrated Sim(3) -> SE(3) by x{s:.6f} (|AB| = {self.measuredDistance:.4f} mm)."
        msg += self._reexport()
        self._status_banner = msg
        self.logAppended.emit(f"[METRIC SE(3)] {msg}")
        self.measurementChanged.emit()
        self.executionStateChanged.emit()

    def _reexport(self) -> str:
        out = self._cfg.output_dir
        if self._store is None or not out or not Path(out).exists() or not (Path(out) / "manifest.json").exists():
            return ""
        pcs, meshes = export_calibrated_store_artifacts(self._store, Path(out), self._cfg.pc_formats,
                                                        self._cfg.mesh_formats)
        return f" Re-exported {len(pcs) + len(meshes)} files ({self._store.unit_name})."

    @Slot(str)
    def exportCalibrationMatCommand(self, svg_path: str) -> None:
        from .turntable import generate_printable_aruco_turntable_svg

        out = generate_printable_aruco_turntable_svg(Path(svg_path))
        self._status_banner = f"Printable A4 mat written: {out} (print at 100%, verify the 100 mm bar)."
        self.logAppended.emit(f"[MAT] {out}")
        self.executionStateChanged.emit()

    @Slot()
    def alignAndCropPlatterCommand(self) -> None:
        """Canonical +Z turntable frame (if not already) and platter trim at platterCutZ; re-exports."""
        if self._store is None:
            return
        from .turntable import canonicalize_turntable_frame_and_crop_platter, crop_platter

        try:
            if self._store.up_axis != "+Z":
                cal = canonicalize_turntable_frame_and_crop_platter(self._store)
                self.logAppended.emit(f"[TURNTABLE] axis {np.round(cal.axis_world_before, 4).tolist()}, orbit radius "
                                      f"{cal.mean_orbit_radius:.4f} ± {cal.radial_circularity_rms:.4f}")
            removed = (0, 0)
            if self._platter_cut_enabled:
                removed = crop_platter(self._store, self._platter_cut_z)
        except ValueError as exc:
            self._status_banner = f"Turntable alignment failed: {exc}"
            self.executionStateChanged.emit()
            return
        self._ruler_a = self._ruler_b = None
        self._ingest_store(self._store)
        msg = (f"Aligned to +Z platter frame; trimmed {removed[0]} points / {removed[1]} triangles below "
               f"z = {self._platter_cut_z:g}." if self._platter_cut_enabled else "Aligned to +Z platter frame.")
        msg += self._reexport()
        self._status_banner = msg
        self.logAppended.emit(f"[TURNTABLE] {msg}")
        self.measurementChanged.emit()
        self.executionStateChanged.emit()

    @Slot()
    def previewMasksCommand(self) -> None:
        """Mask preview on frames at 0°, 120°, 240° of the first ring (background thread)."""
        if not self._cfg.video_paths:
            self._status_banner = "Load a turntable video first."
            self.executionStateChanged.emit()
            return
        video = Path(self._cfg.video_paths[0])
        plate = Path(self._cfg.bg_plate) if self._cfg.bg_plate else None

        def job() -> list:
            import cv2

            from .turntable import preview_mask_overlay, temporal_background_model

            tmp = Path(tempfile.mkdtemp(prefix="vid2sfm_mask_"))
            cap = cv2.VideoCapture(str(video))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if n <= 0:
                raise RuntimeError("cannot count frames")
            samples = []
            for k, fi in enumerate(np.linspace(0, n - 1, 24).astype(int)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                ok, fr = cap.read()
                if ok:
                    p = tmp / f"s_{k:02d}.png"
                    cv2.imwrite(str(p), fr)
                    samples.append(p)
            cap.release()
            bg, hull = temporal_background_model(samples, plate)
            outs = []
            for j in (0, len(samples) // 3, 2 * len(samples) // 3):
                o = tmp / f"preview_{j:02d}.png"
                cv2.imwrite(str(o), preview_mask_overlay(samples[j], bg, hull,
                                                         filter_specular=self._cfg.specular_filter))
                outs.append(str(o))
            return outs

        self._status_banner = "Computing mask preview..."
        self.executionStateChanged.emit()

        def ok(paths: object) -> None:
            self._status_banner = "Mask preview: emerald = kept silhouette, magenta = rejected glare, amber = ArUco."
            self.executionStateChanged.emit()
            self.maskPreviewReady.emit(list(paths))  # type: ignore[arg-type]

        def fail(err: str) -> None:
            self._status_banner = f"Mask preview failed: {err}"
            self.executionStateChanged.emit()

        self._spawn(job, ok, fail)

    @Slot()
    def startPipelineCommand(self) -> None:
        if not self.canStart:
            return
        self._is_running = True
        self._overall_pct = 2
        self._stage_states = ["idle"] * len(STAGE_TITLES)
        self._diagnostics.clear()
        self._selected_camera = None
        for sig in (self.stagesUpdated, self.diagnosticsUpdated, self.cameraSelectionChanged, self.executionStateChanged):
            sig.emit()
        cfg = replace(self._cfg, platter_cut_z=self._platter_cut_z if self._platter_cut_enabled else None)
        thread = QThread(self)
        worker = _PipelineWorker(cfg)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.stageEvent.connect(self._on_stage)
        worker.diagnosticEvent.connect(self._on_diag)
        worker.storeEvent.connect(self._ingest_store)
        worker.logEvent.connect(self.logAppended.emit)
        worker.finishedOk.connect(self._on_ok)
        worker.failedError.connect(self._on_err)
        worker.doneSignal.connect(thread.quit)
        thread.finished.connect(self._on_thread_finished)
        self._worker = worker
        self._pipeline_thread = thread
        thread.start()

    @Slot()
    def abortPipelineCommand(self) -> None:
        if self._worker is not None and self._is_running:
            self._worker.cancel.cancel()
            self._status_banner = "Terminating active child process tree..."
            self.logAppended.emit("[ABORT] Cancellation requested.")
            self.executionStateChanged.emit()

    def wait_for_pipeline(self, ms: int = 3_600_000) -> None:
        t = getattr(self, "_pipeline_thread", None)
        if t is not None:
            t.wait(ms)

    # ------------------------------------------------------------------ worker callbacks
    def _ingest_store(self, store: MutableSceneStore) -> None:
        self._store = store
        self._latest_payload = pack_store_to_gpu_payload(store)
        self.geometryUpdated.emit(self._latest_payload)
        self.measurementChanged.emit()

    def _on_stage(self, ev: StageProgressEvent) -> None:
        self._stage_states[ev.stage_index] = ev.status
        self._overall_pct = ev.overall_pct
        self._status_banner = ev.message
        self.logAppended.emit(f"[{ev.stage_name}] {ev.message}")
        self.stagesUpdated.emit()
        self.executionStateChanged.emit()

    def _on_diag(self, d: KeyframeDiagnostic) -> None:
        self._diagnostics.append(d)
        self.diagnosticsUpdated.emit()

    def _on_ok(self, manifest: str) -> None:
        self.logAppended.emit(f"[COMPLETE] Manifest: {manifest}")

    def _on_err(self, err: str) -> None:
        self._stage_states = ["error" if s == "running" else s for s in self._stage_states]
        self._status_banner = f"Stopped: {err}"
        self.logAppended.emit(f"[STOPPED] {err}")
        self.stagesUpdated.emit()

    def _on_thread_finished(self) -> None:
        self._is_running = False
        self._worker = None
        self.executionStateChanged.emit()

    def snapshot_store(self) -> Optional[MutableSceneStore]:
        return copy.deepcopy(self._store)
