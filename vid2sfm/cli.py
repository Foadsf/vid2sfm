# SPDX-License-Identifier: Apache-2.0
"""vid2sfm command line: video(s) in, 3-D model out in every requested format."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from pathlib import Path
from typing import Optional, Sequence

from . import __version__
from .export import ALL_MESH_FORMATS, ALL_PC_FORMATS, parse_formats
from .pipeline import PipelineCallbacks, PipelineConfig, StageProgressEvent, run_pipeline
from .retrieval import AVIT_DEFAULT_CHECKPOINT, RETRIEVAL_METHODS
from .runtime import CancelToken, PipelineAborted
from .sfm import ALGO_CATALOG, backend_availability

from .compute import COMPUTE_BACKENDS  # noqa: E402


def build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vid2sfm",
        description="FLOSS, vendor-agnostic monocular video -> 3-D reconstruction (point clouds, meshes, CAD).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("videos", nargs="*", help="One or more relative/absolute video paths (any FFmpeg container/codec). "
                                             "Several clips = several elevation rings of one object.")
    p.add_argument("-o", "--output-dir", default=None, help="Output directory (default: <video_stem>_3d next to the video).")
    p.add_argument("--version", action="version", version=f"vid2sfm {__version__}")

    g = p.add_argument_group("SfM engine")
    g.add_argument("--sfm-algo", choices=tuple(ALGO_CATALOG), default="glomap", help="Monocular SfM engine.")
    g.add_argument("--adapter-cmd", default="", help="Command template for engines without a bundled adapter; "
                                                     "placeholders {images} {output} {python}.")
    g.add_argument("--allow-noncommercial-weights", action="store_true",
                   help="Permit CC-BY-NC-SA / research-only engines (blocked by default).")
    g.add_argument("--matcher", choices=("rootsift", "onnx-lightglue"), default="rootsift")
    g.add_argument("--onnx-matcher-path", default="", help="LightGlue-style ONNX matcher (kpts0/kpts1/desc0/desc1).")
    g.add_argument("--retrieval", choices=RETRIEVAL_METHODS, default="auto",
                   help="Global image signature for extra pair candidates: rootsift (mean RootSIFT), avit (Active Vision "
                        "Transformer features; needs the avit package and a checkpoint), none. auto = rootsift for "
                        "turntable cross-ring pairs, none for hand-held video.")
    g.add_argument("--retrieval-topk", type=int, default=5, help="Retrieved pairs per frame beyond the sequential window.")
    g.add_argument("--avit-checkpoint", default="",
                   help=f"aViT checkpoint path or file name in the model folder (default {AVIT_DEFAULT_CHECKPOINT}, "
                        "Apache-2.0 weights).")
    g.add_argument("--avit-glimpses", type=int, default=4, help="Foveated glimpses per square tile (1, 4 or 9).")
    g.add_argument("--max-features", type=int, default=8192)
    g.add_argument("--match-window", type=int, default=12, help="Sequential matching window (+ exponential loop strides).")
    g.add_argument("--camera-model", choices=("SIMPLE_RADIAL", "RADIAL", "OPENCV", "FULL_OPENCV", "PINHOLE"),
                   default="OPENCV")
    g.add_argument("--camera-mode", choices=("single", "per-image"), default="single",
                   help="Intrinsics sharing during SfM (per-frame breathing is estimated afterwards in BA).")
    g.add_argument("--focal-px", type=float, default=None,
                   help="Known focal length in pixels at the video's resolution; held fixed in SfM and BA. "
                        "Needed for metrology on single-ring turntables without the ArUco mat.")
    g.add_argument("--focal-mm", type=float, default=None, help="Known focal length in mm (needs --sensor-width-mm).")
    g.add_argument("--sensor-width-mm", type=float, default=None,
                   help="Sensor long-side width in mm, to convert --focal-mm to pixels.")
    g.add_argument("--principal-point", default=None, metavar="CX,CY",
                   help="Principal point in pixels (default: image centre); used with a known focal.")

    g = p.add_argument_group("Compute")
    g.add_argument("--compute-backend", choices=COMPUTE_BACKENDS, default="auto",
                   help="Preferred accelerator family. It selects the OpenCL device and kernel format (OpenCL C or "
                        "SPIR-V) for vid2sfm's kernels, the ONNX Runtime provider for ONNX matchers, and the torch "
                        "device for aViT. vid2sfm has no Vulkan compute path: 'vulkan-spirv' means SPIR-V kernels "
                        "on OpenCL plus ONNX Runtime's WebGPU provider. --list-devices shows what a request "
                        "resolves to, and the manifest records what ran.")
    g.add_argument("--opencl-device", default="", help="Substring of the OpenCL device/platform name to use.")

    g = p.add_argument_group("Keyframes")
    g.add_argument("--fps-cap", type=float, default=6.0, help="Decode rate before sharpness selection (Hz).")
    g.add_argument("--keyframe-window", type=int, default=3, help="Keep the sharpest frame of each window.")
    g.add_argument("--no-gric-gate", action="store_true", help="Disable the Torr GRIC(F)<GRIC(H) parallax gate.")
    g.add_argument("--min-flow-px", type=float, default=2.0, help="Minimum median flow for a keyframe.")
    g.add_argument("--max-gap", type=int, default=6, help="Force a keyframe after this many rejected candidates.")

    g = p.add_argument_group("Bundle adjustment")
    g.add_argument("--readout-fraction", type=float, default=0.85,
                   help="CMOS rolling-shutter readout fraction gamma in [0,1]; 0 = global shutter.")
    g.add_argument("--breathing", choices=("auto", "on", "off"), default="auto", help="Per-frame focus breathing.")
    g.add_argument("--max-reproj-error", type=float, default=0.6, help="Cull observations above this (px) before L2 polish.")
    g.add_argument("--min-tri-angle", type=float, default=2.0, help="Cull points triangulated below this angle (deg).")
    g.add_argument("--ba-iterations", type=int, default=40)

    g = p.add_argument_group("Dense, surface, radiance fields")
    g.add_argument("--mesher", choices=("auto", "openmvs", "poisson", "alpha", "none"), default="auto",
                   help="auto = OpenMVS when installed, else alpha complex.")
    g.add_argument("--alpha-multiplier", type=float, default=3.4)
    g.add_argument("--poisson-depth", type=int, default=9)
    g.add_argument("--refine-scales", type=int, default=2, help="OpenMVS RefineMesh scales.")
    g.add_argument("--mvs-resolution-level", type=int, default=1, help="OpenMVS DensifyPointCloud resolution level.")
    g.add_argument("--splat-algo", choices=("brush", "opensplat", "none"), default="none")
    g.add_argument("--splat-iters", type=int, default=12000)

    g = p.add_argument_group("Export")
    g.add_argument("--pc-formats", default="all", help=f"Comma list or 'all': {','.join(ALL_PC_FORMATS)}")
    g.add_argument("--mesh-formats", default="all", help=f"Comma list or 'all': {','.join(ALL_MESH_FORMATS)}")
    g.add_argument("--metric-scale", type=float, default=None, help="Multiply the Sim(3) model by this factor ...")
    g.add_argument("--metric-unit", default="mm", help="... and label the result with this unit.")

    g = p.add_argument_group("Scan completion")
    g.add_argument("--completion-package", action="store_true",
                   help="Write <out>/completion: observed surface, occupied/free/unknown volume and posed frames, "
                        "the conditioning learned scan completion (e.g. GenComplete) needs.")
    g.add_argument("--complete-cmd", default="",
                   help="Completion tool command template (implies --completion-package); placeholders {package} "
                        "{volume} {surface} {frames} {transforms} {output} {python}. Its mesh is labelled per vertex "
                        "as observed / generated / conflict; the measured model is not changed.")
    g.add_argument("--completion-resolution", type=int, default=128, help="Voxels along the longest scene axis.")
    g.add_argument("--completion-frames", type=int, default=32, help="Posed keyframes in the package (0 = all).")
    g.add_argument("--grog3d", action="store_true",
                   help="Complete the scene with Grog3D (facebook/grog3d; FAIR Noncommercial weights, needs "
                        "--allow-noncommercial-weights; Linux + 48 GB GPU). vid2sfm picks the views, undistorts "
                        "them, registers the mesh to the SfM frame and labels its provenance.")
    g.add_argument("--grog3d-cmd", default="grog3d {images} --out {output}",
                   help="Grog3D command template; {images} expands to the chosen views (reference first), "
                        "{output} must receive single_repaired.ply or single.ply. May wrap a remote GPU call.")
    g.add_argument("--grog3d-views", type=int, default=4, help="Views to give Grog3D (default 4, as its examples).")
    g.add_argument("--grog3d-reference", default="",
                   help="Keyframe name to use as Grog3D's reference view (default: the one seeing most points).")

    g = p.add_argument_group("Turntable")
    g.add_argument("--turntable", action="store_true",
                   help="Turntable mode: shared intrinsics, locked breathing, circular pairs, masks, +Z axis frame.")
    g.add_argument("--bg-mask", choices=("auto-temporal", "aruco-mat", "bg-plate", "none"), default="auto-temporal")
    g.add_argument("--bg-plate", default="", help="Empty-turntable reference image for exact background subtraction.")
    g.add_argument("--no-specular-filter", action="store_true", help="Keep stationary specular glare in SfM masks.")
    g.add_argument("--platter-cut-z", type=float, default=None, help="Remove geometry below this height (canonical frame).")
    g.add_argument("--generate-turntable-mat", metavar="OUT_SVG", default=None,
                   help="Write the printable A4 ArUco mat SVG and exit.")

    g = p.add_argument_group("Run control")
    g.add_argument("--force", action="store_true", help="Ignore cached stages.")
    g.add_argument("--list-algos", action="store_true", help="List SfM engines, licences and availability, then exit.")
    g.add_argument("--list-devices", action="store_true", help="List OpenCL devices and ONNX Runtime providers, then exit.")
    g.add_argument("--selftest", nargs=argparse.REMAINDER, metavar="ARGS",
                   help="Run self-contained runtime checks (e.g. --selftest --gui --json out.json) and exit.")
    g.add_argument("--json-progress", action="store_true", help="Emit progress events as JSON lines on stderr.")
    g.add_argument("-q", "--quiet", action="store_true", help="Only errors and the manifest path.")
    return p


def _intrinsics_from_args(a: argparse.Namespace) -> dict:
    if a.focal_px is not None and a.focal_mm is not None:
        raise ValueError("give either --focal-px or --focal-mm, not both")
    if a.focal_px is not None and a.focal_px <= 0:
        raise ValueError("--focal-px must be positive")
    if a.focal_mm is not None and (a.focal_mm <= 0 or not a.sensor_width_mm or a.sensor_width_mm <= 0):
        raise ValueError("--focal-mm needs a positive value and a positive --sensor-width-mm")
    pp = None
    if a.principal_point:
        if a.focal_px is None and a.focal_mm is None:
            raise ValueError("--principal-point needs --focal-px or --focal-mm")
        try:
            cx, cy = (float(x) for x in a.principal_point.split(","))
        except ValueError:
            raise ValueError("--principal-point must be CX,CY in pixels") from None
        pp = (cx, cy)
    return {"focal_px": a.focal_px, "focal_mm": a.focal_mm, "sensor_width_mm": a.sensor_width_mm, "principal_px": pp}


def config_from_args(a: argparse.Namespace) -> PipelineConfig:
    for name, value, minimum in (("--match-window", a.match_window, 1), ("--ba-iterations", a.ba_iterations, 1),
                                 ("--max-features", a.max_features, 1), ("--poisson-depth", a.poisson_depth, 1)):
        if value < minimum:
            raise ValueError(f"{name} must be >= {minimum} (got {value})")
    if a.fps_cap <= 0:
        raise ValueError(f"--fps-cap must be positive (got {a.fps_cap})")
    return PipelineConfig(
        **_intrinsics_from_args(a),
        video_paths=tuple(a.videos), output_dir=a.output_dir or "", sfm_algo=a.sfm_algo, matcher=a.matcher,
        onnx_matcher_path=a.onnx_matcher_path, compute_backend=a.compute_backend, opencl_device=a.opencl_device,
        splat_algo=a.splat_algo, splat_iters=a.splat_iters, readout_fraction=max(0.0, min(1.0, a.readout_fraction)),
        breathing=a.breathing, fps_cap=a.fps_cap, keyframe_window=a.keyframe_window, gric_gate=not a.no_gric_gate,
        min_flow_px=a.min_flow_px, max_gap=a.max_gap, max_features=a.max_features, match_window=a.match_window,
        camera_model=a.camera_model, camera_mode=a.camera_mode, max_reproj_error=a.max_reproj_error,
        min_tri_angle=a.min_tri_angle, ba_iterations=a.ba_iterations, mesher=a.mesher,
        alpha_multiplier=a.alpha_multiplier, poisson_depth=a.poisson_depth, refine_scales=a.refine_scales,
        mvs_resolution_level=a.mvs_resolution_level, allow_noncommercial=a.allow_noncommercial_weights,
        force_rebuild=a.force, adapter_cmd=a.adapter_cmd, pc_formats=parse_formats(a.pc_formats, ALL_PC_FORMATS),
        mesh_formats=parse_formats(a.mesh_formats, ALL_MESH_FORMATS), turntable=a.turntable, bg_mask=a.bg_mask,
        bg_plate=a.bg_plate, specular_filter=not a.no_specular_filter, platter_cut_z=a.platter_cut_z,
        metric_scale=a.metric_scale, metric_unit=a.metric_unit,
        retrieval=a.retrieval, retrieval_topk=max(1, a.retrieval_topk), avit_checkpoint=a.avit_checkpoint,
        avit_glimpses=a.avit_glimpses if a.avit_glimpses in (1, 4, 9) else 4,
        completion_package=a.completion_package, completion_cmd=a.complete_cmd,
        completion_resolution=max(8, a.completion_resolution), completion_frames=max(0, a.completion_frames),
        grog3d=a.grog3d, grog3d_cmd=a.grog3d_cmd, grog3d_views=max(1, a.grog3d_views),
        grog3d_reference=a.grog3d_reference,
    )


def _print_algos() -> None:
    avail = backend_availability()
    print(f"{'engine':<12} {'SPDX':<17} {'commercial':<10} {'paradigm':<20} {'status':<14} provider")
    for k, m in ALGO_CATALOG.items():
        print(f"{k:<12} {m.spdx:<17} {'yes' if m.commercial_safe else 'NO':<10} {m.paradigm:<20} {avail[k]:<14} {m.provider}")


def _print_devices(backend: str = "auto", hint: str = "") -> None:
    from .compute import format_table, gpu_min_elems, probe_devices, resolve_backend

    t = probe_devices()
    print(format_table(t))
    plan = resolve_backend(backend, hint, t)
    print(f"\n--compute-backend {backend} resolves to: {plan.summary()}")
    for n in plan.notes:
        print("  note: " + n)
    print(f"Dispatch: kernels below {gpu_min_elems():,} elements stay on the CPU (VID2SFM_GPU_MIN_ELEMS); above it "
          "the first batch is timed and cross-checked on device and CPU (VID2SFM_DISPATCH=measure|gpu|cpu).")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_cli()
    a = parser.parse_args(argv)
    if a.list_algos:
        _print_algos()
        return 0
    if a.list_devices:
        _print_devices(a.compute_backend, a.opencl_device)
        return 0
    if a.selftest is not None:
        from .selftest import main as selftest_main

        return selftest_main(a.selftest)
    if a.generate_turntable_mat:
        from .turntable import generate_printable_aruco_turntable_svg

        out = generate_printable_aruco_turntable_svg(Path(a.generate_turntable_mat))
        print(str(out.resolve()))
        return 0
    if not a.videos:
        parser.error("at least one video path is required")
    for v in a.videos:
        if not Path(v).expanduser().is_file():
            parser.error(f"video not found: {v}")
    try:
        cfg = config_from_args(a)
    except ValueError as exc:
        parser.error(str(exc))

    cancel = CancelToken()

    def _sig(_s, _f):
        sys.stderr.write("\n[ABORT] cancellation requested; terminating child processes...\n")
        cancel.cancel()

    signal.signal(signal.SIGINT, _sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _sig)

    def on_stage(ev: StageProgressEvent) -> None:
        if a.json_progress:
            sys.stderr.write(json.dumps({"stage": ev.stage_index, "name": ev.stage_name, "status": ev.status,
                                         "pct": ev.overall_pct, "message": ev.message}) + "\n")
        elif not a.quiet:
            sys.stderr.write(f"[{ev.overall_pct:3d}%] {ev.stage_name} {ev.status.upper()}: {ev.message}\n")

    def on_log(msg: str) -> None:
        if not a.quiet and not a.json_progress:
            sys.stderr.write(msg + "\n")

    try:
        manifest = run_pipeline(cfg, PipelineCallbacks(on_stage=on_stage, on_log=on_log), cancel)
    except PipelineAborted as exc:
        sys.stderr.write(f"[ABORTED] {exc} Completed stages are cached; re-run to resume.\n")
        return 130
    except PermissionError as exc:
        sys.stderr.write(f"{exc}\n")
        return 3
    except Exception as exc:
        sys.stderr.write(f"[ERROR] {type(exc).__name__}: {exc}\n")
        if os.environ.get("VID2SFM_DEBUG"):
            raise
        return 1
    print(str(manifest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
