# SPDX-License-Identifier: Apache-2.0
"""
Stage 2: GRIC/two-motion verified view graph and pluggable monocular SfM back-ends.

Default engines reuse COLMAP rather than reimplementing it:
  * glomap  -> pycolmap.global_mapping (GLOMAP, merged into COLMAP 4), else `glomap mapper`,
               else `colmap global_mapper`
  * colmap  -> pycolmap.incremental_mapping, else `colmap mapper`
The view graph fed to them is vid2sfm's own: RootSIFT (or ONNX LightGlue) matches filtered by
the sequential two-motion epipolar decomposition (object-vs-scene), then geometrically verified
by COLMAP's own two-view estimator.

Other engines (OpenMVG, AliceVision, ORB-SLAM3, VGGT, VGGSfM, GLUEMAP, MP-SfM, DPV-SLAM, MegaSaM,
MASt3R-SfM) are orchestrated through their own binaries / Python APIs, or through the adapter
contract `--adapter-cmd "<exe> ... {images} ... {output}"` which must leave a COLMAP model in
{output}.  Every engine passes an SPDX licence gate first.
"""

from __future__ import annotations

import math
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from .colmap_io import (BinCamera, BinImage, BinPoint3D, LegacySQLiteDatabase, read_colmap_binary_model,
                        write_colmap_binary_model)
from .features import HybridFeatureMatcher
from .geometry import CAMERA_MODEL_IDS, rotmat_to_qvec
from .gric import verify_two_view_gric_and_segment
from .runtime import CancelToken, PipelineAborted, run_preemptible, split_command_template, which

LogFn = Callable[[str], None]


@dataclass(frozen=True)
class AlgoMeta:
    spdx: str
    commercial_safe: bool
    paradigm: str
    provider: str
    summary: str


ALGO_CATALOG: Dict[str, AlgoMeta] = {
    "glomap": AlgoMeta("BSD-3-Clause", True, "global", "pycolmap / glomap / colmap",
                       "Global rotation averaging + global positioning + BA (default)."),
    "colmap": AlgoMeta("BSD-3-Clause", True, "incremental", "pycolmap / colmap",
                       "Incremental registration with interleaved local/global BA."),
    "openmvg": AlgoMeta("MPL-2.0", True, "global", "openMVG_main_* binaries",
                        "OpenMVG global SfM (6-stage DAG) exported to COLMAP."),
    "alicevision": AlgoMeta("MPL-2.0", True, "incremental", "aliceVision_* binaries",
                            "AliceVision/Meshroom SfM (6-stage DAG) exported to COLMAP."),
    "orbslam3": AlgoMeta("GPL-3.0-only", True, "sequential-slam", "adapter contract",
                         "ORB-SLAM3 monocular via a COLMAP-exporting wrapper."),
    "vggt-omega": AlgoMeta("BSD-3-Clause", True, "feed-forward", "python package `vggt`",
                           "VGGT (VGGT-1B-Commercial weights) feed-forward cameras + points, then BA."),
    "vggsfm": AlgoMeta("BSD-3-Clause", True, "differentiable", "adapter contract", "VGGSfM tracker + differentiable BA."),
    "gluemap": AlgoMeta("BSD-3-Clause", True, "hybrid-global", "adapter contract",
                        "Feed-forward local neighbourhoods fused by global averaging."),
    "mpsfm": AlgoMeta("Apache-2.0", True, "hybrid-incremental", "adapter contract",
                      "Incremental SfM with monocular depth/normal priors."),
    "dpv-slam": AlgoMeta("MIT", True, "sequential-slam", "adapter contract", "DPVO + loop closure (DPV-SLAM)."),
    "megasam": AlgoMeta("Apache-2.0", False, "dynamic-video", "adapter contract",
                        "Dynamic casual video SfM (research weights)."),
    "mast3r": AlgoMeta("CC-BY-NC-SA-4.0", False, "neural-pointmap", "adapter contract",
                       "MASt3R-SfM sparse global alignment (non-commercial)."),
}


def license_gate(algo: str, allow_noncommercial: bool) -> Optional[str]:
    meta = ALGO_CATALOG[algo]
    if meta.commercial_safe or allow_noncommercial:
        return None
    return f"'{algo}' ({meta.spdx}) is blocked in strict FLOSS/commercial mode; pass --allow-noncommercial-weights."


def has_pycolmap() -> bool:
    try:
        import pycolmap  # noqa: F401
        return True
    except Exception:
        return False


def backend_availability() -> Dict[str, str]:
    pyc = has_pycolmap()
    out = {}
    for algo in ALGO_CATALOG:
        if algo == "glomap":
            ok = pyc or bool(which("glomap", "colmap"))
        elif algo == "colmap":
            ok = pyc or bool(which("colmap"))
        elif algo == "openmvg":
            ok = bool(which("openMVG_main_SfM"))
        elif algo == "alicevision":
            ok = bool(which("aliceVision_structureFromMotion"))
        elif algo == "vggt-omega":
            import importlib.util
            ok = importlib.util.find_spec("vggt") is not None
        else:
            ok = bool(os.environ.get(f"VID2SFM_ADAPTER_{algo.upper().replace('-', '_')}"))
        out[algo] = "available" if ok else "not installed"
    return out


# ---------------------------------------------------------------------------
# View-graph construction
# ---------------------------------------------------------------------------

def sequential_pairs(n: int, window: int = 12, loop_stride: bool = True) -> List[Tuple[int, int]]:
    """Sequential window + exponential-stride loop-closure candidate pairs."""
    if window < 1:
        raise ValueError(f"match window must be >= 1 (got {window}); a window of 0 never advances the stride")
    pairs = set()
    for i in range(n):
        for step in range(1, window + 1):
            if i + step < n:
                pairs.add((i, i + step))
        if loop_stride:
            q = window * 2
            while i + q < n:
                pairs.add((i, i + q))
                q *= 2
    return sorted(pairs)


@dataclass
class ViewGraphStats:
    images: int = 0
    candidate_pairs: int = 0
    matched_pairs: int = 0
    parallax_pairs: int = 0
    turntable_pairs: int = 0
    mean_keypoints: float = 0.0
    matcher: str = ""
    database: str = ""

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _read_gray(path: Path) -> np.ndarray:
    g = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise RuntimeError(f"Unreadable frame: {path}")
    return g


def prior_camera_params(camera_model: str, width: int, height: int, focal_px: float,
                        principal_px: Optional[Tuple[float, float]] = None) -> List[float]:
    """COLMAP parameter vector for a known focal length (pixels at frame resolution); distortion starts at 0."""
    if not focal_px or focal_px <= 0:
        raise ValueError(f"focal length must be positive (got {focal_px})")
    cx, cy = principal_px if principal_px else (width / 2.0, height / 2.0)
    f = float(focal_px)
    table = {0: [f, cx, cy], 1: [f, f, cx, cy], 2: [f, cx, cy, 0.0], 3: [f, cx, cy, 0.0, 0.0],
             4: [f, f, cx, cy, 0.0, 0.0, 0.0, 0.0], 6: [f, f, cx, cy] + [0.0] * 8}
    mid = CAMERA_MODEL_IDS.get(camera_model)
    if mid not in table:
        raise ValueError(f"known intrinsics not supported for camera model {camera_model}")
    return [float(x) for x in table[mid]]


def build_verified_database(
    frames: Sequence[Path],
    db_path: Path,
    matcher: HybridFeatureMatcher,
    pairs: Union[Sequence[Tuple[int, int]], Callable[[List[np.ndarray]], Sequence[Tuple[int, int]]]],
    camera_mode: str = "single",
    camera_model: str = "OPENCV",
    mask_dir: Optional[Path] = None,
    turntable: bool = False,
    min_inliers: int = 15,
    cancel: Optional[CancelToken] = None,
    on_log: Optional[LogFn] = None,
    focal_px: Optional[float] = None,
    principal_px: Optional[Tuple[float, float]] = None,
) -> ViewGraphStats:
    """`focal_px` (pixels at frame resolution) writes known intrinsics with prior_focal_length set."""
    frames = [Path(f) for f in frames]
    if not frames:
        raise ValueError("build_verified_database: no frames given (need at least 2 images)")
    prior: Optional[List[float]] = None
    if focal_px:
        h0, w0 = _read_gray(frames[0]).shape[:2]
        prior = prior_camera_params(camera_model, w0, h0, focal_px, principal_px)
    image_dir = frames[0].parent
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    for stale in (db_path, db_path.with_suffix(".db-shm"), db_path.with_suffix(".db-wal")):
        stale.unlink(missing_ok=True)
    stats = ViewGraphStats(images=len(frames), candidate_pairs=0 if callable(pairs) else len(pairs),
                           matcher=matcher.description,
                           database=str(db_path))
    names = [f.name for f in frames]

    use_pyc = has_pycolmap()
    if use_pyc:
        import pycolmap

        mode = {"single": pycolmap.CameraMode.SINGLE, "per-image": pycolmap.CameraMode.PER_IMAGE}[camera_mode]
        ropts = pycolmap.ImageReaderOptions()
        ropts.camera_model = camera_model
        if prior is not None:
            ropts.camera_params = ",".join(f"{x:.12g}" for x in prior)  # COLMAP marks it as a focal prior
        pycolmap.Database.open(str(db_path)).close()  # creates the COLMAP 4 schema
        pycolmap.import_images(str(db_path), str(image_dir), mode, names, ropts)
        db = pycolmap.Database.open(str(db_path))
        name_to_id = {im.name: im.image_id for im in db.read_all_images()}
    else:
        legacy = LegacySQLiteDatabase(db_path)
        name_to_id = {}
        shared_cid = None
        for f in frames:
            h, w = _read_gray(f).shape[:2]
            fx = 1.2 * max(w, h)
            mid = CAMERA_MODEL_IDS.get(camera_model, 4)
            params = {0: [fx, w / 2, h / 2], 1: [fx, fx, w / 2, h / 2], 2: [fx, w / 2, h / 2, 0.0],
                      3: [fx, w / 2, h / 2, 0.0, 0.0], 4: [fx, fx, w / 2, h / 2, 0, 0, 0, 0],
                      6: [fx, fx, w / 2, h / 2] + [0.0] * 8}.get(mid, [fx, fx, w / 2, h / 2, 0, 0, 0, 0])
            if mid not in (0, 1, 2, 3, 4, 6):
                mid = 4
            if prior is not None:
                params = prior_camera_params(camera_model, w, h, focal_px, principal_px)
            if camera_mode == "single" and shared_cid is not None:
                cid = shared_cid
            else:
                cid = legacy.add_camera(mid, w, h, np.array(params, dtype=np.float64), prior_focal=prior is not None)
                shared_cid = cid
            name_to_id[f.name] = legacy.add_image(f.name, cid)

    kps: List[np.ndarray] = []
    descs: List[np.ndarray] = []
    for f in frames:
        if cancel is not None:
            cancel.check("feature extraction")
        mask = None
        if mask_dir is not None:
            mp = Path(mask_dir) / f"{f.name}.png"
            if mp.is_file():
                mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        pts, desc = matcher.extract(_read_gray(f), mask)
        kps.append(pts)
        descs.append(desc)
        iid = name_to_id[f.name]
        if use_pyc:
            db.write_keypoints(iid, pts.astype(np.float32))
        else:
            legacy.add_keypoints(iid, pts)
    stats.mean_keypoints = float(np.mean([len(k) for k in kps])) if kps else 0.0
    if on_log:
        on_log(f"[FEATURES] {len(frames)} images, mean {stats.mean_keypoints:.0f} keypoints ({matcher.description})")

    if callable(pairs):  # e.g. turntable cross-ring retrieval needs the descriptors first
        pairs = pairs(descs)
        stats.candidate_pairs = len(pairs)
    pair_lines: List[str] = []
    for i, j in pairs:
        if cancel is not None:
            cancel.check("matching")
        m = matcher.match_pair(kps[i], descs[i], kps[j], descs[j])
        if len(m) < max(24, min_inliers):
            continue
        g = verify_two_view_gric_and_segment(kps[i][m[:, 0]], kps[j][m[:, 1]], prefer_foreground=True,
                                             min_flow_px=0.0)
        if len(g.inlier_indices) < min_inliers:
            continue
        keep = m[g.inlier_indices]
        stats.matched_pairs += 1
        stats.parallax_pairs += int(g.valid_3d_parallax)
        stats.turntable_pairs += int(g.is_turntable_foreground)
        a, b = name_to_id[frames[i].name], name_to_id[frames[j].name]
        if use_pyc:
            db.write_matches(a, b, keep.astype(np.uint32))
        else:
            legacy.add_matches(a, b, keep)
            legacy.add_two_view_geometry(a, b, keep, g.F, g.H)
        pair_lines.append(f"{frames[i].name} {frames[j].name}")

    if use_pyc:
        db.close()
        pairs_txt = db_path.with_name("pairs.txt")
        pairs_txt.write_text("\n".join(pair_lines) + "\n", encoding="utf-8")
        tvo = pycolmap.TwoViewGeometryOptions()
        tvo.compute_relative_pose = True
        if turntable:
            tvo.filter_stationary_matches = True
        pycolmap.verify_matches(str(db_path), str(pairs_txt), tvo)
    else:
        legacy.commit_and_close()
    if on_log:
        on_log(f"[GRAPH] {stats.matched_pairs}/{len(pairs)} pairs matched, {stats.parallax_pairs} with GRIC parallax, "
               f"{stats.turntable_pairs} object-vs-static separated")
    return stats


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------

def _largest(recs: dict):
    if not recs:
        return None
    return max(recs.values(), key=lambda r: r.num_reg_images())


def _finalize_pycolmap(rec, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rec.write_binary(str(out_dir))
    return out_dir


def run_sfm_solver(
    algo: str,
    frames_dir: Path,
    db_path: Path,
    work_dir: Path,
    image_names: Sequence[str],
    cancel: Optional[CancelToken] = None,
    on_log: Optional[LogFn] = None,
    adapter_cmd: Optional[str] = None,
    refine_principal_point: bool = False,
    min_model_size: int = 3,
    refine_focal: bool = True,
) -> Path:
    """Run the selected engine; returns a directory holding a COLMAP binary model.
    `refine_focal=False` holds the database focal fixed (known intrinsics); distortion is still refined."""
    sparse_root = Path(work_dir) / "sparse"
    if sparse_root.exists():
        shutil.rmtree(sparse_root)
    sparse_root.mkdir(parents=True)
    best = sparse_root / "best"
    log = on_log or (lambda _m: None)

    if algo in ("glomap", "colmap") and has_pycolmap():
        import pycolmap

        if algo == "colmap":
            opts = pycolmap.IncrementalPipelineOptions()
            opts.ba_refine_principal_point = refine_principal_point
            opts.ba_refine_focal_length = refine_focal
            opts.min_model_size = min_model_size
            token = pycolmap.CancellationToken()
            watcher = _CancelBridge(cancel, token)
            try:
                recs = pycolmap.incremental_mapping(str(db_path), str(frames_dir), str(sparse_root / "raw"),
                                                    options=opts, cancellation_token=token)
            finally:
                watcher.stop()
            if cancel is not None:
                cancel.check("incremental mapping")
        else:
            opts = pycolmap.GlobalPipelineOptions()
            opts.min_model_size = min_model_size
            ba = opts.mapper.bundle_adjustment
            ba.refine_focal_length = refine_focal
            ba.refine_principal_point = refine_principal_point
            opts.mapper.bundle_adjustment = ba  # assign back: pybind may hand out a copy
            recs = pycolmap.global_mapping(str(db_path), str(frames_dir), str(sparse_root / "raw"), options=opts)
        rec = _largest(recs)
        if rec is None or rec.num_reg_images() < 2:
            raise RuntimeError(f"{algo}: no reconstruction (registered images: {0 if rec is None else rec.num_reg_images()})")
        log(f"[SFM] {algo} via pycolmap {pycolmap.__version__}: {rec.num_reg_images()}/{len(image_names)} images, "
            f"{rec.num_points3D()} points, mean reprojection {rec.compute_mean_reprojection_error():.3f}px")
        return _finalize_pycolmap(rec, best)

    if not refine_focal and algo != "colmap":
        log(f"[INTRINSICS] {algo}: the focal prior is in the database, but this engine path cannot be told to "
            "hold it fixed; the rolling-shutter BA keeps the base focal fixed afterwards.")
    if algo == "glomap":
        exe = which("glomap")
        if exe:
            run_preemptible([exe, "mapper", "--database_path", db_path, "--image_path", frames_dir,
                             "--output_path", sparse_root], cancel, on_log=on_log)
        elif which("colmap"):
            run_preemptible([which("colmap"), "global_mapper", "--database_path", db_path, "--image_path", frames_dir,
                             "--output_path", sparse_root], cancel, on_log=on_log)
        else:
            raise FileNotFoundError("glomap: install pycolmap (pip install pycolmap) or put glomap/colmap on PATH")
        return _pick_model_dir(sparse_root)

    if algo == "colmap":
        exe = which("colmap")
        if not exe:
            raise FileNotFoundError("colmap: install pycolmap (pip install pycolmap) or put colmap on PATH")
        run_preemptible([exe, "mapper", "--database_path", db_path, "--image_path", frames_dir,
                         "--output_path", sparse_root, "--Mapper.ba_refine_focal_length", str(int(refine_focal))],
                        cancel, on_log=on_log)
        return _pick_model_dir(sparse_root)

    if algo == "openmvg":
        return _run_openmvg(frames_dir, work_dir, sparse_root, cancel, on_log)
    if algo == "alicevision":
        return _run_alicevision(frames_dir, work_dir, sparse_root, cancel, on_log)
    if algo == "vggt-omega" and not adapter_cmd:
        return _run_vggt(frames_dir, image_names, best, on_log)
    return _run_adapter(algo, frames_dir, sparse_root, adapter_cmd, cancel, on_log)


class _CancelBridge:
    """Forwards a vid2sfm CancelToken into a pycolmap.CancellationToken from a watcher thread."""

    def __init__(self, cancel: Optional[CancelToken], token) -> None:
        import threading

        self._stop = threading.Event()
        self._t = None
        if cancel is None:
            return

        def loop():
            while not self._stop.wait(0.1):
                if cancel.cancelled:
                    token.cancel()
                    return

        self._t = threading.Thread(target=loop, daemon=True)
        self._t.start()

    def stop(self) -> None:
        self._stop.set()


def _pick_model_dir(sparse_root: Path) -> Path:
    cands = [d for d in sparse_root.rglob("images.bin")]
    if not cands:
        cands_txt = [d for d in sparse_root.rglob("images.txt")]
        if cands_txt:
            return convert_text_model(cands_txt[0].parent, sparse_root / "best")
        raise RuntimeError(f"No COLMAP model written under {sparse_root}")
    best = max(cands, key=lambda p: p.stat().st_size)
    return best.parent


def convert_text_model(text_dir: Path, out_dir: Path) -> Path:
    if has_pycolmap():
        import pycolmap

        rec = pycolmap.Reconstruction(str(text_dir))
        out_dir.mkdir(parents=True, exist_ok=True)
        rec.write_binary(str(out_dir))
        return out_dir
    raise RuntimeError("Converting a COLMAP text model needs pycolmap (pip install pycolmap)")


def _run_openmvg(frames_dir, work_dir, sparse_root, cancel, on_log) -> Path:
    m_dir = Path(work_dir) / "openmvg_matches"
    o_dir = Path(work_dir) / "openmvg_out"
    out_txt = sparse_root / "openmvg_colmap"
    for d in (m_dir, o_dir, out_txt):
        d.mkdir(parents=True, exist_ok=True)
    pngs = sorted(Path(frames_dir).glob("*.png"))
    if not pngs:
        raise FileNotFoundError(f"openmvg: no keyframe PNGs in {frames_dir}")
    sample = pngs[0]
    h, w = cv2.imread(str(sample), cv2.IMREAD_UNCHANGED).shape[:2]
    f_px = str(1.2 * max(w, h))
    sfm_json = m_dir / "sfm_data.json"
    steps = [
        ["openMVG_main_SfMInit_ImageListing", "-i", frames_dir, "-o", m_dir, "-f", f_px],
        ["openMVG_main_ComputeFeatures", "-i", sfm_json, "-o", m_dir, "-m", "SIFT", "-p", "HIGH"],
        ["openMVG_main_PairGenerator", "-i", sfm_json, "-o", m_dir / "pairs.bin", "-m", "CONTIGUOUS", "-c", "12"],
        ["openMVG_main_ComputeMatches", "-i", sfm_json, "-p", m_dir / "pairs.bin", "-o", m_dir / "matches.putative.bin"],
        ["openMVG_main_GeometricFilter", "-i", sfm_json, "-m", m_dir / "matches.putative.bin", "-g", "f",
         "-o", m_dir / "matches.f.bin"],
        ["openMVG_main_SfM", "-i", sfm_json, "-m", m_dir, "-M", m_dir / "matches.f.bin", "-o", o_dir, "-s", "GLOBAL"],
        ["openMVG_main_openMVG2Colmap", "-i", o_dir / "sfm_data.bin", "-o", out_txt],
    ]
    for cmd in steps:
        if not which(str(cmd[0])):
            raise FileNotFoundError(f"openmvg: '{cmd[0]}' not on PATH")
        run_preemptible(cmd, cancel, on_log=on_log)
    return _pick_model_dir(sparse_root)


def _run_alicevision(frames_dir, work_dir, sparse_root, cancel, on_log) -> Path:
    av = Path(work_dir) / "alicevision"
    feat, fm = av / "features", av / "featureMatches"
    for d in (av, feat, fm):
        d.mkdir(parents=True, exist_ok=True)
    ini, img_m, sfm = av / "cameraInit.sfm", av / "imageMatches.txt", av / "sfm.abc"
    out = sparse_root / "alicevision_colmap"
    steps = [
        ["aliceVision_cameraInit", "--imageFolder", frames_dir, "--defaultFieldOfView", "45.0", "--output", ini],
        ["aliceVision_featureExtraction", "--input", ini, "--output", feat, "--describerTypes", "sift"],
        ["aliceVision_imageMatching", "--input", ini, "--featuresFolders", feat, "--method", "Sequential",
         "--nbMatches", "15", "--output", img_m],
        ["aliceVision_featureMatching", "--input", ini, "--featuresFolders", feat, "--imagePairsList", img_m,
         "--describerTypes", "sift", "--output", fm],
        ["aliceVision_structureFromMotion", "--input", ini, "--featuresFolders", feat, "--matchesFolders", fm,
         "--output", sfm],
        ["aliceVision_exportColmap", "--input", sfm, "--output", out],
    ]
    for cmd in steps:
        if not which(str(cmd[0])):
            raise FileNotFoundError(f"alicevision: '{cmd[0]}' not on PATH")
        run_preemptible(cmd, cancel, on_log=on_log)
    return _pick_model_dir(sparse_root)


def _run_adapter(algo, frames_dir, sparse_root, adapter_cmd, cancel, on_log) -> Path:
    env_key = f"VID2SFM_ADAPTER_{algo.upper().replace('-', '_')}"
    template = adapter_cmd or os.environ.get(env_key)
    if not template:
        meta = ALGO_CATALOG[algo]
        raise RuntimeError(
            f"'{algo}' ({meta.summary}) has no stable upstream CLI bundled with vid2sfm. Provide an adapter that "
            f"writes a COLMAP model: --adapter-cmd \"<exe> --images {{images}} --out {{output}}\" or set {env_key}.")
    out = sparse_root / "adapter"
    out.mkdir(parents=True, exist_ok=True)
    cmd = split_command_template(template, images=str(frames_dir), output=str(out), python=sys.executable)
    run_preemptible(cmd, cancel, on_log=on_log)
    return _pick_model_dir(sparse_root)


def _run_vggt(frames_dir: Path, image_names: Sequence[str], out_model: Path, on_log) -> Path:
    try:
        import torch  # type: ignore
        from vggt.models.vggt import VGGT  # type: ignore
        from vggt.utils.load_fn import load_and_preprocess_images  # type: ignore
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # type: ignore
    except ImportError as exc:
        raise RuntimeError("vggt-omega needs the `vggt` package (pip install git+https://github.com/facebookresearch/vggt)"
                           f" and torch: {exc}") from exc
    paths = [str(Path(frames_dir) / n) for n in image_names]
    h0, w0 = cv2.imread(paths[0], cv2.IMREAD_UNCHANGED).shape[:2]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    imgs = load_and_preprocess_images(paths).to(dev)
    model = VGGT.from_pretrained("facebook/VGGT-1B-Commercial").to(dev).eval()
    with torch.no_grad():
        preds = model(imgs)
    extr, intr = pose_encoding_to_extri_intri(preds["pose_enc"], imgs.shape[-2:])
    hp, wp = int(imgs.shape[-2]), int(imgs.shape[-1])
    # load_and_preprocess_images (crop mode) resizes width to wp and centre-crops height.
    sx = w0 / float(wp)
    crop_off = max(0.0, (h0 / sx - hp) / 2.0)
    cams, ims, pts3d = {}, {}, {}
    for k, p in enumerate(paths):
        K = intr[0, k].cpu().numpy().astype(np.float64)
        E = extr[0, k].cpu().numpy().astype(np.float64)
        fx, fy, cx, cy = K[0, 0] * sx, K[1, 1] * sx, K[0, 2] * sx, (K[1, 2] + crop_off) * sx
        cams[k + 1] = BinCamera(k + 1, 1, w0, h0, np.array([fx, fy, cx, cy]))
        ims[k + 1] = BinImage(k + 1, rotmat_to_qvec(E[:3, :3]), E[:3, 3].copy(), k + 1, Path(p).name,
                              np.zeros((0, 2)), np.zeros(0, dtype=np.int64))
    wp_map = preds["world_points"][0].cpu().numpy().reshape(-1, 3)
    conf = preds["world_points_conf"][0].cpu().numpy().ravel()
    keep = np.flatnonzero(conf > np.percentile(conf, 75))[::8]
    for pid, idx in enumerate(keep, start=1):
        pts3d[pid] = BinPoint3D(pid, wp_map[idx].astype(np.float64), np.array([180, 180, 180], np.uint8), 0.0,
                                np.zeros(0, np.uint32), np.zeros(0, np.uint32))
    write_colmap_binary_model(out_model, cams, ims, pts3d)
    if on_log:
        on_log(f"[SFM] VGGT: {len(ims)} cameras, {len(pts3d)} confident points (no tracks -> BA skipped)")
    return out_model


def split_shared_cameras(cameras: Dict[int, BinCamera], images: Dict[int, BinImage]) -> int:
    """Give every image its own copy of its camera (enables per-frame focus breathing in BA).
    Returns the number of new cameras created."""
    from collections import Counter

    use = Counter(im.camera_id for im in images.values())
    next_id = max(cameras) + 1 if cameras else 1
    created = 0
    seen = set()
    for im in sorted(images.values(), key=lambda x: x.name):
        cid = im.camera_id
        if use[cid] <= 1:
            continue
        if cid not in seen:
            seen.add(cid)
            continue
        src = cameras[cid]
        cameras[next_id] = BinCamera(next_id, src.model_id, src.width, src.height, src.params.copy())
        im.camera_id = next_id
        next_id += 1
        created += 1
    return created


def model_mean_reprojection(cameras, images, points3D) -> float:
    errs = [p.error for p in points3D.values() if math.isfinite(p.error)]
    return float(np.mean(errs)) if errs else 0.0


__all__ = ["ALGO_CATALOG", "AlgoMeta", "PipelineAborted", "backend_availability", "build_verified_database",
           "license_gate", "read_colmap_binary_model", "run_sfm_solver", "sequential_pairs", "split_shared_cameras"]
