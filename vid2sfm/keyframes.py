# SPDX-License-Identifier: Apache-2.0
"""
Stage 1: lossless frame ingestion and keyframe selection.

1. ffprobe inspects bit depth; ffmpeg decodes >8-bit streams to 16-bit `rgb48be` PNG and
   8-bit streams to `rgb24` PNG with Lanczos + accurate rounding (no JPEG DCT ringing).
2. Per window of `keyframe_window` decoded frames the sharpest (Sobel-Tenengrad) is kept.
3. Torr GRIC parallax gate: a candidate becomes a keyframe only if, relative to the last
   keyframe, GRIC(F) < GRIC(H) with enough median flow (pure pan/tilt and standstill are
   skipped).  Low-overlap candidates are kept for coverage, and after `max_gap` rejected
   candidates one is force-accepted so the sequence never starves.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import cv2
import numpy as np

from .features import HybridFeatureMatcher
from .gric import verify_two_view_gric_and_segment
from .runtime import CancelToken, run_preemptible, which
from .sharpness import HeterogeneousSharpnessScorer, load_gray_normalized


@dataclass(frozen=True)
class VideoMetadata:
    path: str
    filename: str
    codec: str
    pix_fmt: str
    width: int
    height: int
    fps: float
    duration_sec: float
    is_high_bitdepth: bool


@dataclass(frozen=True)
class KeyframeDiagnostic:
    index: int              # candidate index (all rings, in order)
    filename: str           # keyframe file name if accepted, else source frame name
    image_path: str
    sharpness: float
    delta_gric: float       # GRIC(H) - GRIC(F); > 0 means 3-D parallax
    accepted_3d: bool
    turntable_fg: bool
    ring: int = 0
    source_frame: str = ""
    time_sec: float = 0.0
    flow_px: float = 0.0
    reason: str = ""


_HIGH_BITDEPTH_TAGS = ("10", "12", "14", "16", "p010", "p016")


def probe_video(video: Path) -> VideoMetadata:
    video = Path(video)
    ffprobe = which("ffprobe")
    if ffprobe:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_name,pix_fmt,width,height,r_frame_rate,avg_frame_rate:format=duration",
             "-of", "json", str(video)],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True,
        )
        data = json.loads(proc.stdout or "{}")
        st = (data.get("streams") or [{}])[0]
        fmt = data.get("format", {})
        rate = str(st.get("avg_frame_rate") or st.get("r_frame_rate") or "30/1")
        if rate in ("0/0", ""):
            rate = str(st.get("r_frame_rate", "30/1"))
        num, den = (rate.split("/") + ["1"])[:2]
        fps = float(num) / max(float(den), 1.0)
        pix = str(st.get("pix_fmt", "yuv420p"))
        return VideoMetadata(str(video), video.name, str(st.get("codec_name", "video")).upper(), pix,
                             int(st.get("width", 0)), int(st.get("height", 0)), round(fps, 3),
                             round(float(fmt.get("duration", 0.0) or 0.0), 3),
                             any(t in pix for t in _HIGH_BITDEPTH_TAGS))
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video (no ffprobe, OpenCV failed): {video}")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    cap.release()
    return VideoMetadata(str(video), video.name, "OPENCV", "bgr24", w, h, round(fps, 3),
                         round(n / max(fps, 1e-6), 3), False)


def extract_frames(video: Path, out_dir: Path, fps_cap: float, meta: VideoMetadata,
                   cancel: Optional[CancelToken] = None, on_log: Optional[Callable[[str], None]] = None) -> List[Path]:
    out_dir = Path(out_dir)
    if fps_cap <= 0:
        raise ValueError(f"fps_cap must be positive (got {fps_cap})")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    ffmpeg = which("ffmpeg")
    if ffmpeg:
        pix_out = "rgb48be" if meta.is_high_bitdepth else "rgb24"
        run_preemptible(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(video),
             "-vf", f"fps={fps_cap}", "-sws_flags", "lanczos+accurate_rnd+full_chroma_int",
             "-pix_fmt", pix_out, "-compression_level", "1", str(out_dir / "raw_%06d.png")],
            cancel=cancel, on_log=on_log,
        )
    else:
        cap = cv2.VideoCapture(str(video))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1.0, src_fps / fps_cap)
        k, nxt, idx = 0, 0.0, 1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if k >= nxt:
                cv2.imwrite(str(out_dir / f"raw_{idx:06d}.png"), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                idx += 1
                nxt += step
            k += 1
            if cancel is not None:
                cancel.check("frame decode")
        cap.release()
    frames = sorted(out_dir.glob("raw_*.png"))
    if not frames:
        raise RuntimeError(f"No frames decoded from {video}")
    return frames


def _gray_for_features(path: Path, max_side: int) -> tuple[np.ndarray, float]:
    g = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise RuntimeError(f"Unreadable frame: {path}")
    if g.dtype == np.uint16:
        g = (g >> 8).astype(np.uint8)
    s = max(g.shape) / float(max_side)
    if s > 1.0:
        g = cv2.resize(g, (int(round(g.shape[1] / s)), int(round(g.shape[0] / s))), interpolation=cv2.INTER_AREA)
        return g, s
    return g, 1.0


def select_keyframes(
    rings: Sequence[Sequence[Path]],
    keyframes_dir: Path,
    fps_cap: float,
    window: int,
    scorer: HeterogeneousSharpnessScorer,
    gric_gate: bool = True,
    min_flow_px: float = 2.0,
    max_gap: int = 6,
    gate_max_side: int = 1280,
    cancel: Optional[CancelToken] = None,
    on_diag: Optional[Callable[[KeyframeDiagnostic], None]] = None,
) -> List[KeyframeDiagnostic]:
    """Returns diagnostics for every candidate (accepted ones carry their keyframe filename)."""
    keyframes_dir = Path(keyframes_dir)
    if keyframes_dir.exists():
        shutil.rmtree(keyframes_dir)
    keyframes_dir.mkdir(parents=True)
    matcher = HybridFeatureMatcher("rootsift", max_features=4096)
    multi = len(rings) > 1
    diags: List[KeyframeDiagnostic] = []
    cand_index = 0
    for ring_idx, frames in enumerate(rings):
        prev_feats = None
        n_rejected = 0
        kf_count = 0
        window = max(1, int(window))
        for start in range(0, len(frames), window):
            if cancel is not None:
                cancel.check("keyframe gating")
            batch = frames[start:start + window]
            scores = scorer.score_batch([load_gray_normalized(p) for p in batch])
            best = int(np.argmax(scores))
            src = batch[best]
            src_no = int(src.stem.split("_")[-1])
            t_sec = (src_no - 1) / float(fps_cap)
            gray, s = _gray_for_features(src, gate_max_side)
            pts, desc = matcher.extract(gray)
            accept, d_gric, tt_fg, flow, reason = True, 0.0, False, 0.0, "first keyframe"
            if prev_feats is not None and gric_gate:
                ppts, pdesc = prev_feats
                m = matcher.match_pair(ppts, pdesc, pts, desc)
                if len(m) < 24:
                    reason = f"low overlap ({len(m)} matches) - kept for coverage"
                else:
                    g = verify_two_view_gric_and_segment(ppts[m[:, 0]] * s, pts[m[:, 1]] * s, min_flow_px=min_flow_px)
                    d_gric, tt_fg, flow = g.delta_gric, g.is_turntable_foreground, g.median_flow_px
                    accept, reason = g.valid_3d_parallax, g.reason
                    if not accept and n_rejected + 1 >= max_gap:
                        accept, reason = True, f"forced after {max_gap} rejections ({g.reason})"
            elif prev_feats is not None:
                reason = "GRIC gate disabled"
            if accept:
                name = f"ring{ring_idx + 1}_kf_{kf_count:06d}.png" if multi else f"kf_{kf_count:06d}.png"
                shutil.copy2(src, keyframes_dir / name)
                kf_count += 1
                prev_feats = (pts, desc)
                n_rejected = 0
                img_path = str(keyframes_dir / name)
            else:
                name = src.name
                n_rejected += 1
                img_path = str(src)
            d = KeyframeDiagnostic(cand_index, name, img_path, float(scores[best]), float(d_gric), bool(accept),
                                   bool(tt_fg), ring_idx, src.name, round(t_sec, 4), float(flow), reason)
            diags.append(d)
            if on_diag:
                on_diag(d)
            cand_index += 1
    return diags


def diag_to_dict(d: KeyframeDiagnostic) -> dict:
    return asdict(d)


def diag_from_dict(d: dict) -> KeyframeDiagnostic:
    return KeyframeDiagnostic(**d)
