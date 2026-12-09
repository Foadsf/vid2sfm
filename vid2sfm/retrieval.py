# SPDX-License-Identifier: Apache-2.0
"""Global image descriptors for choosing which keyframe pairs to match (loop closure, turntable cross-ring pairs).

Two signatures:

rootsift   the mean RootSIFT descriptor of a frame (free, no model; the previous default)
avit       pooled features of an Active Vision Transformer (Fry, Kim et al., arXiv 2611.39952; code MIT,
           github.com/nmjfry/active-vision-transformers).  aViT reads a frame through a few foveated glimpses into a
           32 x 32 feature canvas that predicts the full-frame features of its ViT backbone, at a fraction of the cost.
           Default checkpoint: avit_dinov2_vitb14_reg_512.pt (Apache-2.0 weights) from huggingface.co/Small-ML/aViT.

Checkpoints are loaded with torch.load(weights_only=True), so no pickled code from the file runs.  The VGGT-Omega
encoder checkpoints are non-commercial and need --allow-noncommercial-weights; the DINOv3 and C-RADIO ones carry
their vendors' custom licences, which are recorded in the manifest.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

RETRIEVAL_METHODS = ("auto", "none", "rootsift", "avit")
AVIT_DEFAULT_CHECKPOINT = "avit_dinov2_vitb14_reg_512.pt"
AVIT_HF_REPO = "Small-ML/aViT"
# (substring of the checkpoint name, licence of the weights, commercial use allowed)
AVIT_WEIGHT_LICENCES: Tuple[Tuple[str, str, bool], ...] = (
    ("vggt_omega", "FAIR Noncommercial Research License", False),
    ("dinov2", "Apache-2.0", True),
    ("ibot", "Apache-2.0", True),
    ("dinov3", "DINOv3 License (Meta, custom)", True),
    ("cradio", "NVIDIA Open Model License (custom)", True),
)

LogFn = Callable[[str], None]


def model_dir() -> Path:
    env = os.environ.get("VID2SFM_MODEL_DIR")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "vid2sfm" / "models"


def avit_weight_licence(name: str) -> Tuple[str, bool]:
    low = name.lower()
    for key, spdx, commercial in AVIT_WEIGHT_LICENCES:
        if key in low:
            return spdx, commercial
    return "unknown (check the model card)", False


def resolve_avit_checkpoint(spec: str = "", allow_noncommercial: bool = False) -> Path:
    """A path, or a file name in model_dir() (default: the Apache-2.0 DINOv2 checkpoint)."""
    p = Path(spec) if spec else model_dir() / AVIT_DEFAULT_CHECKPOINT
    if not p.is_file() and spec and not Path(spec).is_absolute():
        p = model_dir() / spec
    if not p.is_file():
        raise FileNotFoundError(
            f"aViT checkpoint not found: {p}. Download it once, e.g. "
            f"huggingface-cli download {AVIT_HF_REPO} {p.name} --local-dir \"{model_dir()}\" "
            f"(or https://huggingface.co/{AVIT_HF_REPO}/resolve/main/{p.name}), or pass --avit-checkpoint PATH.")
    spdx, commercial = avit_weight_licence(p.name)
    if not commercial and not allow_noncommercial:
        raise PermissionError(f"{p.name}: weights licensed '{spdx}'; pass --allow-noncommercial-weights to use them")
    return p


# --------------------------------------------------------------------------- descriptors

def rootsift_global(local_descs: Sequence[np.ndarray]) -> np.ndarray:
    return np.array([np.asarray(d, np.float64).mean(axis=0) if len(d) else np.zeros(128) for d in local_descs])


def square_tiles(width: int, height: int) -> List[Tuple[int, int, int, int]]:
    """Square crops (x0, y0, x1, y1) covering the whole frame: aViT scenes are square, and a centre crop would drop
    the sides of a 16:9 frame (or the top and bottom of a portrait one)."""
    s = min(width, height)
    n = max(1, math.ceil(max(width, height) / s - 1e-6))
    offs = np.linspace(0, max(width, height) - s, n).round().astype(int) if n > 1 else [(max(width, height) - s) // 2]
    return [(int(o), 0, int(o) + s, s) if width >= height else (0, int(o), s, int(o) + s) for o in offs]


def fixation_grid(scene_px: int, glimpses: int) -> List[Tuple[float, float]]:
    """Fixations spread over the square scene: 1 = centre, 4 = quarter points, 9 = a 3 x 3 grid."""
    k = max(1, int(round(math.sqrt(glimpses))))
    if k == 1:
        return [(scene_px / 2.0, scene_px / 2.0)]
    c = [(i + 0.5) / k * scene_px for i in range(k)]
    return [(x, y) for y in c for x in c]


class AvitDescriber:
    """Mean-pooled aViT canvas features per frame (average over square tiles)."""

    def __init__(self, checkpoint: Path, device: str = "auto", glimpses: int = 4) -> None:
        import torch  # type: ignore
        from avit.inference import Model  # type: ignore

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        ck = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        self.model = Model(ck, device=device)
        self.device = device
        self.glimpses = glimpses
        self.checkpoint = Path(checkpoint)
        self.licence, _ = avit_weight_licence(self.checkpoint.name)

    def describe(self, image_paths: Sequence[Path], log: Optional[LogFn] = None) -> np.ndarray:
        import torch  # type: ignore
        from PIL import Image  # type: ignore
        import avit  # type: ignore

        out_rows = []
        for path in image_paths:
            im = Image.open(path).convert("RGB")
            tiles = [avit.scene_from_image(im.crop(box), self.model.frame) for box in square_tiles(*im.size)]
            scenes = torch.stack(tiles)
            fix = np.broadcast_to(np.array(fixation_grid(int(scenes.shape[-1]), self.glimpses)),
                                  (len(tiles), self.glimpses if self.glimpses in (1, 4, 9) else
                                   len(fixation_grid(int(scenes.shape[-1]), self.glimpses)), 2)).copy()
            with torch.inference_mode():
                feats = self.model.run(scenes, fixations=fix, return_canvas=False)["features"][:, -1]
            out_rows.append(feats.float().mean(dim=(1, 2)).mean(dim=0).cpu().numpy().astype(np.float64))
        if log:
            log(f"[RETRIEVAL] aViT {self.checkpoint.name} ({self.licence}) on {self.device}: {len(out_rows)} frames, "
                f"{self.glimpses} glimpses per tile")
        return np.array(out_rows)


def normalise(G: np.ndarray) -> np.ndarray:
    """Centre on the collection mean (removes what every frame of the video shares), then L2-normalise."""
    G = np.asarray(G, np.float64)
    G = G - G.mean(axis=0, keepdims=True)
    n = np.linalg.norm(G, axis=1, keepdims=True)
    return G / np.where(n < 1e-12, 1.0, n)


def retrieval_pairs(G: np.ndarray, topk: int, skip_window: int) -> List[Tuple[int, int]]:
    """Top-k most similar frames per frame, ignoring frames within `skip_window` (those are matched sequentially)."""
    Gn = normalise(G)
    n = len(Gn)
    sim = Gn @ Gn.T
    idx = np.arange(n)
    sim[np.abs(idx[:, None] - idx[None, :]) <= skip_window] = -np.inf
    pairs = set()
    for i in range(n):
        cand = np.where(np.isfinite(sim[i]))[0]
        if not len(cand):
            continue
        for j in cand[np.argsort(-sim[i, cand])[:topk]]:
            pairs.add((min(i, int(j)), max(i, int(j))))
    return sorted(pairs)


def global_descriptors(method: str, frames: Sequence[Path], local_descs: Sequence[np.ndarray],
                       checkpoint: str = "", allow_noncommercial: bool = False, glimpses: int = 4,
                       log: Optional[LogFn] = None, device: str = "auto") -> Tuple[np.ndarray, Dict[str, object]]:
    if method == "avit":
        ck = resolve_avit_checkpoint(checkpoint, allow_noncommercial)
        d = AvitDescriber(ck, device=device, glimpses=glimpses)
        return d.describe(frames, log), {"method": "avit", "checkpoint": ck.name, "weights_licence": d.licence,
                                         "code_licence": "MIT", "glimpses": glimpses, "device": d.device}
    return rootsift_global(local_descs), {"method": "rootsift"}
