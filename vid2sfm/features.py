# SPDX-License-Identifier: Apache-2.0
"""
Feature extraction and matching.

* RootSIFT (Arandjelovic & Zisserman 2012) on OpenCV SIFT with mutual-nearest-neighbour +
  Lowe ratio matching (zero neural licence entanglement; default).
* ONNX Runtime matcher with explicitly bound, vendor-neutral execution providers
  (WebGPU / MIGraphX / ROCm / OpenVINO / DirectML / CoreML / CUDA / CPU).  Expects a
  LightGlue-style matcher graph with inputs (kpts0, kpts1, desc0, desc1); pair it with the
  descriptor it was trained for (e.g. LightGlue SIFT weights for 128-D SIFT descriptors).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ORT_PROVIDER_ORDER: Dict[str, List[str]] = {
    "auto": ["WebGpuExecutionProvider", "MIGraphXExecutionProvider", "ROCMExecutionProvider",
             "OpenVINOExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider",
             "CUDAExecutionProvider", "CPUExecutionProvider"],
    "webgpu": ["WebGpuExecutionProvider", "CPUExecutionProvider"],
    "vulkan-spirv": ["WebGpuExecutionProvider", "CPUExecutionProvider"],
    "rocm": ["MIGraphXExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider"],
    "openvino": ["OpenVINOExecutionProvider", "CPUExecutionProvider"],
    "directml": ["DmlExecutionProvider", "CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "opencl": ["OpenVINOExecutionProvider", "CPUExecutionProvider"],
    "cpu": ["CPUExecutionProvider"],
}


def create_vendor_neutral_ort_session(onnx_path: Path, backend: str = "auto"):
    import onnxruntime as ort  # type: ignore

    avail = set(ort.get_available_providers())
    desired = ORT_PROVIDER_ORDER.get(backend, ORT_PROVIDER_ORDER["auto"])
    providers = [ep for ep in desired if ep in avail] or ["CPUExecutionProvider"]
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)


def to_u8(gray: np.ndarray) -> np.ndarray:
    if gray.dtype == np.uint16:
        return (gray >> 8).astype(np.uint8)
    if gray.dtype != np.uint8:
        return np.clip(gray, 0, 255).astype(np.uint8)
    return gray


class HybridFeatureMatcher:
    def __init__(self, mode: str = "rootsift", onnx_model: Optional[Path] = None, backend: str = "auto",
                 max_features: int = 8192, ratio: float = 0.80) -> None:
        self.mode = mode
        self.ratio = ratio
        self.ort_sess = None
        self.providers: List[str] = []
        if mode == "onnx-lightglue":
            if not onnx_model or not Path(onnx_model).is_file():
                raise FileNotFoundError("--matcher onnx-lightglue needs --onnx-matcher-path to a LightGlue ONNX graph")
            self.ort_sess = create_vendor_neutral_ort_session(Path(onnx_model), backend)
            self.providers = list(self.ort_sess.get_providers())
            self._inputs = [i.name for i in self.ort_sess.get_inputs()]
        self.sift = cv2.SIFT_create(nfeatures=max_features, contrastThreshold=0.02, edgeThreshold=10, sigma=1.6)

    @property
    def description(self) -> str:
        if self.ort_sess is not None:
            return f"RootSIFT + ONNX LightGlue on {self.providers[0]}"
        return "RootSIFT + mutual-NN ratio test"

    def extract(self, img_gray: np.ndarray, mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        u8 = to_u8(img_gray)
        m = None
        if mask is not None:
            m = (mask > 0).astype(np.uint8) * 255
            if m.shape != u8.shape:
                m = cv2.resize(m, (u8.shape[1], u8.shape[0]), interpolation=cv2.INTER_NEAREST)
        kps, desc = self.sift.detectAndCompute(u8, m)
        if not kps or desc is None:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 128), dtype=np.float32)
        pts = np.array([kp.pt for kp in kps], dtype=np.float32)
        d = desc.astype(np.float32)
        d /= np.sum(d, axis=1, keepdims=True) + 1e-7
        return pts, np.sqrt(d)

    def match_pair(self, pts1: np.ndarray, desc1: np.ndarray, pts2: np.ndarray, desc2: np.ndarray) -> np.ndarray:
        if len(pts1) < 16 or len(pts2) < 16:
            return np.zeros((0, 2), dtype=np.uint32)
        if self.ort_sess is not None:
            return self._match_onnx(pts1, desc1, pts2, desc2)
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        fwd = bf.knnMatch(desc1, desc2, k=2)
        bwd = bf.knnMatch(desc2, desc1, k=1)
        back = np.full(len(desc2), -1, dtype=np.int64)
        for m in bwd:
            if m:
                back[m[0].queryIdx] = m[0].trainIdx
        out = [(m[0].queryIdx, m[0].trainIdx) for m in fwd
               if len(m) == 2 and m[0].distance < self.ratio * m[1].distance and back[m[0].trainIdx] == m[0].queryIdx]
        return np.array(out, dtype=np.uint32).reshape(-1, 2)

    def _match_onnx(self, pts1, desc1, pts2, desc2) -> np.ndarray:
        feeds = {}
        for name in self._inputs:
            key = name.lower()
            if "kpts0" in key or "keypoints0" in key:
                feeds[name] = pts1[None].astype(np.float32)
            elif "kpts1" in key or "keypoints1" in key:
                feeds[name] = pts2[None].astype(np.float32)
            elif "desc0" in key or "descriptors0" in key:
                feeds[name] = desc1[None].astype(np.float32)
            elif "desc1" in key or "descriptors1" in key:
                feeds[name] = desc2[None].astype(np.float32)
        if len(feeds) != len(self._inputs):
            raise RuntimeError(f"Unsupported ONNX matcher signature {self._inputs}; expected kpts0/kpts1/desc0/desc1")
        outs = self.ort_sess.run(None, feeds)
        m = np.asarray(outs[0])
        if m.ndim == 3:
            m = m[0]
        if m.ndim == 2 and m.shape[1] == 3:  # (batch, idx0, idx1)
            m = m[:, 1:]
        if m.ndim == 1:  # matches0: idx1 per kpt0, -1 = unmatched
            i0 = np.flatnonzero(m >= 0)
            m = np.column_stack([i0, m[i0]])
        m = m[(m[:, 0] >= 0) & (m[:, 1] >= 0)]
        return m.astype(np.uint32)
