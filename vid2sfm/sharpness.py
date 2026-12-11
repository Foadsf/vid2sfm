# SPDX-License-Identifier: Apache-2.0
"""
Vendor-agnostic Sobel-Tenengrad sharpness scorer.

One batched kernel, two formats: OpenCL C built by the driver (fp64 accumulation where cl_khr_fp64 exists), or the
hand-written SPIR-V module vid2sfm/kernels/tenengrad_f32.spv on devices that accept IL (Intel NEO, rusticl, clvk,
PoCL...).  vid2sfm.compute decides which device and format; this module never claims an accelerator it did not use.

Dispatch: images below VID2SFM_GPU_MIN_ELEMS pixels run on the CPU.  Otherwise the first batch runs on both the device
and the CPU: the faster one is kept for the rest of the run, and the two results must agree (relative 1e-4), or the
device is dropped.  Device buffers stay allocated across batches.  A vectorised NumPy/OpenCV path computes the
identical quantity without OpenCL.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from .compute import BackendPlan, dispatch_mode, gpu_min_elems, resolve_backend

KERNEL_DIR = Path(__file__).with_name("kernels")
SPIRV_TENENGRAD_F32 = KERNEL_DIR / "tenengrad_f32.spv"
AGREE_RTOL = 1e-4

OPENCL_TENENGRAD_SRC = r"""
#ifdef USE_FP64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double accum_t;
#else
typedef float accum_t;
#endif

/* global size (height - 2, n_images); one work item sums one interior row of one image */
__kernel void tenengrad_rows_batched(__global const float* restrict img,
                                     __global accum_t* restrict row_sums,
                                     const unsigned int width, const unsigned int height)
{
    const unsigned int r = get_global_id(0) + 1;
    const unsigned int b = get_global_id(1);
    if (r >= height - 1) return;
    __global const float* im = img + (size_t)b * width * height;
    accum_t acc = (accum_t)0;
    for (unsigned int c = 1; c < width - 1; ++c) {
        const accum_t a00 = im[(r - 1) * width + (c - 1)], a01 = im[(r - 1) * width + c], a02 = im[(r - 1) * width + (c + 1)];
        const accum_t a10 = im[r * width + (c - 1)],                                       a12 = im[r * width + (c + 1)];
        const accum_t a20 = im[(r + 1) * width + (c - 1)], a21 = im[(r + 1) * width + c], a22 = im[(r + 1) * width + (c + 1)];
        const accum_t gx = (a02 - a00) + (accum_t)2 * (a12 - a10) + (a22 - a20);
        const accum_t gy = (a20 - a00) + (accum_t)2 * (a21 - a01) + (a22 - a02);
        acc += gx * gx + gy * gy;
    }
    row_sums[(size_t)b * (height - 2) + (r - 1)] = acc;
}
"""


def list_opencl_devices() -> List[str]:
    from .compute import probe_devices

    return [f"{d.platform} | {d.name} | {d.kind} | {'fp64' if d.fp64 else 'fp32-only'} | "
            f"{'SPIR-V' if d.spirv_il else 'no SPIR-V'}" for d in probe_devices().opencl]


class HeterogeneousSharpnessScorer:
    """Mean Sobel gradient energy E[gx^2 + gy^2] over the image interior."""

    def __init__(self, prefer_opencl: bool = True, device_hint: Optional[str] = None,
                 spirv_path: Optional[Path] = None, plan: Optional[BackendPlan] = None) -> None:
        self.ctx = None
        self.queue = None
        self.prg = None
        self.use_fp64 = False
        self.kernel_format = "none"
        self._cap = 0
        self._buf_in = self._buf_out = None
        self._decided: Optional[str] = None
        self.stats: Dict[str, object] = {"gpu_images": 0, "cpu_images": 0, "calibration": None, "dropped": ""}
        self.plan = plan if plan is not None else resolve_backend("auto" if prefer_opencl else "cpu", device_hint or "")
        self.device_name = "NumPy/OpenCV CPU (float64)"
        dev = self.plan.opencl_device
        if dev is None:
            return
        try:
            import pyopencl as cl  # type: ignore

            match = [d for p in cl.get_platforms() if p.name.strip() == dev.platform
                     for d in p.get_devices() if d.name.strip() == dev.name]
            if not match:
                raise RuntimeError(f"OpenCL device {dev.name} disappeared")
            self.ctx = cl.Context([match[0]])
            self.queue = cl.CommandQueue(self.ctx)
            fmt = self.plan.kernel_format
            spv = Path(spirv_path) if spirv_path else SPIRV_TENENGRAD_F32
            if spirv_path:
                fmt = "spirv" if dev.spirv_il else "opencl-c"
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # driver build logs are informational
                if fmt == "spirv" and spv.is_file():
                    self.prg = cl.Program(self.ctx, spv.read_bytes()).build()
                    self.use_fp64 = False
                else:
                    fmt = "opencl-c"
                    self.use_fp64 = dev.fp64
                    self.prg = cl.Program(self.ctx, OPENCL_TENENGRAD_SRC).build(
                        options=["-DUSE_FP64"] if self.use_fp64 else [])
            self.kernel_format = fmt
            self._kernel = cl.Kernel(self.prg, "tenengrad_rows_batched")
            self._cl = cl
            self.device_name = (f"OpenCL: {dev.name} ({'SPIR-V' if fmt == 'spirv' else 'OpenCL C'}, "
                                f"{'fp64' if self.use_fp64 else 'fp32'} accumulation)")
        except Exception as exc:  # any driver/ICD problem -> CPU path
            self.ctx = None
            self.prg = None
            self.kernel_format = "none"
            self.device_name = f"NumPy/OpenCV CPU (float64) [OpenCL unavailable: {type(exc).__name__}]"

    @property
    def is_accelerated(self) -> bool:
        return self.ctx is not None and self.prg is not None

    # ------------------------------------------------------------------ device path
    def _gpu(self, stack: np.ndarray) -> np.ndarray:
        cl = self._cl
        n, h, w = stack.shape
        out = np.empty((n, h - 2), dtype=np.float64 if self.use_fp64 else np.float32)
        if stack.nbytes > self._cap or self._buf_out is None or self._buf_out.size < out.nbytes:
            mf = cl.mem_flags
            self._cap = max(stack.nbytes, self._cap)
            self._buf_in = cl.Buffer(self.ctx, mf.READ_ONLY, self._cap)
            self._buf_out = cl.Buffer(self.ctx, mf.WRITE_ONLY, max(out.nbytes, 8 * n * h))
        cl.enqueue_copy(self.queue, self._buf_in, stack, is_blocking=False)
        self._kernel(self.queue, (h - 2, n), None, self._buf_in, self._buf_out, np.uint32(w), np.uint32(h))
        cl.enqueue_copy(self.queue, out, self._buf_out, is_blocking=True)
        return out.sum(axis=1, dtype=np.float64) / float((h - 2) * (w - 2))

    def _gpu_or_cpu(self, stack: np.ndarray) -> np.ndarray:
        """Run one batch on the device, falling back to the CPU (and dropping the device) on any failure."""
        try:
            return self._gpu(stack)
        except Exception as exc:  # driver reset, allocation failure, kernel error mid-run
            self._decided = "cpu"
            self.stats["dropped"] = f"device failed mid-run, fell back to CPU: {type(exc).__name__}: {exc}"
            return np.array([score_numpy(im) for im in stack])

    def _choose(self, stack: np.ndarray) -> Optional[np.ndarray]:
        """Measured dispatch on the first large batch; returns that batch's result."""
        mode = dispatch_mode()
        if mode != "measure":
            self._decided = mode
            self.stats["calibration"] = {"mode": mode}
            return None
        t0 = time.perf_counter()
        cpu = np.array([score_numpy(im) for im in stack])
        t_cpu = time.perf_counter() - t0
        try:
            self._gpu(stack)  # warm-up: first launch includes driver JIT and allocation
        except Exception as exc:
            self._decided = "cpu"
            self.stats["dropped"] = f"device failed during warm-up, fell back to CPU: {type(exc).__name__}: {exc}"
            self.stats["calibration"] = {"mode": "measure", "chosen": "cpu"}
            return cpu
        t0 = time.perf_counter()
        try:
            gpu = self._gpu(stack)
        except Exception as exc:
            self._decided = "cpu"
            self.stats["dropped"] = f"device failed during calibration, fell back to CPU: {type(exc).__name__}: {exc}"
            self.stats["calibration"] = {"mode": "measure", "chosen": "cpu"}
            return cpu
        t_gpu = time.perf_counter() - t0
        rel = float(np.max(np.abs(gpu - cpu) / np.maximum(np.abs(cpu), 1e-30)))
        ok = rel <= AGREE_RTOL
        self._decided = "gpu" if ok and t_gpu < t_cpu else "cpu"
        self.stats["calibration"] = {"cpu_ms": round(1e3 * t_cpu, 3), "gpu_ms": round(1e3 * t_gpu, 3),
                                     "max_rel_diff": rel, "agree": ok, "chosen": self._decided,
                                     "batch": list(stack.shape)}
        if not ok:
            self.stats["dropped"] = f"device result differs from CPU by {rel:.2e} (> {AGREE_RTOL:g})"
        return gpu if self._decided == "gpu" else cpu

    # ------------------------------------------------------------------ public
    def score_batch(self, imgs: Sequence[np.ndarray]) -> List[float]:
        imgs = [np.ascontiguousarray(i, dtype=np.float32) for i in imgs]
        out: List[float] = [0.0] * len(imgs)
        groups: Dict[tuple, List[int]] = {}
        for k, im in enumerate(imgs):
            groups.setdefault(im.shape[:2], []).append(k)
        for (h, w), idx in groups.items():
            if h < 3 or w < 3:
                continue  # no interior pixel exists for a Sobel kernel; score stays 0.0
            if h < 4 or w < 4:
                # A 3xN / Nx3 frame still has a 1-pixel interior; score it on the CPU instead of
                # silently leaving 0.0 (which made keyframe selection tie on the first candidate).
                res = np.array([score_numpy(imgs[k]) for k in idx])
                self.stats["cpu_images"] = int(self.stats["cpu_images"]) + len(idx)  # type: ignore[arg-type]
                for k, v in zip(idx, res):
                    out[k] = float(v)
                continue
            use_gpu = self.is_accelerated and h * w * len(idx) >= gpu_min_elems() and self._decided != "cpu"
            if use_gpu:
                stack = np.stack([imgs[k] for k in idx])
                res = self._choose(stack) if self._decided is None else None
                if res is None:
                    res = self._gpu_or_cpu(stack) if self._decided == "gpu" else np.array(
                        [score_numpy(im) for im in stack])
                if self._decided == "gpu":
                    self.stats["gpu_images"] = int(self.stats["gpu_images"]) + len(idx)  # type: ignore[arg-type]
                else:
                    self.stats["cpu_images"] = int(self.stats["cpu_images"]) + len(idx)  # type: ignore[arg-type]
            else:
                res = np.array([score_numpy(imgs[k]) for k in idx])
                self.stats["cpu_images"] = int(self.stats["cpu_images"]) + len(idx)  # type: ignore[arg-type]
            for k, v in zip(idx, res):
                out[k] = float(v)
        return out

    def score(self, gray_f32: np.ndarray) -> float:
        return self.score_batch([gray_f32])[0]

    def report(self) -> Dict[str, object]:
        return {"device": self.device_name, "kernel_format": self.kernel_format, **self.stats}


def score_numpy(gray_f32: np.ndarray) -> float:
    gx = cv2.Sobel(gray_f32, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f32, cv2.CV_64F, 0, 1, ksize=3)
    inner = gx[1:-1, 1:-1] ** 2 + gy[1:-1, 1:-1] ** 2
    return float(np.mean(inner, dtype=np.float64))


def load_gray_normalized(path: Path) -> np.ndarray:
    """Read an 8- or 16-bit image as float32 luminance in [0, 1]."""
    im = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise RuntimeError(f"Unreadable frame: {path}")
    scale = (1.0 / 65535.0) if im.dtype == np.uint16 else (1.0 / 255.0)
    return im.astype(np.float32) * np.float32(scale)
