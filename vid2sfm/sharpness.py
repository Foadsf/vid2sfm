# SPDX-License-Identifier: Apache-2.0
"""
Vendor-agnostic Sobel-Tenengrad sharpness scorer.

Runs one OpenCL 1.2 C kernel (or a user-supplied SPIR-V module via clCreateProgramWithIL)
on any OpenCL device: PoCL (CPU), Intel NEO, AMD ROCm, NVIDIA, Mesa rusticl, ARM Mali,
clvk (Vulkan).  cl_khr_fp64 is probed per device so GPUs without double precision fall back
to float accumulation instead of failing.  Without OpenCL a vectorised NumPy/OpenCV path
computes the identical quantity.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

OPENCL_TENENGRAD_SRC = r"""
#ifdef USE_FP64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double accum_t;
#else
typedef float accum_t;
#endif

__kernel void tenengrad_rows(__global const float* restrict img,
                             __global accum_t* restrict row_sums,
                             const int width, const int height)
{
    const int r = get_global_id(0) + 1;
    if (r >= height - 1) return;
    accum_t acc = (accum_t)0;
    for (int c = 1; c < width - 1; ++c) {
        const accum_t a00 = img[(r - 1) * width + (c - 1)], a01 = img[(r - 1) * width + c], a02 = img[(r - 1) * width + (c + 1)];
        const accum_t a10 = img[r * width + (c - 1)],                                         a12 = img[r * width + (c + 1)];
        const accum_t a20 = img[(r + 1) * width + (c - 1)], a21 = img[(r + 1) * width + c], a22 = img[(r + 1) * width + (c + 1)];
        const accum_t gx = (a02 - a00) + (accum_t)2 * (a12 - a10) + (a22 - a20);
        const accum_t gy = (a20 - a00) + (accum_t)2 * (a21 - a01) + (a22 - a02);
        acc += gx * gx + gy * gy;
    }
    row_sums[r - 1] = acc;
}
"""


def list_opencl_devices() -> List[str]:
    try:
        import pyopencl as cl  # type: ignore
    except Exception:
        return []
    out = []
    try:
        for p in cl.get_platforms():
            for d in p.get_devices():
                fp64 = "fp64" if "cl_khr_fp64" in d.extensions else "fp32-only"
                out.append(f"{p.name.strip()} | {d.name.strip()} | {cl.device_type.to_string(d.type)} | {fp64}")
    except Exception:
        return out
    return out


class HeterogeneousSharpnessScorer:
    """Mean Sobel gradient energy E[gx^2 + gy^2] over the image interior."""

    def __init__(self, prefer_opencl: bool = True, device_hint: Optional[str] = None,
                 spirv_path: Optional[Path] = None) -> None:
        self.ctx = None
        self.queue = None
        self.prg = None
        self.use_fp64 = False
        self.device_name = "NumPy/OpenCV CPU (float64)"
        if not prefer_opencl or os.environ.get("VID2SFM_DISABLE_OPENCL") == "1":
            return
        try:
            import pyopencl as cl  # type: ignore

            devices = [d for p in cl.get_platforms() for d in p.get_devices()]
            if not devices:
                return
            if device_hint:
                hinted = [d for d in devices if device_hint.lower() in d.name.lower()
                          or device_hint.lower() in d.platform.name.lower()]
                devices = hinted or devices

            def rank(d: object) -> tuple:
                is_gpu = bool(d.type & cl.device_type.GPU)  # type: ignore[attr-defined]
                fp64 = "cl_khr_fp64" in d.extensions  # type: ignore[attr-defined]
                return (is_gpu and fp64, is_gpu, fp64)

            dev = sorted(devices, key=rank, reverse=True)[0]
            self.ctx = cl.Context([dev])
            self.queue = cl.CommandQueue(self.ctx)
            self.use_fp64 = "cl_khr_fp64" in dev.extensions
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # driver build logs are informational
                if spirv_path and Path(spirv_path).is_file():
                    self.prg = cl.Program(self.ctx, Path(spirv_path).read_bytes()).build()
                else:
                    opts = ["-DUSE_FP64"] if self.use_fp64 else []
                    self.prg = cl.Program(self.ctx, OPENCL_TENENGRAD_SRC).build(options=opts)
            self._kernel = cl.Kernel(self.prg, "tenengrad_rows")
            self._cl = cl
            self.device_name = f"OpenCL: {dev.name.strip()} ({'fp64' if self.use_fp64 else 'fp32'} accumulation)"
        except Exception as exc:  # any driver/ICD problem -> CPU path
            self.ctx = None
            self.prg = None
            self.device_name = f"NumPy/OpenCV CPU (float64) [OpenCL unavailable: {type(exc).__name__}]"

    @property
    def is_accelerated(self) -> bool:
        return self.ctx is not None and self.prg is not None

    def score(self, gray_f32: np.ndarray) -> float:
        img = np.ascontiguousarray(gray_f32, dtype=np.float32)
        h, w = img.shape[:2]
        if h < 4 or w < 4:
            return 0.0
        if self.is_accelerated:
            cl = self._cl
            mf = cl.mem_flags
            out = np.zeros(h - 2, dtype=np.float64 if self.use_fp64 else np.float32)
            buf_in = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=img)
            buf_out = cl.Buffer(self.ctx, mf.WRITE_ONLY, out.nbytes)
            self._kernel(self.queue, (h - 2,), None, buf_in, buf_out, np.int32(w), np.int32(h))
            cl.enqueue_copy(self.queue, out, buf_out)
            self.queue.finish()
            return float(np.sum(out, dtype=np.float64) / float((h - 2) * (w - 2)))
        return score_numpy(img)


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
