# SPDX-License-Identifier: Apache-2.0
"""Compute backends: what a request resolves to, and every device kernel path checked against the CPU reference."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vid2sfm.compute import DeviceTable, OpenCLDevice, choose_kernel_format, probe_devices, resolve_backend
from vid2sfm.sharpness import HeterogeneousSharpnessScorer, score_numpy

NV = OpenCLDevice("NVIDIA CUDA", "NVIDIA RTX A2000 Laptop GPU", "GPU", "OpenCL 3.0 CUDA", fp64=True, spirv_il=False)
IN = OpenCLDevice("Intel(R) OpenCL Graphics", "Intel(R) UHD Graphics", "GPU", "OpenCL 3.0 NEO", fp64=False,
                  spirv_il=True, il_versions="SPIR-V_1.5")
POCL = OpenCLDevice("Portable Computing Language", "cpu-haswell", "CPU", "OpenCL 3.0 PoCL", fp64=True, spirv_il=True)


_REAL_KINDS = probe_devices().opencl  # the probe must classify real devices (pyopencl reports e.g. "ALL | GPU")


def _table(**kw) -> DeviceTable:
    base = dict(opencl=[IN, NV], onnx_providers=["CPUExecutionProvider"], torch_devices=["cpu"], torch_build="2.11+cpu")
    base.update(kw)
    return DeviceTable(**base)


def test_cpu_request_uses_no_accelerator():
    p = resolve_backend("cpu", table=_table())
    assert p.kernels == "cpu" and p.opencl_device is None and p.kernel_format == "none"
    assert p.onnx_providers == ["CPUExecutionProvider"] and p.torch_device == "cpu"


def test_auto_prefers_fp64_gpu_and_hint_overrides():
    assert resolve_backend("auto", table=_table()).opencl_device is NV
    assert resolve_backend("auto", table=_table(opencl=[POCL, IN])).opencl_device is IN  # a GPU beats an fp64 CPU
    assert all(d.kind in ("GPU", "CPU", "ACCELERATOR", "OTHER") for d in _REAL_KINDS)
    p = resolve_backend("auto", "intel", table=_table())
    assert p.opencl_device is IN and p.kernel_format == "spirv"  # IL device without fp64: SPIR-V costs nothing
    assert any("no OpenCL device matches" in n for n in resolve_backend("auto", "amd", table=_table()).notes)


def test_vulkan_spirv_request_says_what_actually_runs():
    p = resolve_backend("vulkan-spirv", table=_table(opencl=[POCL]))
    assert p.kernel_format == "spirv"  # explicitly requested and accepted, even with fp64 available
    p = resolve_backend("vulkan-spirv", table=_table())
    assert p.opencl_device is IN and p.kernel_format == "spirv"  # the SPIR-V-capable GPU wins over the fp64 one
    assert any("no Vulkan compute path" in n for n in p.notes)
    p = resolve_backend("vulkan-spirv", table=_table(opencl=[NV]))
    assert p.kernel_format == "opencl-c" and any("takes no SPIR-V" in n for n in p.notes)


def test_unavailable_accelerators_are_reported_not_pretended():
    p = resolve_backend("cuda", table=_table())
    assert p.onnx_providers == ["CPUExecutionProvider"] and p.torch_device == "cpu"
    assert any("no CUDAExecutionProvider" in n for n in p.notes)
    assert any("no cuda device" in n for n in p.notes)
    assert p.opencl_device is NV  # the vendor named in the request ranks first
    p = resolve_backend("auto", table=_table(opencl=[], opencl_error="ImportError: no pyopencl"))
    assert p.kernels == "cpu" and any("OpenCL unavailable" in n for n in p.notes)


def test_kernel_format_policy(monkeypatch):
    assert choose_kernel_format(IN) == "spirv"
    assert choose_kernel_format(NV) == "opencl-c"
    assert choose_kernel_format(POCL) == "opencl-c"  # fp64 OpenCL C is more precise than the fp32 SPIR-V kernel
    monkeypatch.setenv("VID2SFM_KERNEL_FORMAT", "spirv")
    assert choose_kernel_format(POCL) == "spirv"
    assert choose_kernel_format(NV) == "opencl-c"  # cannot force IL on a device that takes none


# ----------------------------------------------------------------------------- real devices

_REAL = probe_devices()
_CASES = [(d, f) for d in _REAL.opencl for f in (("opencl-c", "spirv") if d.spirv_il else ("opencl-c",))]


@pytest.mark.skipif(not _CASES, reason="no OpenCL device")
@pytest.mark.parametrize("dev,fmt", _CASES, ids=[f"{d.name}-{f}" for d, f in _CASES])
def test_device_kernels_match_cpu_reference(dev, fmt, monkeypatch):
    monkeypatch.setenv("VID2SFM_KERNEL_FORMAT", fmt)
    monkeypatch.setenv("VID2SFM_DISPATCH", "gpu")
    plan = resolve_backend("auto", dev.name, _REAL)
    sc = HeterogeneousSharpnessScorer(plan=plan)
    assert sc.is_accelerated and sc.kernel_format == fmt
    rng = np.random.default_rng(3)
    imgs = [rng.random((241, 377), dtype=np.float32) for _ in range(3)]  # odd sizes: no tiling assumptions
    imgs.append(np.zeros((241, 377), np.float32))
    got = sc.score_batch(imgs)
    ref = [score_numpy(i) for i in imgs]
    tol = 1e-10 if sc.use_fp64 else 1e-5
    np.testing.assert_allclose(got, ref, rtol=tol, atol=1e-12)
    assert sc.stats["gpu_images"] == 4
    again = sc.score_batch(imgs[:2])  # resident buffers reused for a smaller batch
    np.testing.assert_allclose(again, ref[:2], rtol=tol)


@pytest.mark.skipif(not _CASES, reason="no OpenCL device")
def test_small_work_stays_on_cpu_and_measured_dispatch_cross_checks(monkeypatch):
    monkeypatch.setenv("VID2SFM_DISPATCH", "measure")
    sc = HeterogeneousSharpnessScorer(plan=resolve_backend("auto", "", _REAL))
    small = [np.random.default_rng(0).random((64, 64), dtype=np.float32)]
    sc.score_batch(small)
    assert sc.stats["cpu_images"] == 1 and sc.stats["gpu_images"] == 0 and sc.stats["calibration"] is None
    big = [np.random.default_rng(1).random((480, 640), dtype=np.float32) for _ in range(2)]
    sc.score_batch(big)
    cal = sc.stats["calibration"]
    assert cal["agree"] is True and cal["chosen"] in ("gpu", "cpu") and cal["max_rel_diff"] < 1e-4


@pytest.mark.skipif(not _CASES, reason="no OpenCL device")
def test_device_that_disagrees_with_cpu_is_dropped(monkeypatch):
    """Negative control: a corrupted device result must fail the cross-check, not be used."""
    monkeypatch.setenv("VID2SFM_DISPATCH", "measure")
    sc = HeterogeneousSharpnessScorer(plan=resolve_backend("auto", "", _REAL))
    real_gpu = sc._gpu
    monkeypatch.setattr(sc, "_gpu", lambda stack: real_gpu(stack) * 1.01)
    big = [np.random.default_rng(2).random((480, 640), dtype=np.float32) for _ in range(2)]
    got = sc.score_batch(big)
    assert sc.stats["calibration"]["agree"] is False and sc.stats["calibration"]["chosen"] == "cpu"
    assert "differs from CPU" in sc.stats["dropped"]
    np.testing.assert_allclose(got, [score_numpy(i) for i in big], rtol=1e-12)
    sc.score_batch(big)
    assert sc.stats["gpu_images"] == 0


@pytest.mark.skipif(not (shutil.which("spirv-as") and shutil.which("spirv-val")), reason="SPIRV-Tools not installed")
def test_committed_spirv_matches_source_and_validates():
    tool = Path(__file__).resolve().parents[1] / "tools" / "build_kernels.py"
    r = subprocess.run([sys.executable, str(tool), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
