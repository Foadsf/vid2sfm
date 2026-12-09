# SPDX-License-Identifier: Apache-2.0
"""One honest table of the compute devices vid2sfm can use, and what a --compute-backend request resolves to.

vid2sfm reaches accelerators through three stacks:

kernels    its own OpenCL kernels (keyframe sharpness): OpenCL C built by the driver, or a pre-assembled SPIR-V
           module (vid2sfm/kernels/*.spv) on devices that accept IL (cl_khr_il_program / OpenCL >= 2.1)
onnx       ONNX Runtime execution providers, for ONNX feature matchers
torch      PyTorch devices, for aViT retrieval and VGGT

There is no Vulkan compute path.  "vulkan-spirv" is kept as a request name for compatibility: it asks for the SPIR-V
kernel format and ONNX Runtime's WebGPU provider (Dawn runs on Vulkan, D3D12 or Metal).  Whatever was requested,
resolve_backend() reports what will actually run and why, and the pipeline writes that into the manifest.

Offload policy (after the Octave AOT design's runtime tiers): work below VID2SFM_GPU_MIN_ELEMS elements (default
65,536) stays on the CPU, and above it the kernel scorer measures the device against the CPU on the first batch and
keeps the faster one (VID2SFM_DISPATCH=gpu|cpu|measure overrides).
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

COMPUTE_BACKENDS = ("auto", "opencl", "vulkan-spirv", "webgpu", "rocm", "openvino", "directml", "cuda", "cpu")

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
TORCH_ORDER: Dict[str, List[str]] = {
    "auto": ["cuda", "xpu", "mps", "cpu"], "cuda": ["cuda", "cpu"], "rocm": ["cuda", "cpu"],  # ROCm torch = "cuda"
    "openvino": ["xpu", "cpu"], "opencl": ["xpu", "cpu"], "directml": ["cpu"], "webgpu": ["cpu"],
    "vulkan-spirv": ["cpu"], "cpu": ["cpu"],
}
VENDOR_FOR_REQUEST = {"cuda": "nvidia", "rocm": "amd", "openvino": "intel"}


def gpu_min_elems() -> int:
    try:
        return max(0, int(os.environ.get("VID2SFM_GPU_MIN_ELEMS", "65536")))
    except ValueError:
        return 65536


def dispatch_mode() -> str:
    m = os.environ.get("VID2SFM_DISPATCH", "measure").strip().lower()
    return m if m in ("measure", "gpu", "cpu") else "measure"


@dataclass
class OpenCLDevice:
    platform: str
    name: str
    kind: str          # GPU | CPU | ACCELERATOR
    version: str
    fp64: bool
    spirv_il: bool     # accepts clCreateProgramWithIL (SPIR-V)
    il_versions: str = ""


@dataclass
class DeviceTable:
    opencl: List[OpenCLDevice] = field(default_factory=list)
    opencl_error: str = ""
    onnx_providers: List[str] = field(default_factory=list)
    onnx_error: str = ""
    torch_devices: List[str] = field(default_factory=list)
    torch_build: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def probe_devices() -> DeviceTable:
    t = DeviceTable()
    try:
        import pyopencl as cl  # type: ignore

        for p in cl.get_platforms():
            for d in p.get_devices():
                ex = d.extensions
                il = str(getattr(d, "il_version", "") or "").strip()
                kind = ("GPU" if d.type & cl.device_type.GPU else "ACCELERATOR"
                        if d.type & cl.device_type.ACCELERATOR else "CPU" if d.type & cl.device_type.CPU else "OTHER")
                t.opencl.append(OpenCLDevice(p.name.strip(), d.name.strip(), kind,
                                             d.version.strip(), "cl_khr_fp64" in ex,
                                             ("cl_khr_il_program" in ex) or bool(il), il))
    except Exception as exc:  # noqa: BLE001 - no pyopencl / no ICD
        t.opencl_error = f"{type(exc).__name__}: {exc}"[:200]
    try:
        import onnxruntime as ort  # type: ignore

        t.onnx_providers = list(ort.get_available_providers())
    except Exception as exc:  # noqa: BLE001
        t.onnx_error = f"{type(exc).__name__}"
    try:
        import torch  # type: ignore

        t.torch_build = str(torch.__version__)
        devs = ["cpu"]
        if torch.cuda.is_available():
            devs.insert(0, "cuda")
        if getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
            devs.insert(0, "xpu")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            devs.insert(0, "mps")
        t.torch_devices = devs
    except Exception:  # noqa: BLE001
        t.torch_devices = []
    return t


@dataclass
class BackendPlan:
    requested: str
    kernels: str                 # "opencl" or "cpu"
    opencl_device: Optional[OpenCLDevice]
    kernel_format: str           # "opencl-c" | "spirv" | "none"
    onnx_providers: List[str]
    torch_device: str
    notes: List[str] = field(default_factory=list)

    def summary(self) -> str:
        k = (f"OpenCL {self.opencl_device.name} ({self.kernel_format}, "
             f"{'fp64' if self.opencl_device.fp64 else 'fp32'})" if self.opencl_device else "CPU (NumPy/OpenCV)")
        return (f"kernels: {k}; ONNX Runtime: {', '.join(self.onnx_providers) or 'not installed'}; "
                f"torch: {self.torch_device or 'not installed'}")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["summary"] = self.summary()
        return d


def _rank(d: OpenCLDevice, vendor: str = "", want_spirv: bool = False) -> tuple:
    return (bool(vendor) and vendor in (d.platform + d.name).lower(), want_spirv and d.spirv_il,
            d.kind == "GPU" and d.fp64, d.kind == "GPU", d.fp64)


def choose_kernel_format(dev: OpenCLDevice, request: str = "") -> str:
    """SPIR-V where the device accepts IL and it costs no precision (no fp64 there, or explicitly requested);
    otherwise OpenCL C (built by the driver, fp64 accumulation where available)."""
    forced = os.environ.get("VID2SFM_KERNEL_FORMAT", "").strip().lower()
    if forced in ("spirv", "opencl-c"):
        return forced if (forced == "opencl-c" or dev.spirv_il) else "opencl-c"
    if dev.spirv_il and (request == "vulkan-spirv" or not dev.fp64):
        return "spirv"
    return "opencl-c"


def resolve_backend(requested: str = "auto", opencl_hint: str = "", table: Optional[DeviceTable] = None
                    ) -> BackendPlan:
    req = requested if requested in COMPUTE_BACKENDS else "auto"
    t = table if table is not None else probe_devices()
    notes: List[str] = []
    if requested not in COMPUTE_BACKENDS:
        notes.append(f"unknown backend '{requested}', using auto")

    dev: Optional[OpenCLDevice] = None
    if req != "cpu" and os.environ.get("VID2SFM_DISABLE_OPENCL") != "1":
        cands = list(t.opencl)
        if opencl_hint:
            hinted = [d for d in cands if opencl_hint.lower() in (d.name + " " + d.platform).lower()]
            if not hinted:
                notes.append(f"no OpenCL device matches '{opencl_hint}'")
            cands = hinted or cands
        if cands:
            dev = sorted(cands, key=lambda d: _rank(d, VENDOR_FOR_REQUEST.get(req, ""), req == "vulkan-spirv"),
                         reverse=True)[0]
        elif t.opencl_error:
            notes.append(f"OpenCL unavailable ({t.opencl_error.split(':')[0]}): kernels on CPU")
        else:
            notes.append("no OpenCL device: kernels on CPU")
    fmt = choose_kernel_format(dev, req) if dev else "none"
    if req == "vulkan-spirv":
        notes.append("vid2sfm has no Vulkan compute path: kernels run on OpenCL "
                     + ("as SPIR-V" if fmt == "spirv" else "as OpenCL C (device takes no SPIR-V)")
                     + "; ONNX models use the WebGPU provider if installed")

    desired = ORT_PROVIDER_ORDER[req]
    onnx = [p for p in desired if p in t.onnx_providers] or (["CPUExecutionProvider"] if t.onnx_providers else [])
    if t.onnx_providers and req not in ("auto", "cpu") and onnx == ["CPUExecutionProvider"] and desired[0] != onnx[0]:
        notes.append(f"ONNX Runtime has no {desired[0]} here (installed: {', '.join(t.onnx_providers)}): ONNX on CPU")

    torch_dev = next((d for d in TORCH_ORDER[req] if d in t.torch_devices), "")
    if t.torch_devices and req not in ("auto", "cpu") and torch_dev == "cpu" and TORCH_ORDER[req][0] != "cpu":
        notes.append(f"torch {t.torch_build} has no {TORCH_ORDER[req][0]} device: torch on CPU")
    return BackendPlan(req, "opencl" if dev else "cpu", dev, fmt, onnx, torch_dev, notes)


def format_table(t: DeviceTable) -> str:
    lines = ["OpenCL devices:" if t.opencl else
             f"OpenCL devices: none ({t.opencl_error or 'pip install pyopencl + a vendor/PoCL ICD'})"]
    for d in t.opencl:
        lines.append(f"  {d.platform} | {d.name} | {d.kind} | {d.version} | {'fp64' if d.fp64 else 'fp32 only'} | "
                     f"SPIR-V input: {d.il_versions.split()[0] + '+' if d.il_versions else ('yes' if d.spirv_il else 'no')}")
    lines.append("ONNX Runtime providers: " + (", ".join(t.onnx_providers) or f"not installed {t.onnx_error}"))
    lines.append("torch devices: " + (", ".join(t.torch_devices) + f" (torch {t.torch_build})" if t.torch_devices
                                       else "not installed"))
    lines.append("Vulkan compute: not used by vid2sfm (see --compute-backend help)")
    return "\n".join(lines)
