# SPDX-License-Identifier: Apache-2.0
# PyInstaller spec for portable, vendor-agnostic Vid2SfM executables (used by packaging/build.py).
# -*- mode: python -*-

import importlib.util
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent
sys.path.insert(0, str(ROOT))
from vid2sfm import __version__  # noqa: E402

datas = [(str(ROOT / "vid2sfm" / "kernels"), "vid2sfm/kernels")]
binaries = []
hidden = [
    "vid2sfm.cli",
    "vid2sfm.studio",
    "vid2sfm.selftest",
    "vid2sfm.turntable",
    "vid2sfm.completion",
    "vid2sfm.grog3d",
    "vid2sfm.gaussiandit",
    "vid2sfm.sdfleap",
    "vid2sfm.retrieval",
    "vid2sfm.dense",
    "vid2sfm.mesh",
    "vid2sfm.viewmodel",
]


def _keep_submodule(mod: str) -> bool:
    if ".tests" in mod or ".testing" in mod or mod.endswith((".test", ".tests")):
        return False
    return not mod.startswith(("OpenGL.Tk", "OpenGL.raw.GLES", "onnxruntime.quantization"))


def _collect_pkg(name: str, full: bool = True) -> None:
    if importlib.util.find_spec(name) is None:
        return
    if full:
        d, b, h = collect_all(name, filter_submodules=_keep_submodule)
        datas.extend(d)
        binaries.extend(b)
        hidden.extend(h)
    else:
        datas.extend(collect_data_files(name, excludes=["**/tests/**", "**/test/**"]))
        hidden.extend(collect_submodules(name, filter=_keep_submodule))


for _pkg in ("pycolmap", "OCP", "pye57", "lazrs", "onnxruntime", "pyopencl", "cv2"):
    _collect_pkg(_pkg, full=True)

for _pkg in ("OpenGL", "laspy", "trimesh", "meshio", "collada", "lxml", "plyfile"):
    _collect_pkg(_pkg, full=False)
hidden.append("networkx")

excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "matplotlib",
    "tkinter",
    "IPython",
    "pytest",
    "mypy",
    "ruff",
    "PyQt5",
    "PyQt6",
    "vtk",
    "pyvista",
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DExtras",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DRender",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtLocation",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtPositioning",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuick3D",
    "PySide6.QtQuickWidgets",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtSql",
    "PySide6.QtSvg",
    "PySide6.QtSvgWidgets",
    "PySide6.QtTest",
    "PySide6.QtTextToSpeech",
    "PySide6.QtWebChannel",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebSockets",
]

a = Analysis(
    ["entry.py"],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    excludes=excludes,
)

conda_prefix = os.environ.get("CONDA_PREFIX")
if conda_prefix:
    conda_lib = Path(conda_prefix) / "lib"
    if conda_lib.is_dir():
        # In conda-forge builds (linux-arm64, macos-x86_64), prefer the environment's own
        # top-level shared libraries over older host copies (e.g. OpenSSL 3.2+ vs Ubuntu's 3.0).
        rebound = []
        for dest, src, kind in a.binaries:
            if "/" not in dest and "\\" not in dest and (conda_lib / dest).is_file():
                rebound.append((dest, str((conda_lib / dest).resolve()), kind))
            else:
                rebound.append((dest, src, kind))
        a.binaries = rebound

if sys.platform.startswith("linux"):
    # Never bundle host graphics, OpenCL, Vulkan, CUDA, X11, Wayland, audio, or system-bus drivers:
    # they must always bind to the user's own hardware and desktop.
    LINUX_SYSTEM = (
        "libGL.so", "libGLX.so", "libGLdispatch.so", "libOpenGL.so", "libEGL.so", "libGLESv2.so", "libgbm.so",
        "libOpenCL.so", "libvulkan.so", "libcuda.so", "libcudart.so", "libnvidia-",
        "libdrm.so", "libX11.so", "libX11-xcb.so", "libxcb.so", "libxcb-glx.so", "libxcb-dri2.so", "libxcb-dri3.so",
        "libxcb-present.so", "libxcb-sync.so", "libxshmfence.so", "libXext.so", "libXau.so", "libXdmcp.so",
        "libdbus-1.so", "libasound.so", "libwayland-", "libsystemd.so", "libudev.so",
    )
    if not conda_prefix:
        # Non-conda builds (Ubuntu 22.04 + PyPI wheels) also exclude host font/glib/C++ runtimes
        # (AppImage excludelist) so an older build-host libstdc++ never shadows the user's Mesa LLVM.
        # Conda-forge builds (linux-arm64) ship a newer, self-consistent runtime stack required by
        # pycolmap's transitive C++ deps (e.g. libonnxruntime, libpangoft2), so those stay bundled.
        LINUX_SYSTEM = LINUX_SYSTEM + (
            "libfontconfig.so", "libfreetype.so", "libexpat.so",
            "libglib-2.0.so", "libgobject-2.0.so", "libgio-2.0.so", "libgmodule-2.0.so", "libgthread-2.0.so",
            "libpcre.so", "libpcre2-8.so", "libuuid.so",
            "libstdc++.so", "libgcc_s.so", "libz.so", "libzstd.so",
        )
    a.binaries = [b for b in a.binaries if not Path(b[0]).name.startswith(LINUX_SYSTEM)]
elif sys.platform == "win32":
    # Never bundle GPU vendor or OS graphics/compute drivers on Windows.
    WIN_SYSTEM = frozenset({
        "opencl.dll", "vulkan-1.dll", "opengl32.dll", "glu32.dll", "d3d12.dll", "nvcuda.dll", "nvapi64.dll",
    })
    a.binaries = [b for b in a.binaries if Path(b[0]).name.lower() not in WIN_SYSTEM]

pyz = PYZ(a.pure)
if sys.platform == "darwin":
    exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="vid2sfm", console=False)
    coll = COLLECT(exe, a.binaries, a.datas, name="vid2sfm")
    app = BUNDLE(
        coll,
        name="Vid2SfM.app",
        bundle_identifier="org.vid2sfm.Vid2SfM",
        info_plist={
            "CFBundleShortVersionString": __version__,
            "CFBundleVersion": __version__,
            "NSHighResolutionCapable": True,
        },
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        [],
        name="vid2sfm",
        console=True,
        hide_console="hide-early" if sys.platform == "win32" else None,
    )
