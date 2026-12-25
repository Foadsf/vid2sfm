# SPDX-License-Identifier: Apache-2.0
"""What can be checked about macOS without a Mac: the Mac branches of the code with the platform patched, the
lock files, and the check that reads the built app (packaging/macos/check.py) on made-up Mach-O files."""

from __future__ import annotations

import importlib.util
import re
import struct
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MACOS = ROOT / "packaging" / "macos"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


macho = _load(MACOS / "macho.py", "macho")
check = _load(MACOS / "check.py", "vid2sfm_macos_check")
build = _load(MACOS / "build.py", "vid2sfm_macos_build")

ARM64, X86_64 = 0x0100000C, 0x01000007


def _image(cputype: int = ARM64, needs=(), rpaths=(), filetype: int = 6) -> bytes:
    def with_text(cmd: int, head: int, text: str) -> bytes:
        body = text.encode() + b"\0"
        size = (head + len(body) + 7) // 8 * 8
        fixed = struct.pack("<3I", cmd, size, head) + b"\0" * (head - 12)
        return (fixed + body).ljust(size, b"\0")

    commands = [with_text(macho.LC_LOAD_DYLIB, 24, n) for n in needs]
    commands += [with_text(macho.LC_RPATH, 12, r) for r in rpaths]
    commands.append(struct.pack("<6I", macho.LC_BUILD_VERSION, 24, 1, 14 << 16, 15 << 16, 0))
    commands.append(struct.pack("<4I", macho.LC_CODE_SIGNATURE, 16, 0, 0))
    blob = b"".join(commands)
    return macho.MAGIC_64 + struct.pack("<7I", cputype, 0, filetype, len(commands), len(blob), 0, 0) + blob


def test_reader_and_thinning(tmp_path):
    arm, intel = _image(ARM64, needs=["@rpath/a.dylib"], rpaths=["@loader_path/lib"]), _image(X86_64)
    fat = struct.pack(">2I", 0xCAFEBABE, 2)
    fat += struct.pack(">5I", X86_64, 3, 4096, len(intel), 12) + struct.pack(">5I", ARM64, 0, 8192, len(arm), 12)
    path = tmp_path / "universal.so"
    path.write_bytes(fat.ljust(4096, b"\0") + intel.ljust(4096, b"\0") + arm)
    assert [i.arch for i in macho.read(path)] == ["x86_64", "arm64"]
    assert macho.thin(path, "arm64") and path.read_bytes() == arm
    (img,) = macho.read(path)
    assert img.needs == ["@rpath/a.dylib"] and img.rpaths == ["@loader_path/lib"]
    assert img.minos == (14, 0) and img.signed
    assert not macho.thin(path, "x86_64")


def test_missing_library_is_found(tmp_path):
    """The fault of the Intel build of 23 December 2026: QtCharts was there, the library it loads was not."""
    launcher = tmp_path / "vid2sfm"
    launcher.write_bytes(_image(filetype=macho.MH_EXECUTE))
    module = tmp_path / "PySide6" / "QtCharts.so"
    module.parent.mkdir()
    module.write_bytes(_image(needs=["@rpath/libQt6Charts.6.dylib", "/usr/lib/libSystem.B.dylib"],
                              rpaths=["@loader_path/../lib"]))
    _reached, problems = check.closure([module], [launcher], "arm64", tmp_path)
    assert problems == ["PySide6/QtCharts.so does not find @rpath/libQt6Charts.6.dylib".replace("/", check.os.sep, 1)]

    lib = tmp_path / "lib" / "libQt6Charts.6.dylib"
    lib.parent.mkdir()
    lib.write_bytes(_image(needs=["@rpath/libQt6Core.6.dylib"]))  # found through the search path of its loader
    (lib.parent / "libQt6Core.6.dylib").write_bytes(_image())
    reached, problems = check.closure([module], [launcher], "arm64", tmp_path)
    assert not problems and len(reached) == 3


@pytest.mark.parametrize("name", ["/opt/homebrew/lib/libomp.dylib", "/usr/local/lib/libxerces-c-3.2.dylib"])
def test_library_of_the_build_machine_is_refused(tmp_path, name):
    launcher = tmp_path / "vid2sfm"
    launcher.write_bytes(_image(needs=[name], filetype=macho.MH_EXECUTE))
    assert check.closure([launcher], [launcher], "arm64", tmp_path)[1]


def test_the_mac_build_leaves_out_nothing_the_program_imports():
    used = {m for p in (ROOT / "vid2sfm").rglob("*.py")
            for m in re.findall(r"from PySide6\.Qt(\w+) import", p.read_text(encoding="utf-8"))}
    assert used and not used & set(build.QT_UNUSED)


def _names(path: Path) -> set:
    found = re.findall(r"^([A-Za-z0-9_.\[\]-]+)\s*[>=]=", path.read_text(encoding="utf-8"), re.M)
    return {re.sub(r"\[.*\]", "", n).lower().replace("_", "-") for n in found}


@pytest.mark.parametrize("arch", ["arm64", "x86_64"])
def test_lock_files_cover_the_project(arch):
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    block = project.split("\ndependencies = [", 1)[1].split("\n]", 1)[0]
    extras = "".join(re.findall(r"^(?:gui|opencl|onnx|step) = \[(.*)\]", project, re.M))
    wanted = {m.lower() for m in re.findall(r'"([A-Za-z0-9_-]+)', block + extras)}
    if arch == "arm64":
        wanted = wanted - {"pyside6"} | {"pyside6-essentials", "pyside6-addons"}
    else:  # from conda-forge, and pye57 has no Intel wheel
        wanted -= {"numpy", "pycolmap", "pyside6", "pye57"}
    assert wanted <= _names(MACOS / f"requirements-{arch}.in")
    assert wanted <= _names(MACOS / f"requirements-{arch}.txt")
    locked = (MACOS / f"requirements-{arch}.txt").read_text(encoding="utf-8")
    assert locked.count("--hash=sha256:") >= len(_names(MACOS / f"requirements-{arch}.txt"))


def test_finder_launch_argument_is_dropped(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    entry = _load(ROOT / "packaging" / "entry.py", "vid2sfm_entry_darwin")
    seen = []
    assert entry.dispatch(["-psn_0_1"], run_studio=lambda a: seen.append(list(a)) or 0) == 0
    assert seen == [[]]


def test_apple_gpu_is_preferred_for_torch(monkeypatch):
    from vid2sfm import compute

    torch = types.SimpleNamespace(
        __version__="0", cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)))
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "torch", torch)
    table = compute.probe_devices()
    assert table.torch_devices == ["mps", "cpu"]
    assert compute.resolve_backend("auto", "", table).torch_device == "mps"


def test_start_up_module_of_the_app(monkeypatch):
    portable = _load(MACOS / "vid2sfm_portable.py", "vid2sfm_portable")
    set_to = []
    monkeypatch.setattr(portable.multiprocessing, "set_executable", set_to.append)
    monkeypatch.setattr(sys, "executable", sys.executable)
    monkeypatch.setattr(sys, "_base_executable", getattr(sys, "_base_executable", ""), raising=False)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setenv("PYTHONHOME", "inside-the-app")
    portable.prepare()
    assert sys.executable.endswith("python3.12") and set_to == [sys.executable]
    assert "PYTHONHOME" not in portable.os.environ and sys.frozen
