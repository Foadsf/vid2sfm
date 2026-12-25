# SPDX-License-Identifier: Apache-2.0
"""Check a Vid2SfM.app on any system, without running it.

    python packaging/macos/check.py Vid2SfM.app arm64

Every Mach-O file must be for the one processor, signed, and not newer than the macOS the app declares. Every
library that the program, Python and its extension modules load, directly or through other libraries, must be
inside the app or be part of macOS. The modules that Vid2SfM needs must be there.
"""

from __future__ import annotations

import os
import plistlib
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, str(Path(__file__).parent))
import macho  # noqa: E402

SYSTEM = ("/usr/lib/", "/System/Library/")
REQUIRED_MODULES = (
    "vid2sfm", "vid2sfm_entry", "vid2sfm_portable", "numpy", "scipy", "cv2", "pycolmap", "OCP", "PySide6/QtCore",
    "PySide6/QtGui", "PySide6/QtWidgets", "PySide6/QtOpenGLWidgets", "PySide6/QtNetwork", "PySide6/QtCharts",
    "OpenGL", "pyopencl", "onnxruntime", "trimesh", "laspy", "lazrs", "plyfile", "meshio", "networkx", "collada",
    "lxml",
)


def binaries(top: Path) -> List[Path]:
    out = []
    for folder, _dirs, files in os.walk(top):
        for name in files:
            p = Path(folder) / name
            # .o and .a files are build leftovers inside some packages; macOS never loads them
            if not p.is_symlink() and not name.endswith((".o", ".a")) and macho.is_macho(p):
                out.append(p)
    return sorted(out)


def _expand(entry: str, loader: Path, executable: Path) -> Optional[Path]:
    for word, folder in (("@loader_path", loader.parent), ("@executable_path", executable.parent)):
        if entry == word or entry.startswith(word + "/"):
            return Path(os.path.normpath(str(folder) + entry[len(word):]))
    return Path(entry) if entry.startswith("/") else None


def resolve(name: str, loader: Path, rpaths: Sequence[Path], executable: Path, top: Path) -> Optional[Path]:
    """The file inside the app that dyld would load for `name`, or None."""
    if name.startswith("@rpath/"):
        candidates = [r / name[len("@rpath/"):] for r in rpaths]
    else:
        direct = _expand(name, loader, executable)
        candidates = [direct] if direct else []
    inside = os.path.realpath(top) + os.sep
    for c in candidates:
        if c.is_file() and os.path.realpath(c).startswith(inside):
            return Path(os.path.realpath(c))
    return None


def closure(roots: Iterable[Path], executables: Sequence[Path], arch: str,
            top: Path) -> Tuple[Set[Path], List[str]]:
    """Follow the libraries of `roots`. Returns the files reached and what could not be found."""
    launcher = executables[0]
    base: List[Path] = []
    for exe in executables:  # the launcher and Python lend their search paths to everything they load
        for img in macho.read(exe):
            base += [p for p in (_expand(r, exe, launcher) for r in img.rpaths) if p]
    seen: Dict[Path, Set[Path]] = {}
    reached: Set[Path] = set()
    problems: List[str] = []
    queue: List[Tuple[Path, Tuple[Path, ...]]] = [(Path(os.path.realpath(r)), tuple(base)) for r in roots]
    while queue:
        path, inherited = queue.pop()
        new = set(inherited) - seen.get(path, set())
        if path in seen and not new:
            continue
        seen.setdefault(path, set()).update(inherited)
        reached.add(path)
        for img in macho.read(path):
            if img.arch != arch:
                continue
            own = [p for p in (_expand(r, path, launcher) for r in img.rpaths) if p]
            rpaths = tuple(dict.fromkeys([*own, *inherited]))
            for name in img.needs + img.weak:
                if name.startswith(SYSTEM):
                    continue
                found = resolve(name, path, rpaths, launcher, top)
                if found:
                    queue.append((found, rpaths))
                elif name not in img.weak:
                    problems.append(f"{os.path.relpath(path, os.path.realpath(top))} does not find {name}")
    return reached, sorted(set(problems))


def roots_of(files: Sequence[Path]) -> List[Path]:
    """What is opened by name at run time: executables, extension modules and plug-ins."""
    return [p for p in files
            if p.suffix == ".so" or "plugins" in p.parts or any(i.filetype == macho.MH_EXECUTE for i in macho.read(p))]


def layout(app: Path) -> Tuple[Path, Path, Path]:
    launcher = app / "Contents" / "MacOS" / "vid2sfm"
    home = app / "Contents" / "Resources" / "python"
    site = home / "lib" / "python3.12" / "site-packages"
    return launcher, home, site


def has_module(site: Path, name: str) -> bool:
    folder, stem = (site / name).parent, (site / name).name
    if (site / name).is_dir():
        return True
    return folder.is_dir() and any(f.name == f"{stem}.py" or (f.name.startswith(f"{stem}.") and f.suffix == ".so")
                                   for f in folder.iterdir())


def check(app: Path, arch: str) -> List[str]:
    launcher, home, site = layout(app)
    problems: List[str] = []
    info = plistlib.loads((app / "Contents" / "Info.plist").read_bytes())
    least = tuple(int(x) for x in info["LSMinimumSystemVersion"].split("."))[:2]
    for need in (launcher, home / "bin" / "python3.12", home / "lib" / "libpython3.12.dylib"):
        if not need.is_file():
            return [f"missing: {need.relative_to(app)}"]
    problems += [f"module missing: {m}" for m in REQUIRED_MODULES if not has_module(site, m)]
    if not (site / "vid2sfm" / "kernels" / "tenengrad_f32.spv").is_file():
        problems.append("missing: the SPIR-V sharpness kernel")
    if not list((site / "PySide6").rglob("libqcocoa.dylib")) and not list(home.rglob("libqcocoa.dylib")):
        problems.append("missing: Qt's cocoa platform plug-in, without which no window opens")

    files = binaries(app)
    for p in files:
        name = p.relative_to(app)
        for img in macho.read(p):
            if img.arch != arch:
                problems.append(f"{name}: has code for {img.arch}")
            if img.minos is None or img.minos > least:
                problems.append(f"{name}: needs macOS {img.minos}, the app declares {least}")
            if not img.signed:
                problems.append(f"{name}: not signed")
    for p in app.rglob("*"):
        if p.is_symlink() and not (p.exists() and os.path.realpath(p).startswith(os.path.realpath(app) + os.sep)):
            problems.append(f"{p.relative_to(app)}: link leaves the app or leads nowhere")
    executables = [launcher, home / "bin" / "python3.12", home / "lib" / "libpython3.12.dylib"]
    reached, missing = closure(roots_of(files) + executables, executables, arch, app)
    problems += missing
    if not problems:
        print(f"ok: {len(files)} signed {arch} Mach-O files, {len(reached)} of them loaded by the program, "
              f"macOS {least[0]}.{least[1]} and newer")
    return problems


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    problems = check(Path(sys.argv[1]), sys.argv[2])
    for p in problems:
        print(f"FAIL {p}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
