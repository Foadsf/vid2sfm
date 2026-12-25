# SPDX-License-Identifier: Apache-2.0
"""Build a portable monolithic Vid2SfM executable for Linux or Windows, on the system it is for, with PyInstaller.

    python packaging/build.py

Linux:   release/vid2sfm-<version>-linux-<arch>        (single self-contained ELF executable)
Windows: release/vid2sfm-<version>-windows-<arch>.exe  (single self-contained PE executable)

The macOS disk images are built on Linux by packaging/macos/build.py, not by this script.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vid2sfm import __version__  # noqa: E402

SYSTEM_MAP = {"Linux": "linux", "Windows": "windows"}
ARCH_MAP = {"x86_64": "x86_64", "AMD64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}


def main() -> int:
    if platform.system() not in SYSTEM_MAP:
        raise SystemExit("on macOS there is nothing to build here: see packaging/macos/build.py (runs on Linux)")
    system = SYSTEM_MAP[platform.system()]
    arch = ARCH_MAP.get(platform.machine(), platform.machine().lower())
    name = f"vid2sfm-{__version__}-{system}-{arch}"

    subprocess.run(
        [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "vid2sfm.spec"],
        check=True,
        cwd=ROOT / "packaging",
    )

    dist = ROOT / "packaging" / "dist"
    out = ROOT / "release"
    out.mkdir(exist_ok=True)

    if system == "windows":
        target = out / f"{name}.exe"
        shutil.copy2(dist / "vid2sfm.exe", target)
        exe = target
    else:
        target = out / name
        shutil.copy2(dist / "vid2sfm", target)
        target.chmod(0o755)
        exe = target

    print(f"built {target} ({target.stat().st_size / 1e6:.1f} MB)")
    print(f"EXE={exe.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
