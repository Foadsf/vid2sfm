# SPDX-License-Identifier: Apache-2.0
"""Build a portable monolithic Vid2SfM executable for the current platform with PyInstaller.

    python packaging/build.py

Linux:   release/vid2sfm-<version>-linux-<arch>        (single self-contained ELF executable)
Windows: release/vid2sfm-<version>-windows-<arch>.exe  (single self-contained PE executable)
macOS:   release/vid2sfm-<version>-macos-<arch>.zip    (zipped Vid2SfM.app bundle)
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

SYSTEM_MAP = {"Linux": "linux", "Windows": "windows", "Darwin": "macos"}
ARCH_MAP = {"x86_64": "x86_64", "AMD64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}


def main() -> int:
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

    if system == "macos":
        target = out / f"{name}.zip"
        target.unlink(missing_ok=True)
        subprocess.run(["ditto", "-c", "-k", "--keepParent", str(dist / "Vid2SfM.app"), str(target)], check=True)
        # Test what users actually download: the .app extracted from the published zip.
        unpacked = ROOT / "packaging" / "unzipped"
        shutil.rmtree(unpacked, ignore_errors=True)
        subprocess.run(["ditto", "-x", "-k", str(target), str(unpacked)], check=True)
        exe = unpacked / "Vid2SfM.app" / "Contents" / "MacOS" / "vid2sfm"
    elif system == "windows":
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
