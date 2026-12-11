# SPDX-License-Identifier: Apache-2.0
"""Build a portable monolithic Vid2SfM executable for the current platform with PyInstaller.

    python packaging/build.py

Linux:   release/vid2sfm-<version>-linux-<arch>        (single self-contained ELF executable)
Windows: release/vid2sfm-<version>-windows-<arch>.exe  (single self-contained PE executable)
macOS:   release/vid2sfm-<version>-macos-<arch>.dmg    (disk image containing Vid2SfM.app)
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vid2sfm import __version__  # noqa: E402

SYSTEM_MAP = {"Linux": "linux", "Windows": "windows", "Darwin": "macos"}
ARCH_MAP = {"x86_64": "x86_64", "AMD64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}


def _package_macos_dmg(app_bundle: Path, target: Path) -> Path:
    """Wrap Vid2SfM.app + /Applications symlink in a compressed UDZO .dmg, then unpack to test."""
    target.unlink(missing_ok=True)
    staging = ROOT / "packaging" / "dmg_root"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    subprocess.run(["ditto", str(app_bundle), str(staging / "Vid2SfM.app")], check=True)
    (staging / "Applications").symlink_to("/Applications")

    # Retry hdiutil create briefly: macOS Spotlight can transiently hold the temp image busy on CI.
    cmd = [
        "hdiutil",
        "create",
        "-volname",
        "Vid2SfM",
        "-srcfolder",
        str(staging),
        "-ov",
        "-format",
        "UDZO",
        str(target),
    ]
    for attempt in range(1, 6):
        try:
            subprocess.run(cmd, check=True)
            break
        except subprocess.CalledProcessError:
            if attempt == 5:
                raise
            time.sleep(5)

    # Test what users actually download: mount the .dmg read-only, copy Vid2SfM.app out, detach.
    mnt = ROOT / "packaging" / "dmg_mnt"
    unpacked = ROOT / "packaging" / "unpacked"
    shutil.rmtree(mnt, ignore_errors=True)
    shutil.rmtree(unpacked, ignore_errors=True)
    mnt.mkdir(parents=True)
    unpacked.mkdir(parents=True)
    subprocess.run(
        ["hdiutil", "attach", "-nobrowse", "-noautoopen", "-readonly", "-mountpoint", str(mnt), str(target)],
        check=True,
    )
    try:
        subprocess.run(["ditto", str(mnt / "Vid2SfM.app"), str(unpacked / "Vid2SfM.app")], check=True)
    finally:
        detach = subprocess.run(["hdiutil", "detach", str(mnt)], check=False)
        if detach.returncode != 0:
            subprocess.run(["hdiutil", "detach", str(mnt), "-force"], check=False)

    return unpacked / "Vid2SfM.app" / "Contents" / "MacOS" / "vid2sfm"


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
        target = out / f"{name}.dmg"
        exe = _package_macos_dmg(dist / "Vid2SfM.app", target)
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
