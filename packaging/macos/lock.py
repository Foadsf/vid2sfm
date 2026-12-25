# SPDX-License-Identifier: Apache-2.0
"""Write requirements-<arch>.txt, every wheel pinned by version and SHA-256, from requirements-<arch>.in."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent

for arch, triple in (("arm64", "aarch64"), ("x86_64", "x86_64")):
    cmd = ["uv", "pip", "compile", f"requirements-{arch}.in", "--python-version", "3.12", "--python-platform",
           f"{triple}-apple-darwin", "--only-binary", ":all:", "--generate-hashes", "--no-annotate",
           "--custom-compile-command", "python packaging/macos/lock.py", "-o", f"requirements-{arch}.txt"]
    if arch == "x86_64":
        cmd += ["--no-emit-package", "numpy"]
    subprocess.run(cmd, cwd=HERE, check=True, env=dict(os.environ, MACOSX_DEPLOYMENT_TARGET="15.0"),
                   stdout=subprocess.DEVNULL)
