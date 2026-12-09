# SPDX-License-Identifier: Apache-2.0
"""Assemble vid2sfm/kernels/*.spvasm into SPIR-V binaries and validate them for OpenCL.

The kernels are hand-written SPIR-V assembly, so no OpenCL C -> SPIR-V compiler (clang with the SPIR-V target,
llvm-spirv, clspv) is needed; spirv-as and spirv-val come with the Vulkan SDK or SPIRV-Tools.

usage: python tools/build_kernels.py [--check]   (--check: only verify the committed .spv matches its .spvasm)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

KERNELS = Path(__file__).resolve().parents[1] / "vid2sfm" / "kernels"
ENVS = ("opencl1.2", "opencl2.2")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if a committed .spv differs from its assembled source")
    a = ap.parse_args()
    asm, val = shutil.which("spirv-as"), shutil.which("spirv-val")
    if not asm or not val:
        print("spirv-as / spirv-val not found (install the Vulkan SDK or SPIRV-Tools)", file=sys.stderr)
        return 2
    bad = 0
    for src in sorted(KERNELS.glob("*.spvasm")):
        dst = src.with_suffix(".spv")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / dst.name
            subprocess.run([asm, "--target-env", "spv1.0", str(src), "-o", str(tmp)], check=True)
            for env in ENVS:
                r = subprocess.run([val, "--target-env", env, str(tmp)], capture_output=True, text=True)
                if r.returncode:
                    print(f"{src.name}: spirv-val {env} failed\n{r.stderr}", file=sys.stderr)
                    bad += 1
            if a.check:
                if not dst.is_file() or dst.read_bytes() != tmp.read_bytes():
                    print(f"{dst.name}: out of date with {src.name}", file=sys.stderr)
                    bad += 1
                else:
                    print(f"{dst.name}: up to date, valid for {', '.join(ENVS)}")
            else:
                shutil.copyfile(tmp, dst)
                print(f"{dst.name}: {dst.stat().st_size} bytes, valid for {', '.join(ENVS)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
