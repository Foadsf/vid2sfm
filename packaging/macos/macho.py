# SPDX-License-Identifier: Apache-2.0
"""Read Mach-O files on any system, and cut one processor's part out of a universal file.

The reader follows tools/macpack/macho.py of https://github.com/Foadsf/floss-macos-gui-mwe (MIT).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

MAGIC_64 = b"\xcf\xfa\xed\xfe"
FAT_MAGIC = b"\xca\xfe\xba\xbe"
CPU = {0x01000007: "x86_64", 0x0100000C: "arm64"}

MH_EXECUTE = 2
LC_LOAD_DYLIB, LC_LOAD_WEAK_DYLIB = 0x0C, 0x80000018
LC_REEXPORT, LC_LAZY, LC_UPWARD = 0x8000001F, 0x20, 0x80000023
LC_RPATH, LC_BUILD_VERSION, LC_VERSION_MIN, LC_CODE_SIGNATURE = 0x8000001C, 0x32, 0x24, 0x1D


@dataclass
class Image:
    arch: str
    filetype: int
    needs: List[str] = field(default_factory=list)  # libraries that must be there
    weak: List[str] = field(default_factory=list)  # libraries that may be missing
    rpaths: List[str] = field(default_factory=list)
    minos: Optional[Tuple[int, int]] = None
    signed: bool = False


def _fat_parts(data: bytes) -> List[Tuple[int, int, int]]:
    """(cputype, offset, size) of each part of a universal file."""
    parts = []
    for i in range(struct.unpack_from(">I", data, 4)[0]):
        cputype, _sub, offset, size, _align = struct.unpack_from(">5I", data, 8 + 20 * i)
        parts.append((cputype, offset, size))
    return parts


def is_macho(path: Path) -> bool:
    with open(path, "rb") as f:
        head = f.read(8)
    if head[:4] == MAGIC_64:
        return True
    # 0xCAFEBABE is also a Java class file; there the next word is a version number above 40
    return head[:4] == FAT_MAGIC and len(head) == 8 and 0 < struct.unpack(">I", head[4:])[0] < 20


def parse_thin(data: bytes) -> Image:
    if data[:4] != MAGIC_64:
        raise ValueError("not a 64-bit Mach-O")
    cputype, _sub, filetype, ncmds = struct.unpack_from("<4I", data, 4)
    img = Image(CPU.get(cputype, hex(cputype)), filetype)
    off = 32
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<2I", data, off)
        if cmd in (LC_LOAD_DYLIB, LC_LOAD_WEAK_DYLIB, LC_REEXPORT, LC_LAZY, LC_UPWARD, LC_RPATH):
            start = off + struct.unpack_from("<I", data, off + 8)[0]
            text = data[start:off + size].split(b"\0", 1)[0].decode()
            if cmd == LC_RPATH:
                img.rpaths.append(text)
            else:
                (img.weak if cmd == LC_LOAD_WEAK_DYLIB else img.needs).append(text)
        elif cmd in (LC_BUILD_VERSION, LC_VERSION_MIN):
            v = struct.unpack_from("<I", data, off + (12 if cmd == LC_BUILD_VERSION else 8))[0]
            img.minos = (v >> 16, (v >> 8) & 0xFF)
        elif cmd == LC_CODE_SIGNATURE:
            img.signed = True
        off += size
    return img


def read(path: Path) -> List[Image]:
    data = path.read_bytes()
    if data[:4] == FAT_MAGIC:
        return [parse_thin(data[off:off + size]) for _cpu, off, size in _fat_parts(data)]
    return [parse_thin(data)]


def thin(path: Path, arch: str) -> bool:
    """Replace a universal file by its part for `arch`. Returns False when the file has no such part."""
    data = path.read_bytes()
    if data[:4] != FAT_MAGIC:
        return parse_thin(data).arch == arch
    for cputype, off, size in _fat_parts(data):
        if CPU.get(cputype) == arch:
            path.write_bytes(data[off:off + size])
            return True
    return False
