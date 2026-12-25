# SPDX-License-Identifier: Apache-2.0
"""Unified PyInstaller entry point for portable Vid2SfM executables.

- Double-clicking (no arguments) or passing ``studio`` / ``--studio`` opens Vid2SfM Studio.
- Passing any CLI flag or video path runs the vid2sfm CLI.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
from typing import Callable, Optional, Sequence


def dispatch(
    argv: Sequence[str],
    run_cli: Optional[Callable[[Sequence[str]], int]] = None,
    run_studio: Optional[Callable[[Sequence[str]], int]] = None,
) -> int:
    # macOS Finder passes -psn_<id> when launching a .app bundle.
    args = [a for a in argv if not a.startswith("-psn_")]

    def _cli(a: Sequence[str]) -> int:
        if run_cli is not None:
            return run_cli(a)
        from vid2sfm.cli import main as cli_main

        return cli_main(a)

    def _studio(a: Sequence[str]) -> int:
        if run_studio is not None:
            return run_studio(a)
        from vid2sfm.studio import main as studio_main

        return studio_main(list(a))

    if not args:
        if os.environ.get("VID2SFM_NO_GUI"):
            return _cli(["--help"])
        try:
            return _studio([])
        except ImportError as exc:
            print(f"Vid2SfM Studio cannot open: {exc}", file=sys.stderr)
            _cli(["--help"])
            return 1
    if args[0] in ("studio", "--studio"):
        return _studio(args[1:])
    return _cli(args)


def main() -> int:
    multiprocessing.freeze_support()
    return dispatch(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
