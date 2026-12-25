# SPDX-License-Identifier: Apache-2.0
"""Start-up module of the macOS app: the launcher runs it, and it hands over to packaging/entry.py."""

from __future__ import annotations

import multiprocessing
import os
import sys


def prepare() -> None:
    # Adapters and multiprocessing start sys.executable with Python's own options, which the launcher does not take.
    python = os.path.join(sys.prefix, "bin", "python3.12")
    sys.executable = sys._base_executable = python  # type: ignore[attr-defined]
    multiprocessing.set_executable(python)
    # The Python inside the app finds its home by itself; another Python started by an adapter must not inherit ours.
    os.environ.pop("PYTHONHOME", None)
    sys.frozen = True  # type: ignore[attr-defined]  # what the self-test reports for a portable program


if __name__ == "__main__":
    prepare()
    from vid2sfm_entry import main

    raise SystemExit(main())
