# SPDX-License-Identifier: Apache-2.0
"""Cancellation, preemptible subprocess execution and content-addressed stage checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import threading
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence


class PipelineAborted(RuntimeError):
    """Raised when the user cancels; intermediate stage checkpoints remain valid."""


class CancelToken:
    def __init__(self) -> None:
        self._ev = threading.Event()

    def cancel(self) -> None:
        self._ev.set()

    @property
    def cancelled(self) -> bool:
        return self._ev.is_set()

    def __call__(self) -> bool:
        return self._ev.is_set()

    def check(self, where: str = "") -> None:
        if self._ev.is_set():
            raise PipelineAborted(f"Cancelled{(' during ' + where) if where else ''}.")


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except OSError:
        pass
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        if os.name != "nt":
            try:  # the direct child is already dead or ignoring SIGTERM; kill the whole group
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                pass
        proc.kill()


def run_preemptible(
    cmd: Sequence[object],
    cancel: Optional[Callable[[], bool]] = None,
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    on_log: Optional[Callable[[str], None]] = None,
) -> str:
    """Run an external tool without blocking cancellation; the whole process tree is
    terminated within ~100 ms of `cancel()` turning true.  Returns stdout."""
    str_cmd = [str(c) for c in cmd]
    if on_log:
        on_log("[EXEC] " + " ".join(str_cmd))
    kwargs: Dict[str, object] = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
    else:
        kwargs["start_new_session"] = True
    merged = os.environ.copy()
    if env:
        merged.update(env)
    proc = subprocess.Popen(str_cmd, cwd=str(cwd) if cwd else None, env=merged, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace", **kwargs)  # type: ignore[arg-type]
    while True:
        try:
            out, err = proc.communicate(timeout=0.1)
            break
        except subprocess.TimeoutExpired:
            if cancel is not None and cancel():
                _kill_tree(proc)
                raise PipelineAborted(f"Aborted child process: {str_cmd[0]}")
    if proc.returncode != 0:
        tail = "\n".join((err or "").strip().splitlines()[-25:])
        raise RuntimeError(f"Exit {proc.returncode}: {' '.join(str_cmd)}\n{tail}")
    return out or ""


def split_command_template(template: str, **subs: str) -> list:
    """Split a user command template and fill {placeholders}.  On Windows shlex runs in non-POSIX mode (so
    backslashes in paths survive) but then keeps the quotes around quoted tokens; strip them."""
    posix = os.name != "nt"
    parts = shlex.split(template, posix=posix)
    if not posix:
        parts = [p[1:-1] if len(p) >= 2 and p[0] == p[-1] and p[0] in "\"'" else p for p in parts]
    out = []
    for p in parts:
        try:
            out.append(p.format(**subs))
        except (KeyError, ValueError, IndexError) as exc:
            raise ValueError(
                f"invalid command template token {p!r}: {exc}; only these placeholders are known: "
                f"{', '.join(sorted(subs))} — write a literal '{{' or '}}' as '{{{{' or '}}}}'") from exc
    return out


def which(*names: str) -> Optional[str]:
    for n in names:
        p = shutil.which(n)
        if p:
            return p
    return None


def stable_hash(payload: object, n: int = 16) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:n]


def file_sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class DAGCheckpoint:
    """Content-addressed stage cache: `<dag_dir>/<stage>_<sha256(config)[:16]>.done.json`."""

    def __init__(self, dag_dir: Path) -> None:
        self.dag_dir = Path(dag_dir)
        self.dag_dir.mkdir(parents=True, exist_ok=True)

    def marker(self, name: str, payload: object) -> Path:
        return self.dag_dir / f"{name}_{stable_hash(payload)}.done.json"

    def is_cached(self, name: str, payload: object) -> bool:
        return self.marker(name, payload).is_file()

    def run_stage(self, name: str, payload: object, fn: Callable[[], Dict[str, object]]) -> Dict[str, object]:
        marker = self.marker(name, payload)
        if marker.is_file():
            try:
                cached = json.loads(marker.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                cached = None
            if isinstance(cached, dict):
                return cached
            # A truncated / corrupt marker (killed run, disk error), invalid UTF-8, or JSON that is
            # not the stage-result object must not brick the pipeline: drop it and recompute.
            marker.unlink(missing_ok=True)
        result = fn()
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        tmp.replace(marker)
        return result
