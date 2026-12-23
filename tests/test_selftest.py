# SPDX-License-Identifier: Apache-2.0
"""Tests for the built-in --selftest command and the portable executable entry dispatcher."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

from vid2sfm.cli import main as cli_main
from vid2sfm.selftest import run_selftest


def _load_entry():
    path = Path(__file__).resolve().parents[1] / "packaging" / "entry.py"
    spec = importlib.util.spec_from_file_location("vid2sfm_packaging_entry", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_selftest_core_and_cli_json(tmp_path):
    out = tmp_path / "selftest.json"
    rc = cli_main(["--selftest", "--json", str(out)])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["ok"] is True
    assert report["spirv_kernel"] is True
    assert report["checks"]["geometry_and_gric"]["ok"] is True
    assert report["checks"]["exports"]["ok"] is True
    assert report["checks"]["exports"]["sim3_step_dimensionless"] is True


def test_selftest_gui_offscreen():
    if importlib.util.find_spec("PySide6") is None or importlib.util.find_spec("OpenGL") is None:
        return
    report = run_selftest(include_gui=True)
    assert report["ok"] is True
    assert report["checks"]["gui"]["ok"] is True
    assert report["checks"]["gui"]["cameras"] == 24


def test_portable_entry_dispatch_routes_gui_and_cli():
    entry = _load_entry()
    seen = []

    def fake_cli(argv):
        seen.append(("cli", list(argv)))
        return 0

    def fake_studio(argv):
        seen.append(("studio", list(argv)))
        return 0

    assert entry.dispatch([], run_cli=fake_cli, run_studio=fake_studio) == 0
    assert entry.dispatch(["-psn_0_12345"], run_cli=fake_cli, run_studio=fake_studio) == 0
    assert entry.dispatch(["studio", "--demo"], run_cli=fake_cli, run_studio=fake_studio) == 0
    assert entry.dispatch(["--studio", "--model", "out"], run_cli=fake_cli, run_studio=fake_studio) == 0
    assert entry.dispatch(["--version"], run_cli=fake_cli, run_studio=fake_studio) == 0
    assert entry.dispatch(["clip.mp4", "-o", "out"], run_cli=fake_cli, run_studio=fake_studio) == 0

    assert seen == [
        ("studio", []),
        ("studio", []),
        ("studio", ["--demo"]),
        ("studio", ["--model", "out"]),
        ("cli", ["--version"]),
        ("cli", ["clip.mp4", "-o", "out"]),
    ]


def test_the_portable_build_leaves_out_nothing_the_program_imports():
    """PySide6.QtCharts was excluded while the Studio imports it, so the portable Studio never opened."""
    root = Path(__file__).resolve().parents[1]
    spec = (root / "packaging" / "vid2sfm.spec").read_text(encoding="utf-8")
    excluded = set(re.findall(r'"(PySide6\.\w+)"', spec.split("excludes = [", 1)[1].split("]", 1)[0]))
    used = {m for p in (root / "vid2sfm").rglob("*.py") for m in re.findall(r"from (PySide6\.\w+) import", p.read_text(encoding="utf-8"))}
    assert excluded and used
    assert not excluded & used
