# SPDX-License-Identifier: Apache-2.0
"""End-to-end: render a ground-truth video, run the CLI, compare poses/structure with the truth.
Slow (minutes); run with `pytest -m slow`."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.slow
pytest.importorskip("pycolmap")


def _run(args, timeout):
    r = subprocess.run([sys.executable, *args], cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-3000:])
    return r


def test_orbit_video_end_to_end(tmp_path):
    _run(["tools/make_synthetic_video.py", str(tmp_path / "orbit"), "--seconds", "5"], 900)
    out = tmp_path / "orbit_3d"
    _run(["-m", "vid2sfm", str(tmp_path / "orbit.mp4"), "-o", str(out), "--mesh-formats", "step,glb,ply,stl",
          "--pc-formats", "ply,laz,e57"], 1800)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert not {k: v for k, v in manifest["skipped"].items() if not k.endswith("note")}, manifest["skipped"]

    sys.path.insert(0, str(ROOT / "tools"))
    from evaluate_against_gt import evaluate

    ev = evaluate(out, tmp_path / "orbit_gt.json", model_subdir="sparse")
    assert ev["registered"] >= 0.9 * ev["keyframes"], ev
    assert ev["rot_err_deg_median"] < 1.0, ev
    assert ev["ate_rmse_pct_of_extent"] < 2.0, ev
    assert ev["point_surface_err_median"] < 0.05, ev

    from step_probe import step_stats

    st = step_stats(str(out / "meshes" / "model.step"))
    assert st["ok"] and st["triangles"] == manifest["surface"]["triangles"], st


def test_turntable_known_focal_resolves_critical_motion(tmp_path):
    """Single-ring turntable, no mat: self-calibration is ambiguous (warned); --focal-px fixes shape."""
    _run(["tools/make_synthetic_video.py", str(tmp_path / "tt"), "--turntable", "--seconds", "8"], 900)
    gt = json.loads((tmp_path / "tt_gt.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(ROOT / "tools"))
    from evaluate_against_gt import evaluate

    out_auto, out_known = tmp_path / "auto", tmp_path / "known"
    _run(["-m", "vid2sfm", str(tmp_path / "tt.mp4"), "-o", str(out_auto), "--turntable", "--mesh-formats", "ply",
          "--pc-formats", "ply"], 1800)
    m = json.loads((out_auto / "manifest.json").read_text(encoding="utf-8"))
    assert m["frame"]["focal_observability"].startswith("ambiguous")

    _run(["-m", "vid2sfm", str(tmp_path / "tt.mp4"), "-o", str(out_known), "--turntable", "--mesh-formats", "ply",
          "--pc-formats", "ply", "--focal-px", str(gt["K"][0][0])], 1800)
    m = json.loads((out_known / "manifest.json").read_text(encoding="utf-8"))
    assert m["frame"]["focal_observability"].startswith("fixed")
    ev = evaluate(out_known, tmp_path / "tt_gt.json", model_subdir="sparse")
    assert ev["registered"] >= 0.9 * ev["keyframes"], ev
    assert ev["focal_err_pct_median"] < 0.01, ev
    assert ev["rot_err_deg_median"] < 0.5, ev
    assert ev["point_surface_err_median"] < 0.01, ev
