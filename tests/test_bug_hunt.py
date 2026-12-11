# SPDX-License-Identifier: Apache-2.0
"""Regression tests for bugs found by code inspection (B1-B18).

Each test uses a tiny input — no video, COLMAP binary, GPU or network needed — and asserts the
fixed behaviour.  Most fail on the pre-fix code (hangs, crashes, or silently wrong output); the
B11 provenance test also guards a regression introduced by the first version of that fix.
"""
import importlib.util
import json
import math
import os
import signal
import struct
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import vid2sfm.export as export_module
import vid2sfm.pipeline as pipeline_module
import vid2sfm.turntable as turntable_module
from vid2sfm.cli import build_cli, config_from_args
from vid2sfm.colmap_io import (BinCamera, BinImage, BinPoint3D, read_colmap_binary_model,
                               write_colmap_binary_model)
from vid2sfm.completion import CONFLICT, FREE, GENERATED, UNKNOWN, ObservationVolume, label_provenance
from vid2sfm.export import _export_step_native, export_mesh_suite, export_step, gaussian_ply_to_splat
from vid2sfm.geometry import qvec_to_rotmat
from vid2sfm.grog3d import build_command, initial_scale
from vid2sfm.keyframes import KeyframeDiagnostic, VideoMetadata, diag_to_dict
from vid2sfm.mesh import reconstruct_nonconvex_alpha_mesh
from vid2sfm.pipeline import PipelineCallbacks, PipelineConfig, run_pipeline
from vid2sfm.runtime import DAGCheckpoint, _kill_tree, split_command_template
from vid2sfm.sdfleap import _alpha_for, surface_agreement
from vid2sfm.sfm import _run_openmvg, build_verified_database, sequential_pairs
from vid2sfm.sharpness import HeterogeneousSharpnessScorer, score_numpy
from vid2sfm.turntable import generate_turntable_masks


def _cfg(*argv):
    return config_from_args(build_cli().parse_args(["clip.mp4", *argv]))


def test_b1_sequential_pairs_rejects_nonpositive_window():
    assert sequential_pairs(10, 1)
    with pytest.raises(ValueError):
        sequential_pairs(10, 0)
    with pytest.raises(ValueError):
        sequential_pairs(10, -1)


def test_b2_cli_rejects_nonpositive_numerics():
    for argv in (["--fps-cap", "0"], ["--fps-cap", "-2"], ["--match-window", "0"],
                 ["--ba-iterations", "0"], ["--max-features", "0"], ["--poisson-depth", "0"]):
        with pytest.raises(ValueError):
            _cfg(*argv)
    assert _cfg("--fps-cap", "6").fps_cap == 6.0


def _tiny_model(tmp_path):
    d = tmp_path / "model"
    cams = {1: BinCamera(1, 1, 100, 100, np.array([90., 90., 50., 50.]))}
    ims = {1: BinImage(1, np.array([1., 0., 0., 0.]), np.zeros(3), 1, "a.png",
                       np.zeros((0, 2)), np.zeros(0, dtype=np.int64))}
    write_colmap_binary_model(d, cams, ims, {})
    return d, cams, ims


def test_b3_reader_rejects_truncated_model_and_unknown_model_id(tmp_path):
    d, cams, ims = _tiny_model(tmp_path)
    raw = (d / "cameras.bin").read_bytes()
    (d / "cameras.bin").write_bytes(raw[:10])
    with pytest.raises(ValueError, match="truncated"):
        read_colmap_binary_model(d)
    (d / "cameras.bin").write_bytes(struct.pack("<Q", 1) + struct.pack("<iiQQ", 1, 999, 100, 100))
    with pytest.raises(ValueError, match="unknown camera model id 999"):
        read_colmap_binary_model(d)


def test_b3_writer_rejects_wrong_param_length(tmp_path):
    d, _, ims = _tiny_model(tmp_path)
    bad = {1: BinCamera(1, 1, 100, 100, np.array([90., 90., 50.]))}  # model 1 needs 4 params
    with pytest.raises(ValueError, match="needs 4 params"):
        write_colmap_binary_model(d, bad, ims, {})


def test_b4_qvec_to_rotmat_rejects_zero_quaternion():
    with pytest.raises(ValueError):
        qvec_to_rotmat(np.zeros(4))
    np.testing.assert_allclose(qvec_to_rotmat([1., 0., 0., 0.]), np.eye(3))


def test_b5_alpha_mesh_coplanar_cloud_returns_empty_not_crash():
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(0, 1, 20), rng.uniform(0, 1, 20), np.zeros(20)])
    v, f, _c, _curv = reconstruct_nonconvex_alpha_mesh(pts)
    assert len(f) == 0 and len(v) == len(pts)


def test_b6_sharpness_gpu_failure_falls_back_to_cpu():
    sc = HeterogeneousSharpnessScorer(prefer_opencl=False)
    sc.ctx, sc.prg = object(), object()
    sc._decided = "gpu"

    def _boom(stack):
        raise RuntimeError("simulated driver reset")

    sc._gpu = _boom
    img = (np.random.default_rng(0).random((512, 512)) * 255).astype(np.float32)
    out = sc.score_batch([img])
    assert out == [pytest.approx(score_numpy(img))]
    assert sc._decided == "cpu" and sc.stats["dropped"]


def test_b7_sharpness_scores_3x3_frames():
    sc = HeterogeneousSharpnessScorer(prefer_opencl=False)
    tiny = (np.random.default_rng(1).random((3, 3)) * 255).astype(np.float32)
    assert sc.score_batch([tiny])[0] == pytest.approx(score_numpy(tiny))
    assert sc.score_batch([tiny])[0] > 0


@pytest.mark.parametrize("corrupt", [b"{not json", b"\xff", b"[]", b'"not an object"'])
def test_b8_dag_checkpoint_recovers_from_corrupt_marker(tmp_path, corrupt):
    dag = DAGCheckpoint(tmp_path)
    marker = dag.marker("01_keyframes", {"v": "x"})
    marker.write_bytes(corrupt)
    assert dag.run_stage("01_keyframes", {"v": "x"}, lambda: {"a": 1}) == {"a": 1}
    assert json.loads(marker.read_text()) == {"a": 1}


@pytest.mark.parametrize("case", ["corrupt-marker", "missing-keyframe"])
def test_b8_stage1_recompute_emits_each_diagnostic_once(tmp_path, monkeypatch, case):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not a real video; stage 01 is faked below")
    out = tmp_path / "out"
    kf_dir = out / "_work" / "keyframes"
    kf_dir.mkdir(parents=True)
    cfg = PipelineConfig(video_paths=(str(video),), output_dir=str(out))
    key = {"v": pipeline_module.__version__, "sha": ["sha"], "fps": cfg.fps_cap,
           "win": cfg.keyframe_window, "gate": cfg.gric_gate, "flow": cfg.min_flow_px,
           "gap": cfg.max_gap}
    marker = DAGCheckpoint(out / "_work" / "_dag").marker("01_keyframes", key)
    diag = KeyframeDiagnostic(0, "k000001.png", "clip.mp4", 1.0, 1.0, True, False)
    if case == "corrupt-marker":
        marker.write_text("{not json", encoding="utf-8")
    else:
        marker.write_text(json.dumps({
            "keyframes": [diag.filename], "ring_counts": [1],
            "diagnostics": [diag_to_dict(diag)], "device": "fake", "videos": [],
            "decoded_frames": [1], "sharpness_dispatch": {},
        }), encoding="utf-8")

    monkeypatch.setattr(pipeline_module, "file_sha256", lambda _path: "sha")
    monkeypatch.setattr(pipeline_module, "resolve_backend",
                        lambda *_args: SimpleNamespace(summary=lambda: "fake", notes=[]))
    monkeypatch.setattr(pipeline_module, "HeterogeneousSharpnessScorer",
                        lambda plan=None: SimpleNamespace(device_name="fake", report=lambda: {}))
    monkeypatch.setattr(pipeline_module, "probe_video",
                        lambda path: VideoMetadata(str(path), path.name, "X", "yuv", 2, 2, 30.0, 1.0, False))
    monkeypatch.setattr(pipeline_module, "extract_frames", lambda *_args, **_kwargs: [])

    def fake_select_keyframes(_rings, keyframe_dir, *_args, **kwargs):
        (Path(keyframe_dir) / diag.filename).write_bytes(b"keyframe")
        kwargs["on_diag"](diag)
        return [diag]

    monkeypatch.setattr(pipeline_module, "select_keyframes", fake_select_keyframes)
    seen = []
    with pytest.raises(RuntimeError, match="Only 1 keyframes survived"):
        run_pipeline(cfg, PipelineCallbacks(on_diagnostic=seen.append))
    assert seen == [diag]
    assert (kf_dir / diag.filename).is_file()


def test_b9_step_refuses_degenerate_mesh_for_both_writers(tmp_path, monkeypatch):
    v = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])  # collinear: zero area
    f = np.array([[0, 1, 2]])
    with pytest.raises(ValueError, match="no non-degenerate faces"):
        _export_step_native(v, f, tmp_path / "model.step", "mm")
    assert not (tmp_path / "model.step").exists()

    # Exercise the OCP selection path even where OCP is not installed: the shared guard must
    # refuse before a successful fake OCP writer can write the degenerate mesh.
    def fake_ocp(_vertices, _faces, path, _unit="mm"):
        Path(path).write_text("fake OCP output", encoding="ascii")
        return True

    monkeypatch.setattr(export_module, "_export_step_ocp", fake_ocp)
    with pytest.raises(ValueError, match="no non-degenerate faces"):
        export_step(v, f, tmp_path / "ocp.step", unit="mm")
    assert not (tmp_path / "ocp.step").exists()
    written, skipped = export_mesh_suite(v, f, None, tmp_path, ["step"], unit="mm")
    assert "step" in skipped and not written


def test_b10_gaussian_ply_zero_quaternion_becomes_identity(tmp_path):
    from plyfile import PlyData, PlyElement
    n = 2
    verts = np.zeros(n, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                               ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
                               ("opacity", "f4"), ("scale_0", "f4"), ("scale_1", "f4"),
                               ("scale_2", "f4"), ("rot_0", "f4"), ("rot_1", "f4"),
                               ("rot_2", "f4"), ("rot_3", "f4")])
    verts["rot_0"] = [0.0, 0.0]  # row 0: zero quaternion; row 1: 180 deg about x (wxyz 0,1,0,0)
    verts["rot_1"] = [0.0, 1.0]
    ply, splat = tmp_path / "g.ply", tmp_path / "g.splat"
    PlyData([PlyElement.describe(verts, "vertex")], text=True).write(str(ply))
    assert gaussian_ply_to_splat(ply, splat) == 2
    rec = np.fromfile(str(splat), dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
    rots = {tuple(r) for r in rec["r"]}
    assert (255, 128, 128, 128) in rots  # identity for the zero-norm row
    assert (128, 255, 128, 128) in rots  # the valid row, unchanged


def test_b11_label_provenance_empty_observed_still_labels_conflicts():
    labels = np.full((2, 2, 2), UNKNOWN, np.uint8)
    labels[0, 0, 0] = FREE
    vol = ObservationVolume(labels, np.zeros(3), 1.0)
    lab = label_provenance(np.array([[0.5, 0.5, 0.5], [1.5, 1.5, 1.5]]), np.zeros((0, 3)), vol)
    assert lab.tolist() == [CONFLICT, GENERATED]


def test_b11_surface_agreement_empty_mesh_returns_zero_not_crash():
    ag = surface_agreement(np.array([[0., 0., 0.]]), np.zeros((0, 3)),
                           np.zeros((0, 3), dtype=np.int64), 0.1)
    assert ag["within_tolerance"] == 0.0 and ag["points"] == 1
    assert math.isnan(ag["median"]) and math.isnan(ag["p90"])


def test_b12_initial_scale_single_sample():
    samples = np.array([[0., 0., 2.]])
    ref = np.array([[0., 0., 4.], [0.01, 0., 4.], [-0.01, 0., 4.], [0., 0.01, 4.]])
    s, n = initial_scale(samples, ref)
    assert n == 4 and s == pytest.approx(2.0, rel=0.02)


def test_b13_alpha_for_missing_image_returns_none(tmp_path):
    import cv2
    rgba = tmp_path
    img = np.zeros((4, 4, 4), np.uint8)
    img[:, :, 3] = 255
    cv2.imwrite(str(rgba / "missing.png"), img)
    store = SimpleNamespace(images={1: SimpleNamespace(name="other.png", camera_id=1)},
                            cameras={1: SimpleNamespace(model_id=1, params=np.array([90., 90., 2., 2.]),
                                                       width=4, height=4)})
    assert _alpha_for(store, "missing.png", rgba, np.eye(3), 4, 4) is None


def test_b13_turntable_masks_unreadable_frame_raises(tmp_path, monkeypatch):
    # Bypass temporal_background_model (which already raised on unreadable frames) so this
    # exercises generate_turntable_masks' own second read and guard.
    monkeypatch.setattr(turntable_module, "temporal_background_model",
                        lambda *_args, **_kwargs: (np.zeros((2, 2, 3), np.float32),
                                                   np.full((2, 2), 255, np.uint8)))
    with pytest.raises(RuntimeError, match="Unreadable frame"):
        generate_turntable_masks([tmp_path / "nope.png"], tmp_path / "work")


def _load_tool(name):
    path = Path(__file__).resolve().parents[1] / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_b14_remote_tools_zip_nested_outputs_and_log(tmp_path):
    for tool_name, zip_name in (("grog3d_remote", "grog3d_out.zip"),
                                ("sdfleap_remote", "sdfleap_out.zip")):
        tool = _load_tool(tool_name)
        work = tmp_path / tool_name
        nested = work / "out" / "nested"
        nested.mkdir(parents=True)
        (work / "report.json").write_text("{}", encoding="utf-8")
        (work / "job.log").write_text("detached log", encoding="utf-8")
        (nested / "mesh.ply").write_text("ply", encoding="utf-8")
        zip_path = tool.write_output_zip(work)
        assert zip_path == work / zip_name
        with zipfile.ZipFile(zip_path) as z:
            assert set(z.namelist()) == {"report.json", "job.log", "out/nested/mesh.ply"}


def test_b14_grog3d_extension_archs_handles_spaces_in_paths(tmp_path):
    grog = _load_tool("grog3d_remote")
    env_dir = tmp_path / "env dir"
    extension = env_dir / "lib" / "python" / "site-packages" / "cumesh test.so"
    extension.parent.mkdir(parents=True)
    extension.write_bytes(b"not a real shared object")
    calls = []

    def fake_runner(argv, **_kwargs):
        calls.append(argv)
        return SimpleNamespace(stdout="ELF file 1: sm_90\nELF file 2: sm_80\n")

    assert grog.extension_archs(env_dir, runner=fake_runner) == "cumesh test.so: sm_80 sm_90"
    assert calls == [["cuobjdump", "--list-elf", str(extension)]]


def test_b15_point_to_quads_skips_degenerate_quad():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools.evaluate_against_gt import point_to_quads
    d = point_to_quads(np.array([[0., 0., 0.], [1., 1., 1.]]), [np.zeros((4, 3))])
    assert np.isinf(d).all()  # no valid quad: no distance, not NaN


def test_b15_evaluate_missing_markers_raises_descriptive_error(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools.evaluate_against_gt import evaluate
    out = tmp_path / "out"
    model = out / "_work/sfm/sparse_rs_refined"
    write_colmap_binary_model(model, {1: BinCamera(1, 1, 100, 100, np.array([90., 90., 50., 50.]))},
                              {1: BinImage(1, np.array([1., 0., 0., 0.]), np.zeros(3), 1, "k000001.png",
                                           np.zeros((0, 2)), np.zeros(0, dtype=np.int64))},
                              {1: BinPoint3D(1, np.array([0., 0., 1.]), np.array([128, 128, 128], np.uint8),
                                             0.1, np.zeros(0, np.uint32), np.zeros(0, np.uint32))})
    gt = {"fps": 6, "poses": [{"R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "t": [0, 0, 0]}],
          "K": [[90, 0, 50], [0, 90, 50], [0, 0, 1]]}
    gtp = tmp_path / "gt.json"
    gtp.write_text(json.dumps(gt))
    with pytest.raises(FileNotFoundError, match="no 01_keyframes.*markers"):
        evaluate(out, gtp)


def test_b16_mesh_suite_writes_dimensionless_step_for_nonmetric_model(tmp_path):
    v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    f = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    written, skipped = export_mesh_suite(v, f, None, tmp_path, ["step"], unit="Sim(3)")
    assert written == [str(tmp_path / "model.step")]
    assert set(skipped) == {"step-note"} and "dimensionless" in skipped["step-note"]
    step = (tmp_path / "model.step").read_text(encoding="ascii")
    assert "CONTEXT_DEPENDENT_UNIT('dimensionless')" in step
    assert ".METRE." not in step
    if importlib.util.find_spec("OCP") is not None:
        from step_probe import step_stats
        st = step_stats(str(tmp_path / "model.step"))
        assert st["ok"] and st["triangles"] == len(f), st
        assert np.allclose(st["bbox"][:3], [0., 0., 0.], atol=1e-4)
        assert np.allclose(st["bbox"][3:], [1., 1., 1.], atol=1e-4)

    native_path = tmp_path / "native_sim3.step"
    export_step(v, f, native_path, unit="Sim(3)", prefer_ocp=False)
    native_step = native_path.read_text(encoding="ascii")
    assert "CONTEXT_DEPENDENT_UNIT('dimensionless')" in native_step
    assert ".METRE." not in native_step
    assert native_step.count("FACE_SURFACE(") == len(f)

    written, _sk = export_mesh_suite(v, f, None, tmp_path, ["step"], unit="mm")
    assert written and (tmp_path / "model.step").exists()
    assert ".MILLI.,.METRE." in (tmp_path / "model.step").read_text(encoding="ascii")

    # Exporting in metres must restore OCCT's global unit statics so later mm reads are not rescaled.
    if importlib.util.find_spec("OCP") is not None:
        from step_probe import step_stats
        export_step(v, f, tmp_path / "metres.step", unit="m")
        assert "SI_UNIT($,.METRE.)" in (tmp_path / "metres.step").read_text(encoding="ascii")
        st_mm = step_stats(str(tmp_path / "model.step"))
        assert st_mm["ok"] and np.allclose(st_mm["bbox"][3:], [1., 1., 1.], atol=1e-4), st_mm


@pytest.mark.skipif(sys.platform == "win32",
                    reason="POSIX process-group/SIGKILL semantics; Windows uses taskkill")
def test_b17_kill_tree_kills_sigterm_ignoring_grandchild():
    child = ("import os, signal, subprocess, sys, time\n"
             "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
             "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
             "print(g.pid, flush=True)\n"
             "time.sleep(60)\n")
    p = subprocess.Popen([sys.executable, "-c", child], start_new_session=True,
                         stdout=subprocess.PIPE, text=True)
    try:
        gpid = int(p.stdout.readline().strip())
        _kill_tree(p)
        time.sleep(0.3)
        with pytest.raises(OSError):  # grandchild must be dead: os.kill(pid, 0) raises
            os.kill(gpid, 0)
    finally:
        for pid in (p.pid,):
            try:
                os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
            except OSError:
                pass


def test_b18_split_command_template_rejects_literal_braces():
    with pytest.raises(ValueError, match="invalid command template"):
        split_command_template('tool --opt={"a": 1} {images}', images="/tmp/x", output="/tmp/o")
    # {{ }} escapes survive as literal braces.  POSIX shlex strips the double quotes, as a shell
    # would; Windows shlex (posix=False) preserves the interior quotes.
    expected_opt = '--opt={"a":1}' if os.name == "nt" else "--opt={a:1}"
    assert split_command_template('tool --opt={{"a":1}} {images}', images="/tmp/x", output="/tmp/o") == [
        "tool", expected_opt, "/tmp/x"]


def test_b18_grog3d_mid_token_images_rejected():
    with pytest.raises(ValueError, match="standalone token"):
        build_command("grog3d --images={images} --out {output}", [Path("/a.png")], {"output": "/tmp/o"})
    assert build_command("grog3d {images} --out {output}", [Path("/a.png"), Path("/b.png")],
                         {"output": "/tmp/o"}) == ["grog3d", str(Path("/a.png")), str(Path("/b.png")),
                                                   "--out", "/tmp/o"]


def test_b18_empty_frames_and_empty_png_dir_raise_descriptive_errors(tmp_path):
    with pytest.raises(ValueError, match="no frames"):
        build_verified_database([], tmp_path / "db.db", None, [])
    with pytest.raises(FileNotFoundError, match="no keyframe PNGs"):
        _run_openmvg(tmp_path / "frames", tmp_path / "work", tmp_path / "sparse", None, None)
