# SPDX-License-Identifier: Apache-2.0
"""Self-contained runtime verification for source checkouts and frozen portable binaries."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import __version__


def _check_spirv_kernel() -> Dict[str, object]:
    from .sharpness import SPIRV_TENENGRAD_F32

    path = Path(SPIRV_TENENGRAD_F32)
    if not path.is_file():
        return {"ok": False, "path": str(path), "error": "missing tenengrad_f32.spv"}
    raw = path.read_bytes()
    magic = int.from_bytes(raw[:4], "little") if len(raw) >= 4 else 0
    return {"ok": magic == 0x07230203 and len(raw) > 100, "bytes": len(raw), "magic": hex(magic)}


def _check_compute() -> Dict[str, object]:
    from .compute import probe_devices, resolve_backend

    table = probe_devices()
    plan = resolve_backend("auto", "", table)
    return {
        "ok": True,
        "summary": plan.summary(),
        "opencl_devices": len(table.opencl),
        "onnx_providers": list(table.onnx_providers),
        "torch_devices": list(table.torch_devices),
    }


def _check_geometry_and_gric() -> Dict[str, object]:
    from .geometry import qvec_to_rotmat, rotmat_to_qvec
    from .gric import verify_two_view_gric_and_segment
    from .sfm import sequential_pairs

    R_in = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    q = rotmat_to_qvec(R_in)
    R_out = qvec_to_rotmat(q)
    rot_err = float(np.max(np.abs(R_in - R_out)))
    zero_rejected = False
    try:
        qvec_to_rotmat(np.zeros(4))
    except ValueError:
        zero_rejected = True

    pairs = sequential_pairs(10, 3)
    win_rejected = False
    try:
        sequential_pairs(10, 0)
    except ValueError:
        win_rejected = True

    # Pure rotation should be rejected by GRIC; 3D parallax should pass.
    rng = np.random.default_rng(7)
    K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
    X = np.column_stack([rng.uniform(-1.5, 1.5, 160), rng.uniform(-1.0, 1.0, 160), rng.uniform(3.0, 7.0, 160)])
    p0 = (K @ X.T).T
    uv0 = p0[:, :2] / p0[:, 2:3]

    ang = np.deg2rad(5.0)
    R_rot = np.array([[np.cos(ang), 0.0, np.sin(ang)], [0.0, 1.0, 0.0], [-np.sin(ang), 0.0, np.cos(ang)]])
    p_rot = (K @ (R_rot @ X.T)).T
    uv_rot = p_rot[:, :2] / p_rot[:, 2:3]
    g_rot = verify_two_view_gric_and_segment(uv0, uv_rot)

    p_par = (K @ (R_rot @ X.T + np.array([[0.6], [0.05], [-0.1]]))).T
    uv_par = p_par[:, :2] / p_par[:, 2:3]
    g_par = verify_two_view_gric_and_segment(uv0, uv_par)

    ok = (
        rot_err < 1e-12
        and zero_rejected
        and len(pairs) > 0
        and win_rejected
        and (not g_rot.valid_3d_parallax)
        and g_par.valid_3d_parallax
    )
    return {
        "ok": ok,
        "rot_err": rot_err,
        "pure_rotation_valid_3d": g_rot.valid_3d_parallax,
        "parallax_valid_3d": g_par.valid_3d_parallax,
    }


def _check_sharpness() -> Dict[str, object]:
    from .sharpness import HeterogeneousSharpnessScorer, score_numpy

    rng = np.random.default_rng(1)
    img = (rng.random((64, 64)) * 255.0).astype(np.float32)
    tiny = (rng.random((3, 3)) * 255.0).astype(np.float32)
    sc = HeterogeneousSharpnessScorer(prefer_opencl=False)
    got = sc.score_batch([img, tiny])
    ok = abs(got[0] - score_numpy(img)) < 1e-6 and abs(got[1] - score_numpy(tiny)) < 1e-6 and got[1] > 0.0
    return {"ok": ok, "scores": got}


def _check_colmap_io(work: Path) -> Dict[str, object]:
    from .colmap_io import BinCamera, BinImage, BinPoint3D, read_colmap_binary_model, write_colmap_binary_model

    d = work / "colmap_model"
    cams = {1: BinCamera(1, 1, 640, 480, np.array([500.0, 500.0, 320.0, 240.0]))}
    ims = {1: BinImage(1, np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), 1, "k000001.png",
                       np.array([[320.0, 240.0]]), np.array([1], dtype=np.int64))}
    pts = {1: BinPoint3D(1, np.array([0.0, 0.0, 5.0]), np.array([200, 100, 50], np.uint8),
                         0.25, np.array([1], np.uint32), np.array([0], np.uint32))}
    write_colmap_binary_model(d, cams, ims, pts)
    rc, ri, rp = read_colmap_binary_model(d)
    ok = (
        len(rc) == 1
        and len(ri) == 1
        and len(rp) == 1
        and ri[1].name == "k000001.png"
        and np.allclose(rp[1].xyz, pts[1].xyz)
    )
    return {"ok": ok, "cameras": len(rc), "images": len(ri), "points3D": len(rp)}


def _check_pycolmap(work: Path) -> Dict[str, object]:
    if importlib.util.find_spec("pycolmap") is None:
        return {"ok": False, "installed": False, "version": None}
    import pycolmap

    rec = pycolmap.Reconstruction()
    db_path = work / "smoke.db"
    with pycolmap.Database.open(str(db_path)) as db:
        n_cams = db.num_cameras()
    ver = getattr(pycolmap, "__version__", "unknown")
    return {"ok": rec.num_images() == 0 and n_cams == 0, "installed": True, "version": str(ver)}


def _check_exports(work: Path) -> Dict[str, object]:
    import trimesh

    from .export import ALL_MESH_FORMATS, ALL_PC_FORMATS, export_mesh_suite, export_pointcloud_suite

    has_pye57 = importlib.util.find_spec("pye57") is not None
    has_ocp = importlib.util.find_spec("OCP") is not None

    pc_fmts = [f for f in ALL_PC_FORMATS if f != "e57" or has_pye57]
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-10.0, 10.0, (64, 3)).astype(np.float64)
    rgb = rng.integers(0, 256, (64, 3), dtype=np.uint8)
    pc_dir = work / "pc"
    pc_written, pc_skipped = export_pointcloud_suite(xyz, rgb, pc_dir, pc_fmts)

    mesh = trimesh.creation.icosphere(subdivisions=1, radius=10.0)
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    c = np.full((len(v), 3), 0.7, dtype=np.float32)
    mesh_dir = work / "mesh_mm"
    m_written, m_skipped = export_mesh_suite(v, f, c, mesh_dir, ALL_MESH_FORMATS, unit="mm")
    m_non_note_skipped = {k: val for k, val in m_skipped.items() if not k.endswith("note")}

    sim3_dir = work / "mesh_sim3"
    s_written, _s_skipped = export_mesh_suite(v, f, c, sim3_dir, ["step"], unit="Sim(3)")
    sim3_step = (sim3_dir / "model.step").read_text(encoding="ascii")
    sim3_ok = "CONTEXT_DEPENDENT_UNIT('dimensionless')" in sim3_step and ".METRE." not in sim3_step

    ocp_triangles = None
    if has_ocp:
        from OCP.BRep import BRep_Tool  # type: ignore
        from OCP.IFSelect import IFSelect_RetDone  # type: ignore
        from OCP.STEPControl import STEPControl_Reader  # type: ignore
        from OCP.TopAbs import TopAbs_FACE  # type: ignore
        from OCP.TopExp import TopExp_Explorer  # type: ignore
        from OCP.TopLoc import TopLoc_Location  # type: ignore
        from OCP.TopoDS import TopoDS  # type: ignore

        reader = STEPControl_Reader()
        if reader.ReadFile(str(sim3_dir / "model.step")) == IFSelect_RetDone:
            reader.TransferRoots()
            shape = reader.OneShape()
            exp = TopExp_Explorer(shape, TopAbs_FACE)
            to_face = getattr(TopoDS, "Face_s", None) or TopoDS.Face
            tris = 0
            while exp.More():
                tri = BRep_Tool.Triangulation_s(to_face(exp.Current()), TopLoc_Location())
                if tri is not None:
                    tris += tri.NbTriangles()
                exp.Next()
            ocp_triangles = tris
        sim3_ok = sim3_ok and ocp_triangles == len(f)

    ok = (
        not pc_skipped
        and len(pc_written) == len(pc_fmts)
        and not m_non_note_skipped
        and len(m_written) == len(ALL_MESH_FORMATS)
        and len(s_written) == 1
        and sim3_ok
    )
    return {
        "ok": ok,
        "has_pye57": has_pye57,
        "has_ocp": has_ocp,
        "pointcloud_formats": len(pc_written),
        "mesh_formats": len(m_written),
        "sim3_step_dimensionless": sim3_ok,
        "ocp_sim3_triangles": ocp_triangles,
        "pc_skipped": pc_skipped,
        "mesh_skipped": m_skipped,
    }


def _check_turntable_and_completion(work: Path) -> Dict[str, object]:
    from .completion import CONFLICT, FREE, GENERATED, UNKNOWN, ObservationVolume, label_provenance
    from .turntable import generate_printable_aruco_turntable_svg

    svg = generate_printable_aruco_turntable_svg(work / "mat.svg")
    svg_ok = svg.is_file() and "<svg" in svg.read_text(encoding="utf-8")

    labels = np.full((2, 2, 2), UNKNOWN, np.uint8)
    labels[0, 0, 0] = FREE
    vol = ObservationVolume(labels, np.zeros(3), 1.0)
    lab = label_provenance(np.array([[0.5, 0.5, 0.5], [1.5, 1.5, 1.5]]), np.zeros((0, 3)), vol)
    prov_ok = lab.tolist() == [CONFLICT, GENERATED]
    return {"ok": svg_ok and prov_ok, "svg": svg_ok, "provenance": prov_ok}


def _check_gui() -> Dict[str, object]:
    if importlib.util.find_spec("PySide6") is None:
        return {"ok": False, "installed": False, "error": "PySide6 not installed"}
    if importlib.util.find_spec("OpenGL") is None:
        return {"ok": False, "installed": False, "error": "PyOpenGL not installed"}
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from . import studio  # noqa: F401  # the window itself: a Qt module left out of a portable build shows here
    from .viewmodel import MainViewModel

    _app = QApplication.instance() or QApplication([])
    vm = MainViewModel()
    vm.loadSyntheticDemoCommand()
    payload = vm.latest_payload
    vm.alignAndCropPlatterCommand()
    payload2 = vm.latest_payload
    ok = (
        payload is not None
        and payload.camera_count == 24
        and payload.triangle_count > 1000
        and payload2 is not None
        and payload2.up_axis == "+Z"
    )
    return {
        "ok": ok,
        "installed": True,
        "cameras": payload.camera_count if payload else 0,
        "triangles": payload.triangle_count if payload else 0,
        "up_axis": payload2.up_axis if payload2 else "",
    }


def run_selftest(include_gui: bool = False) -> Dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="vid2sfm_selftest_") as tmp:
        work = Path(tmp)
        checks: Dict[str, Dict[str, object]] = {
            "spirv_kernel": _check_spirv_kernel(),
            "compute": _check_compute(),
            "geometry_and_gric": _check_geometry_and_gric(),
            "sharpness": _check_sharpness(),
            "colmap_io": _check_colmap_io(work),
            "pycolmap": _check_pycolmap(work),
            "exports": _check_exports(work),
            "turntable_and_completion": _check_turntable_and_completion(work),
        }
        if include_gui:
            checks["gui"] = _check_gui()

    ok = all(bool(c.get("ok")) for c in checks.values())
    return {
        "ok": ok,
        "version": __version__,
        "frozen": bool(getattr(sys, "frozen", False)),
        "platform": platform.system(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "spirv_kernel": bool(checks["spirv_kernel"]["ok"]),
        "pycolmap": checks["pycolmap"].get("version"),
        "ocp": bool(checks["exports"].get("has_ocp")),
        "pye57": bool(checks["exports"].get("has_pye57")),
        "pyopencl": importlib.util.find_spec("pyopencl") is not None,
        "onnxruntime": importlib.util.find_spec("onnxruntime") is not None,
        "pyside6": importlib.util.find_spec("PySide6") is not None,
        "checks": checks,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="vid2sfm --selftest", description="Run self-contained vid2sfm verification.")
    ap.add_argument("--gui", action="store_true", help="Also verify offscreen PySide6/PyOpenGL Studio ViewModel.")
    ap.add_argument("--json", dest="json_path", default="", help="Write the JSON report to this path.")
    args = ap.parse_args(argv)

    report = run_selftest(include_gui=args.gui)
    if args.json_path:
        out = Path(args.json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    failed: List[str] = [k for k, v in report["checks"].items() if not v.get("ok")]  # type: ignore[union-attr]
    status = "PASS" if report["ok"] else f"FAIL ({', '.join(failed)})"
    print(
        f"vid2sfm {report['version']} selftest: {status} "
        f"[frozen={report['frozen']}, pycolmap={report['pycolmap']}, ocp={report['ocp']}, "
        f"pye57={report['pye57']}, pyopencl={report['pyopencl']}, onnx={report['onnxruntime']}, "
        f"pyside6={report['pyside6']}]"
    )
    if not report["ok"]:
        for name in failed:
            print(f"  FAILED {name}: {report['checks'][name]}", file=sys.stderr)  # type: ignore[index]
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
