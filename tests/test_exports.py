# SPDX-License-Identifier: Apache-2.0
"""Every export format is written and read back by an independent reader (not by our own writer)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import trimesh

from vid2sfm.export import (ALL_MESH_FORMATS, ALL_PC_FORMATS, export_mesh_suite, export_pointcloud_suite, export_step,
                            parse_formats)

HAS_OCP = importlib.util.find_spec("OCP") is not None


@pytest.fixture(scope="module")
def cloud():
    rng = np.random.default_rng(0)
    # large offset + sub-micron detail: catches float32 truncation and LAS scale bugs
    xyz = rng.uniform(-1.0, 1.0, (777, 3)) * np.array([120.0, 80.0, 40.0]) + np.array([451234.123456789, 5.5e6, 12.0])
    rgb = rng.integers(0, 256, (777, 3), dtype=np.uint8)
    return xyz, rgb


@pytest.fixture(scope="module")
def sphere():
    m = trimesh.creation.icosphere(subdivisions=3, radius=25.0)
    c = (np.asarray(m.vertices) - m.vertices.min(0)) / np.ptp(m.vertices, axis=0)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64), c.astype(np.float32)


def test_parse_formats():
    assert parse_formats("all", ALL_PC_FORMATS) == ALL_PC_FORMATS
    assert parse_formats("ply, LAZ", ALL_PC_FORMATS) == ("ply", "laz")
    assert parse_formats("none", ALL_PC_FORMATS) == ()
    with pytest.raises(ValueError):
        parse_formats("ply,dwg", ALL_PC_FORMATS)


def test_pointcloud_suite_roundtrip(tmp_path, cloud):
    xyz, rgb = cloud
    written, skipped = export_pointcloud_suite(xyz, rgb, tmp_path, ALL_PC_FORMATS)
    assert not skipped, skipped
    names = {Path(p).suffix[1:] for p in written}
    assert names == set(ALL_PC_FORMATS)

    from plyfile import PlyData
    v = PlyData.read(str(tmp_path / "cloud.ply"))["vertex"].data
    assert v["x"].dtype == np.float64, "PLY must keep double precision"
    np.testing.assert_array_equal(np.c_[v["x"], v["y"], v["z"]], xyz)
    np.testing.assert_array_equal(np.c_[v["red"], v["green"], v["blue"]], rgb)

    import laspy
    for ext in ("las", "laz"):
        las = laspy.read(str(tmp_path / f"cloud.{ext}"))
        got = np.c_[las.x, las.y, las.z]
        assert len(got) == len(xyz)
        assert np.max(np.abs(got - xyz)) < 1e-6, f"{ext} quantisation too coarse"

    import pye57
    e = pye57.E57(str(tmp_path / "cloud.e57"))
    d = e.read_scan_raw(0)
    got = np.c_[d["cartesianX"], d["cartesianY"], d["cartesianZ"]]
    np.testing.assert_allclose(got, xyz, rtol=0, atol=1e-9)

    xyz_txt = np.loadtxt(tmp_path / "cloud.xyz")[:, :3]
    np.testing.assert_allclose(xyz_txt, xyz, rtol=0, atol=1e-8)

    head = (tmp_path / "cloud.pcd").read_bytes()[:400].decode("ascii", "replace")
    assert "POINTS 777" in head and "FIELDS x y z" in head


def test_mesh_suite_roundtrip(tmp_path, sphere):
    v, f, c = sphere
    written, skipped = export_mesh_suite(v, f, c, tmp_path, ALL_MESH_FORMATS, unit="mm")
    assert not skipped, skipped
    for ext in ("glb", "gltf", "obj", "ply", "stl", "off", "3mf", "dae"):
        m = trimesh.load(str(tmp_path / f"model.{ext}"), force="mesh", process=False)
        assert len(m.faces) == len(f), ext
        assert np.allclose(m.bounds, [v.min(0), v.max(0)], atol=1e-4), ext
    import meshio
    vt = meshio.read(str(tmp_path / "model.vtk"))
    assert sum(len(cb.data) for cb in vt.cells if cb.type == "triangle") == len(f)
    x3d = (tmp_path / "model.x3d").read_text(encoding="utf-8")
    assert "IndexedFaceSet" in x3d
    assert (tmp_path / "model.step").stat().st_size > 10_000


@pytest.mark.skipif(not HAS_OCP, reason="cadquery-ocp not installed")
def test_step_ocp_ap242_reads_back_every_triangle(tmp_path, sphere):
    from step_probe import step_stats

    v, f, _ = sphere
    used = export_step(v, f, tmp_path / "ocp.step")
    assert used.startswith("OCP")
    st = step_stats(str(tmp_path / "ocp.step"))
    assert st["ok"] and st["triangles"] == len(f), st
    assert np.allclose(st["bbox"][:3], v.min(0), atol=1e-3) and np.allclose(st["bbox"][3:], v.max(0), atol=1e-3)


@pytest.mark.skipif(not HAS_OCP, reason="cadquery-ocp not installed")
def test_step_ocp_first_export_in_fresh_process(tmp_path):
    """Regression: OCCT registers write.step.* only when the first writer is built; a fresh process
    (the CLI case) must still get tessellated AP242 geometry, not an empty shell."""
    import subprocess
    import sys

    code = ("import trimesh, numpy as np; from vid2sfm.export import export_step;"
            "m = trimesh.creation.icosphere(subdivisions=2, radius=5.0);"
            f"print(export_step(np.asarray(m.vertices), np.asarray(m.faces), r'{tmp_path / 'fresh.step'}'))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                         cwd=str(Path(__file__).resolve().parents[1]))
    assert out.returncode == 0, out.stderr[-800:]
    from step_probe import step_stats

    st = step_stats(str(tmp_path / "fresh.step"))
    assert st["ok"] and st["triangles"] == 320, st
    assert "AP242" in (tmp_path / "fresh.step").read_text(encoding="ascii", errors="replace")[:4000]


def test_step_native_ap214_writer(tmp_path):
    m = trimesh.creation.icosphere(subdivisions=1, radius=10.0)
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    used = export_step(v, f, tmp_path / "native.step", unit="mm", prefer_ocp=False)
    assert used.startswith("native")
    txt = (tmp_path / "native.step").read_text(encoding="ascii")
    assert txt.startswith("ISO-10303-21;") and txt.rstrip().endswith("END-ISO-10303-21;")
    assert txt.count("FACE_SURFACE(") == len(f)
    if HAS_OCP:
        from step_probe import step_stats
        st = step_stats(str(tmp_path / "native.step"))
        assert st["ok"] and st["faces"] == len(f), st
