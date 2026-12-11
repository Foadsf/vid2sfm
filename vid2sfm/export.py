# SPDX-License-Identifier: Apache-2.0
"""
Universal exporter.

Point clouds: PLY (float64 binary), PCD v0.7 (binary), XYZRGB (10 decimals), ASPRS LAS 1.4 / LAZ
(laspy + lazrs, bounding-box optimal int32 scale), ASTM E2807 E57 (pye57).
Meshes: PLY / OBJ / GLB / glTF / STL / 3MF / DAE / OFF (trimesh), VTK / VTU (meshio), X3D (native),
ISO 10303 STEP: AP242 tessellated via OpenCascade (OCP) when installed, otherwise a native
AP214 faceted-B-rep writer (one planar FACE_SURFACE per triangle).
Every requested format is either written or reported as skipped with the reason.
"""

from __future__ import annotations

import contextlib

import datetime as _dt
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ALL_PC_FORMATS: Tuple[str, ...] = ("ply", "pcd", "las", "laz", "e57", "xyz")
ALL_MESH_FORMATS: Tuple[str, ...] = ("step", "glb", "gltf", "obj", "ply", "stl", "3mf", "dae", "off", "vtk", "x3d")

Skipped = Dict[str, str]


@contextlib.contextmanager
def _e57_double_precision():
    """pye57's write_scan_raw declares cartesian FloatNodes as E57_SINGLE (float32: ~0.25 m error at UTM
    magnitudes) although its buffers are float64.  For the duration of the write, resolve E57_SINGLE to
    E57_DOUBLE so the file stores IEEE doubles, as ASTM E2807 allows."""
    import pye57.e57 as pe  # type: ignore

    real = pe.libe57

    class _Proxy:
        E57_SINGLE = real.E57_DOUBLE

        def __getattr__(self, name):
            return getattr(real, name)

    pe.libe57 = _Proxy()
    try:
        yield
    finally:
        pe.libe57 = real


def parse_formats(spec: str, universe: Sequence[str]) -> Tuple[str, ...]:
    if not spec or spec.strip().lower() == "none":
        return ()
    if spec.strip().lower() == "all":
        return tuple(universe)
    out = []
    for f in spec.split(","):
        f = f.strip().lower().lstrip(".")
        if not f:
            continue
        if f not in universe:
            raise ValueError(f"Unknown format '{f}'. Choose from: {', '.join(universe)} or 'all'")
        if f not in out:
            out.append(f)
    return tuple(out)


# ---------------------------------------------------------------------------
# Point clouds
# ---------------------------------------------------------------------------

def write_ply_points(path: Path, xyz: np.ndarray, rgb: np.ndarray, normals: Optional[np.ndarray] = None,
                     binary: bool = True, double: bool = True) -> Path:
    n = len(xyz)
    t = "double" if double else "float"
    props = [f"property {t} x", f"property {t} y", f"property {t} z"]
    if normals is not None:
        props += [f"property {t} nx", f"property {t} ny", f"property {t} nz"]
    props += ["property uchar red", "property uchar green", "property uchar blue"]
    fmt = "binary_little_endian" if binary else "ascii"
    header = "\n".join(["ply", f"format {fmt} 1.0", "comment vid2sfm", f"element vertex {n}", *props, "end_header"]) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if binary:
        ft = "<f8" if double else "<f4"
        fields = [("x", ft), ("y", ft), ("z", ft)]
        if normals is not None:
            fields += [("nx", ft), ("ny", ft), ("nz", ft)]
        fields += [("r", "u1"), ("g", "u1"), ("b", "u1")]
        rec = np.empty(n, dtype=fields)
        rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        if normals is not None:
            rec["nx"], rec["ny"], rec["nz"] = normals[:, 0], normals[:, 1], normals[:, 2]
        rec["r"], rec["g"], rec["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        with path.open("wb") as f:
            f.write(header.encode("ascii"))
            f.write(rec.tobytes())
    else:
        cols = [xyz] + ([normals] if normals is not None else []) + [rgb.astype(np.float64)]
        arr = np.hstack(cols)
        nf = arr.shape[1] - 3
        with path.open("w", encoding="ascii", newline="\n") as f:
            f.write(header)
            np.savetxt(f, arr, fmt=["%.9g"] * nf + ["%d"] * 3)
    return path


def export_pointcloud_suite(xyz: np.ndarray, rgb: np.ndarray, pc_dir: Path, formats: Sequence[str],
                            stem: str = "cloud") -> Tuple[List[str], Skipped]:
    pc_dir = Path(pc_dir)
    pc_dir.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, dtype=np.float64)
    rgb = np.asarray(rgb, dtype=np.uint8)
    written: List[str] = []
    skipped: Skipped = {}
    if len(xyz) == 0:
        return written, {f: "empty point cloud" for f in formats}

    if "ply" in formats:
        written.append(str(write_ply_points(pc_dir / f"{stem}.ply", xyz, rgb)))
    if "pcd" in formats:
        p = pc_dir / f"{stem}.pcd"
        n = len(xyz)
        packed = (rgb[:, 0].astype(np.uint32) << 16) | (rgb[:, 1].astype(np.uint32) << 8) | rgb[:, 2].astype(np.uint32)
        hdr = ("# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z rgb\nSIZE 8 8 8 4\n"
               f"TYPE F F F U\nCOUNT 1 1 1 1\nWIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n")
        rec = np.empty(n, dtype=[("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("rgb", "<u4")])
        rec["x"], rec["y"], rec["z"], rec["rgb"] = xyz[:, 0], xyz[:, 1], xyz[:, 2], packed
        with p.open("wb") as f:
            f.write(hdr.encode("ascii"))
            f.write(rec.tobytes())
        written.append(str(p))
    if "xyz" in formats:
        p = pc_dir / f"{stem}.xyz"
        np.savetxt(p, np.column_stack([xyz, rgb]), fmt=["%.10f"] * 3 + ["%d"] * 3)
        written.append(str(p))
    if "las" in formats or "laz" in formats:
        try:
            import laspy  # type: ignore

            mins, maxs = xyz.min(axis=0), xyz.max(axis=0)
            span = np.maximum(maxs - mins, 1e-9)
            hdr = laspy.LasHeader(point_format=3, version="1.4")
            hdr.offsets = mins
            hdr.scales = span / 2.0e9  # (x - offset) / scale stays within signed int32
            las = laspy.LasData(hdr)
            las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
            las.red = rgb[:, 0].astype(np.uint16) * 257
            las.green = rgb[:, 1].astype(np.uint16) * 257
            las.blue = rgb[:, 2].astype(np.uint16) * 257
            for fmt in ("las", "laz"):
                if fmt not in formats:
                    continue
                p = pc_dir / f"{stem}.{fmt}"
                try:
                    las.write(str(p))
                    written.append(str(p))
                except Exception as exc:  # e.g. no LAZ backend
                    skipped[fmt] = f"{type(exc).__name__}: {exc}"
        except ImportError:
            for fmt in ("las", "laz"):
                if fmt in formats:
                    skipped[fmt] = "pip install 'laspy[lazrs]'"
    if "e57" in formats:
        try:
            import pye57  # type: ignore

            p = pc_dir / f"{stem}.e57"
            p.unlink(missing_ok=True)
            e57 = pye57.E57(str(p), mode="w")
            with _e57_double_precision():
                e57.write_scan_raw({
                    "cartesianX": np.ascontiguousarray(xyz[:, 0], dtype=np.float64),
                    "cartesianY": np.ascontiguousarray(xyz[:, 1], dtype=np.float64),
                    "cartesianZ": np.ascontiguousarray(xyz[:, 2], dtype=np.float64),
                    "colorRed": np.ascontiguousarray(rgb[:, 0]), "colorGreen": np.ascontiguousarray(rgb[:, 1]),
                    "colorBlue": np.ascontiguousarray(rgb[:, 2]),
                })
            e57.close()
            written.append(str(p))
        except ImportError:
            skipped["e57"] = "pip install pye57"
        except Exception as exc:
            skipped["e57"] = f"{type(exc).__name__}: {exc}"
    return written, skipped


# ---------------------------------------------------------------------------
# Meshes
# ---------------------------------------------------------------------------

def read_ply_mesh(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    import trimesh  # type: ignore

    m = trimesh.load(str(path), force="mesh", process=False)
    v = np.asarray(m.vertices, dtype=np.float64)
    f = np.asarray(m.faces, dtype=np.int64)
    try:
        c = np.asarray(m.visual.vertex_colors[:, :3], dtype=np.float32) / 255.0
    except Exception:
        c = np.full((len(v), 3), 0.78, dtype=np.float32)
    return v, f, c


def compact_mesh(v: np.ndarray, f: np.ndarray, c: Optional[np.ndarray]):
    used = np.unique(f.ravel())
    remap = np.full(len(v), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return v[used], remap[f], (c[used] if c is not None and len(c) == len(v) else None)


def _validate_step_mesh(vertices: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return float64/int64 arrays, refusing a mesh with no non-degenerate triangular faces.

    This guard lives before writer selection so the OCP and native STEP paths behave alike.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1:] != (3,) or f.ndim != 2 or f.shape[1:] != (3,) or not len(f):
        raise ValueError("STEP export: mesh has no non-degenerate faces, refusing to write an empty shell")
    if np.any(f < 0) or np.any(f >= len(v)):
        raise ValueError("STEP export: face index out of range")
    normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if not np.any(np.linalg.norm(normals, axis=1) >= 1e-300):
        raise ValueError("STEP export: mesh has no non-degenerate faces, refusing to write an empty shell")
    return v, f


_STEP_DIMENSIONLESS_UNIT = "( CONTEXT_DEPENDENT_UNIT('dimensionless') LENGTH_UNIT() NAMED_UNIT(*) )"
_STEP_MM_UNIT_RE = re.compile(r"\(\s*LENGTH_UNIT\(\)\s+NAMED_UNIT\(\*\)\s+SI_UNIT\(\.MILLI\.,\.METRE\.\)\s*\)")


def export_step(vertices: np.ndarray, faces: np.ndarray, path: Path, unit: str = "mm",
                prefer_ocp: bool = True) -> str:
    """Write STEP; returns the writer used ('OCP AP242 tessellated' or 'native AP214 faceted B-rep').

    Metric ``mm``/``cm``/``m`` models carry the matching SI length unit; other units (notably
    up-to-scale ``Sim(3)``) record an explicitly dimensionless context-dependent length unit so
    downstream CAD never mistakes arbitrary scale for metres.
    """
    v, f = _validate_step_mesh(vertices, faces)
    if prefer_ocp:
        try:
            if _export_step_ocp(v, f, path, unit):
                return "OCP AP242 tessellated"
        except ImportError:
            pass
    _export_step_native(v, f, path, unit)
    return "native AP214 faceted B-rep"


def _export_step_ocp(vertices: np.ndarray, faces: np.ndarray, path: Path, unit: str = "mm") -> bool:
    from OCP.BRep import BRep_Builder  # type: ignore
    from OCP.gp import gp_Pnt  # type: ignore
    from OCP.IFSelect import IFSelect_RetDone  # type: ignore
    from OCP.Interface import Interface_Static  # type: ignore
    from OCP.Poly import Poly_Triangle, Poly_Triangulation  # type: ignore
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer  # type: ignore
    from OCP.TopoDS import TopoDS_Face  # type: ignore

    poly = Poly_Triangulation(len(vertices), len(faces), False)
    for i, (x, y, z) in enumerate(np.asarray(vertices, dtype=np.float64), start=1):
        poly.SetNode(i, gp_Pnt(float(x), float(y), float(z)))
    for j, (a, b, c) in enumerate(np.asarray(faces, dtype=np.int64), start=1):
        poly.SetTriangle(j, Poly_Triangle(int(a) + 1, int(b) + 1, int(c) + 1))
    face = TopoDS_Face()
    BRep_Builder().MakeFace(face, poly)
    # A writer must exist first: constructing it registers the write.step.* static parameters, and
    # SetIVal/SetCVal on a not-yet-registered name fail silently (first export in a process = empty
    # file).  Save and restore the global unit statics so one export never rescales later OCCT I/O.
    STEPControl_Writer()
    prev_model_unit = Interface_Static.CVal_s("xstep.cascade.unit")
    prev_file_unit = Interface_Static.CVal_s("write.step.unit")
    occt_unit = {"mm": "MM", "cm": "CM", "m": "M"}.get(unit, "MM")
    try:
        ok_schema = Interface_Static.SetCVal_s("write.step.schema", "AP242DIS")
        # 2 = "OnNoBRep": write the triangulation as AP242 tessellated geometry.  Mode 1 (used by the
        # design document) silently drops a surface-less face and produces a STEP with zero faces.
        ok_tess = Interface_Static.SetIVal_s("write.step.tessellated", 2)
        ok_model_unit = Interface_Static.SetCVal_s("xstep.cascade.unit", occt_unit)
        ok_file_unit = Interface_Static.SetCVal_s("write.step.unit", occt_unit)
        if not (ok_schema and ok_tess and ok_model_unit and ok_file_unit):
            return False
        w = STEPControl_Writer()
        w.Transfer(face, STEPControl_AsIs)
        if w.Write(str(path)) != IFSelect_RetDone:
            return False
    finally:
        if prev_model_unit:
            Interface_Static.SetCVal_s("xstep.cascade.unit", prev_model_unit)
        if prev_file_unit:
            Interface_Static.SetCVal_s("write.step.unit", prev_file_unit)
    if unit not in ("mm", "cm", "m"):
        txt = Path(path).read_text(encoding="ascii")
        txt, replaced = _STEP_MM_UNIT_RE.subn(_STEP_DIMENSIONLESS_UNIT, txt)
        if replaced == 0:
            Path(path).unlink(missing_ok=True)
            return False
        Path(path).write_text(txt, encoding="ascii")
    return True


def _export_step_native(vertices: np.ndarray, faces: np.ndarray, path: Path, unit: str) -> None:
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    lines: List[str] = []
    nid = [0]

    def add(s: str) -> int:
        nid[0] += 1
        lines.append(f"#{nid[0]}={s};")
        return nid[0]

    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    app = add("APPLICATION_CONTEXT('automotive design')")
    add(f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app})")
    pc = add(f"PRODUCT_CONTEXT('',#{app},'mechanical')")
    prod = add(f"PRODUCT('vid2sfm_model','vid2sfm_model','',(#{pc}))")
    pdf = add(f"PRODUCT_DEFINITION_FORMATION('','',#{prod})")
    pdc = add(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{app},'design')")
    pd = add(f"PRODUCT_DEFINITION('design','',#{pdf},#{pdc})")
    pds = add(f"PRODUCT_DEFINITION_SHAPE('','',#{pd})")
    if unit == "mm":
        length_unit = "(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.))"
    elif unit == "cm":
        length_unit = "(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.CENTI.,.METRE.))"
    elif unit == "m":
        length_unit = "(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.))"
    else:
        # Up-to-scale / unknown units must not be labelled as metres.  A context-dependent length
        # unit named "dimensionless" records exactly that; readers get the geometry with no metric
        # claim instead of a silently wrong scale.
        length_unit = "(CONTEXT_DEPENDENT_UNIT('dimensionless') LENGTH_UNIT() NAMED_UNIT(*))"
    lu = add(length_unit)
    au = add("(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.))")
    su = add("(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT())")
    unc = add(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-07),#{lu},'distance_accuracy_value','')")
    ctx = add(f"(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc})) "
              f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{lu},#{au},#{su})) REPRESENTATION_CONTEXT('',''))")
    pt_ids = [add(f"CARTESIAN_POINT('',({x:.12G},{y:.12G},{z:.12G}))") for x, y, z in v]
    face_ids = []
    for a, b, c in f:
        pa, pb, pcc = v[a], v[b], v[c]
        n = np.cross(pb - pa, pcc - pa)
        ln = np.linalg.norm(n)
        if ln < 1e-300:
            continue
        n /= ln
        xd = (pb - pa) / max(np.linalg.norm(pb - pa), 1e-300)
        loc = pt_ids[a]
        dz = add(f"DIRECTION('',({n[0]:.12G},{n[1]:.12G},{n[2]:.12G}))")
        dx = add(f"DIRECTION('',({xd[0]:.12G},{xd[1]:.12G},{xd[2]:.12G}))")
        ax = add(f"AXIS2_PLACEMENT_3D('',#{loc},#{dz},#{dx})")
        pl = add(f"PLANE('',#{ax})")
        lp = add(f"POLY_LOOP('',(#{pt_ids[a]},#{pt_ids[b]},#{pt_ids[c]}))")
        fb = add(f"FACE_OUTER_BOUND('',#{lp},.T.)")
        face_ids.append(add(f"FACE_SURFACE('',(#{fb}),#{pl},.T.)"))
    if not face_ids:
        raise ValueError("STEP export: mesh has no non-degenerate faces, refusing to write an empty shell")
    shell = add("OPEN_SHELL('',(" + ",".join(f"#{i}" for i in face_ids) + "))")
    sbsm = add(f"SHELL_BASED_SURFACE_MODEL('',(#{shell}))")
    origin = add("CARTESIAN_POINT('',(0.,0.,0.))")
    oz = add("DIRECTION('',(0.,0.,1.))")
    ox = add("DIRECTION('',(1.,0.,0.))")
    oax = add(f"AXIS2_PLACEMENT_3D('',#{origin},#{oz},#{ox})")
    rep = add(f"MANIFOLD_SURFACE_SHAPE_REPRESENTATION('',(#{oax},#{sbsm}),#{ctx})")
    add(f"SHAPE_DEFINITION_REPRESENTATION(#{pds},#{rep})")
    description = "vid2sfm faceted surface"
    if unit not in ("mm", "cm", "m"):
        description += "; up-to-scale model, dimensionless length unit"
    header = ["ISO-10303-21;", "HEADER;", f"FILE_DESCRIPTION(('{description}'),'2;1');",
              f"FILE_NAME('{Path(path).name}','{ts}',('vid2sfm'),(''),'vid2sfm','vid2sfm','');",
              "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));", "ENDSEC;", "DATA;"]
    Path(path).write_text("\n".join(header + lines + ["ENDSEC;", "END-ISO-10303-21;", ""]), encoding="ascii")


def _export_x3d(v: np.ndarray, f: np.ndarray, c: Optional[np.ndarray], path: Path) -> None:
    coords = " ".join(f"{x:.9g} {y:.9g} {z:.9g}" for x, y, z in v)
    idx = " ".join(f"{a} {b} {cc} -1" for a, b, cc in f)
    color = ""
    if c is not None and len(c) == len(v):
        color = '<Color color="' + " ".join(f"{r:.4f} {g:.4f} {b:.4f}" for r, g, b in c) + '"/>'
    Path(path).write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<X3D profile="Interchange" version="3.3">\n<Scene>\n<Shape>\n'
        '<Appearance><Material diffuseColor="0.8 0.8 0.8"/></Appearance>\n'
        f'<IndexedFaceSet solid="false" colorPerVertex="true" coordIndex="{idx}">\n'
        f'<Coordinate point="{coords}"/>{color}\n</IndexedFaceSet>\n</Shape>\n</Scene>\n</X3D>\n', encoding="utf-8")


def export_mesh_suite(vertices: np.ndarray, faces: np.ndarray, colors: Optional[np.ndarray], mesh_dir: Path,
                      formats: Sequence[str], unit: str = "Sim(3)", stem: str = "model") -> Tuple[List[str], Skipped]:
    mesh_dir = Path(mesh_dir)
    mesh_dir.mkdir(parents=True, exist_ok=True)
    written: List[str] = []
    skipped: Skipped = {}
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(v) < 3 or len(f) < 1:
        return written, {fmt: "no mesh" for fmt in formats}
    v, f, c = compact_mesh(v, f, colors)
    c_u8 = np.clip(np.asarray(c) * 255.0, 0, 255).astype(np.uint8) if c is not None else None

    tm = None
    try:
        import trimesh  # type: ignore

        tm = trimesh.Trimesh(vertices=v, faces=f, vertex_colors=c_u8, process=False)
    except ImportError:
        pass

    for fmt in formats:
        dst = mesh_dir / f"{stem}.{fmt}"
        try:
            if fmt == "step":
                writer = export_step(v, f, dst, unit=unit)
                written.append(str(dst))
                if unit not in ("mm", "cm", "m"):
                    skipped["step-note"] = (f"non-metric model (unit {unit!r}): wrote {writer} "
                                            "with a dimensionless length unit")
                elif writer.startswith("native"):
                    skipped["step-note"] = "OCP not installed: wrote native AP214 faceted B-rep"
            elif fmt == "x3d":
                _export_x3d(v, f, c, dst)
                written.append(str(dst))
            elif fmt in ("vtk", "vtu"):
                import meshio  # type: ignore

                pd = {"rgb": c_u8.astype(np.float32)} if c_u8 is not None else {}
                meshio.Mesh(points=v, cells=[("triangle", f)], point_data=pd).write(str(dst))
                written.append(str(dst))
            elif fmt == "gltf":
                if tm is None:
                    raise ImportError("trimesh")
                files = trimesh.exchange.gltf.export_gltf(trimesh.Scene(tm), embed_buffers=True)
                dst.write_bytes(next(data for name, data in files.items() if name.endswith(".gltf")))
                written.append(str(dst))
            else:
                if tm is None:
                    raise ImportError("trimesh")
                tm.export(str(dst))
                written.append(str(dst))
        except ImportError as exc:
            skipped[fmt] = f"missing optional dependency: {exc}"
        except Exception as exc:
            skipped[fmt] = f"{type(exc).__name__}: {exc}"
            dst.unlink(missing_ok=True)
    return written, skipped


# ---------------------------------------------------------------------------
# 3DGS PLY -> antimatter15 .splat (32 bytes / gaussian)
# ---------------------------------------------------------------------------

def gaussian_ply_to_splat(ply_path: Path, splat_path: Path) -> int:
    from plyfile import PlyData  # type: ignore  # optional

    v = PlyData.read(str(ply_path))["vertex"].data
    sc = np.exp(np.column_stack([v["scale_0"], v["scale_1"], v["scale_2"]]))
    sh0 = 0.28209479177387814
    rgb = np.column_stack([0.5 + sh0 * v["f_dc_0"], 0.5 + sh0 * v["f_dc_1"], 0.5 + sh0 * v["f_dc_2"]])
    a = 1.0 / (1.0 + np.exp(-v["opacity"]))
    rot = np.column_stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]])
    # Quaternions are (w, x, y, z); a zero-norm row has no rotation — substitute the identity
    # instead of dividing by zero and writing NaN bytes into the .splat file.
    norms = np.linalg.norm(rot, axis=1, keepdims=True)
    rot = rot / np.maximum(norms, 1e-12)
    rot[norms[:, 0] < 1e-12] = np.array([1.0, 0.0, 0.0, 0.0])
    order = np.argsort(-(sc.prod(axis=1) * a))
    rec = np.empty(len(order), dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
    rec["p"] = np.column_stack([v["x"], v["y"], v["z"]])[order]
    rec["s"] = sc[order]
    rec["c"] = np.clip(np.column_stack([rgb, a])[order] * 255, 0, 255).astype(np.uint8)
    rec["r"] = np.clip(rot[order] * 128 + 128, 0, 255).astype(np.uint8)
    Path(splat_path).write_bytes(rec.tobytes())
    return len(order)
