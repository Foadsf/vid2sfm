# SPDX-License-Identifier: Apache-2.0
"""Scan-completion hand-off and provenance of generated geometry.

Learned scan completion (for example GenComplete, Chi et al., arXiv 2612.09978: a TRELLIS.2 prior with LoRA
adapters, trained on synthetic scenes) fills the parts of a scene the camera never saw.  It is conditioned on

1. the observed scan surface, voxelised;
2. an observation volume that marks every voxel as occupied, free (seen through) or unknown (never observed);
3. optionally, posed RGB frames.

vid2sfm already knows all three: the surface, the cameras, and which space each camera looked through.  This
module writes them as an open, documented package and runs any completion tool through a command template.
Whatever the tool adds is labelled per vertex and kept apart from the measured model, because generated
geometry is a plausible guess, not a measurement.

Package layout (``<output>/completion/``)::

    package.json              legend, frame, counts, file list
    observation_volume.npz    labels uint8 (nx, ny, nz): 0 unknown, 1 free, 2 occupied
                              udf float32: distance to the nearest occupied voxel centre (scene units)
                              origin (3,) min corner; voxel_size; voxel (i, j, k) centre = origin + (ijk + 0.5) * voxel_size
    scan_surface.ply          observed surface samples (float64 xyz + rgb)
    frames/                   evenly spaced keyframes (original, distorted pixels)
    frames/transforms.json    nerfstudio convention: OpenGL camera-to-world 4x4, OpenCV distortion per frame

The COLMAP model in ``<output>/sparse`` holds the same cameras.  A completion tool must write its mesh (PLY, OBJ,
OFF, GLB or STL) in the package's world coordinates into ``{output}``.
"""
from __future__ import annotations

import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .geometry import params_to_full, project_points, qvec_to_rotmat
from .runtime import CancelToken, run_preemptible, split_command_template
from .scene import MutableSceneStore

UNKNOWN, FREE, OCCUPIED = 0, 1, 2
OBSERVED, GENERATED, CONFLICT = 0, 1, 2
PROVENANCE_LEGEND = {OBSERVED: "observed (within tolerance of the measured surface)",
                     GENERATED: "generated in unobserved space",
                     CONFLICT: "generated in space the cameras saw as empty"}
MESH_SUFFIXES = (".ply", ".obj", ".off", ".glb", ".gltf", ".stl")
# An external mesh is accepted only if at least this fraction of SfM points lies within two voxels of it.
MIN_SURFACE_AGREEMENT = 0.5

LogFn = Callable[[str], None]


@dataclass
class ObservationVolume:
    labels: np.ndarray  # uint8 (nx, ny, nz)
    origin: np.ndarray  # (3,) min corner
    voxel_size: float

    def centres(self, ijk: np.ndarray) -> np.ndarray:
        return self.origin + (np.asarray(ijk, dtype=np.float64) + 0.5) * self.voxel_size

    def index(self, xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Voxel indices of world points and a mask of those inside the grid."""
        ijk = np.floor((np.asarray(xyz, dtype=np.float64) - self.origin) / self.voxel_size).astype(np.int64)
        inside = np.all((ijk >= 0) & (ijk < np.array(self.labels.shape)), axis=1)
        return ijk, inside

    def label_at(self, xyz: np.ndarray) -> np.ndarray:
        ijk, inside = self.index(xyz)
        out = np.full(len(ijk), UNKNOWN, np.uint8)
        out[inside] = self.labels[ijk[inside, 0], ijk[inside, 1], ijk[inside, 2]]
        return out

    def counts(self) -> Dict[str, int]:
        return {"unknown": int(np.sum(self.labels == UNKNOWN)), "free": int(np.sum(self.labels == FREE)),
                "occupied": int(np.sum(self.labels == OCCUPIED))}


# --------------------------------------------------------------------------- observed surface

def sample_mesh_surface(vertices: np.ndarray, faces: np.ndarray, n: int,
                        seed: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Area-uniform surface samples: (points (n, 3), face index (n,), barycentric weights (n, 3)).  Empty arrays
    when the mesh has no area."""
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64).reshape(-1, 3)
    if not len(f) or not len(v):
        return np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros((0, 3))
    a = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    if not np.isfinite(a.sum()) or a.sum() <= 0:
        return np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros((0, 3))
    rng = np.random.default_rng(seed)
    fi = rng.choice(len(f), size=n, p=a / a.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    w = np.column_stack([1 - s, s * (1 - r2), s * r2])
    return np.einsum("nk,nkj->nj", w, v[f[fi]]), fi, w


def observed_surface_samples(store: MutableSceneStore, n_mesh_samples: int = 200_000,
                             seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Points on the measured surface: mesh area samples, dense points and sparse points (all measured)."""
    parts: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    if len(store.mesh_faces) and len(store.mesh_vertices):
        v = np.asarray(store.mesh_vertices, np.float64)
        f = np.asarray(store.mesh_faces, np.int64)
        pts, fi, w = sample_mesh_surface(v, f, n_mesh_samples, seed)
        if len(pts):
            parts.append(pts)
            if len(store.mesh_colors) == len(v):
                c = np.asarray(store.mesh_colors, np.float64)
                c = c * 255.0 if c.max(initial=0) <= 1.0 else c
                cols.append(np.clip(np.einsum("nk,nkj->nj", w, c[f[fi]]), 0, 255).astype(np.uint8))
            else:
                cols.append(np.full((n_mesh_samples, 3), 180, np.uint8))
    if len(store.dense_points):
        parts.append(np.asarray(store.dense_points, np.float64))
        dc = np.asarray(store.dense_colors)
        cols.append(dc.astype(np.uint8) if len(dc) == len(store.dense_points)
                    else np.full((len(store.dense_points), 3), 180, np.uint8))
    xyz, rgb = store.sparse_arrays()
    if len(xyz):
        parts.append(xyz)
        cols.append(rgb)
    if not parts:
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
    return np.vstack(parts), np.vstack(cols)


# --------------------------------------------------------------------------- observation volume

def _grid_from_points(pts: np.ndarray, resolution: int, pad_frac: float = 0.05) -> Tuple[np.ndarray, float, Tuple[int, int, int]]:
    lo = np.percentile(pts, 0.5, axis=0)
    hi = np.percentile(pts, 99.5, axis=0)
    ext = np.maximum(hi - lo, 1e-9)
    lo, hi = lo - pad_frac * ext, hi + pad_frac * ext
    voxel = float((hi - lo).max() / max(8, resolution))
    shape = tuple(int(x) for x in np.maximum(1, np.ceil((hi - lo) / voxel)))
    return lo, voxel, shape  # type: ignore[return-value]


def _carve_segments(free: np.ndarray, vol: ObservationVolume, starts: np.ndarray, ends: np.ndarray,
                    stop_before: float, chunk: int = 4_000_000) -> None:
    """Mark voxels along start->end (stopping `stop_before` short of the end) as free."""
    d = ends - starts
    length = np.linalg.norm(d, axis=1)
    keep = length > stop_before
    starts, d, length = starts[keep], d[keep], length[keep]
    if not len(starts):
        return
    t_end = 1.0 - stop_before / length
    step = 0.5 * vol.voxel_size
    n = np.maximum(1, np.ceil(length * t_end / step).astype(np.int64))
    shape = np.array(free.shape)
    i0 = 0
    while i0 < len(n):
        csum = np.cumsum(n[i0:])
        i1 = i0 + max(1, int(np.searchsorted(csum, chunk, side="right")))
        seg_n = n[i0:i1]
        seg = np.repeat(np.arange(i0, i1), seg_n)
        k = np.arange(int(seg_n.sum())) - np.repeat(np.cumsum(seg_n) - seg_n, seg_n)
        t = (k + 0.5) / seg_n.repeat(seg_n) * t_end[seg]
        p = starts[seg] + t[:, None] * d[seg]
        ijk = np.floor((p - vol.origin) / vol.voxel_size).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < shape), axis=1)
        ijk = ijk[ok]
        free[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
        i0 = i1


def build_observation_volume(store: MutableSceneStore, surface_xyz: np.ndarray, resolution: int = 128,
                             depth_px: int = 160, max_samples_per_camera: int = 40_000,
                             log: Optional[LogFn] = None, use_tracks: bool = True,
                             zbuffer_xyz: Optional[np.ndarray] = None) -> ObservationVolume:
    """Occupied = voxels holding observed surface samples.  Free = voxels a camera saw through: the segment from
    each camera to every SfM observation of a point (exact visibility), and, when a dense MVS cloud exists, to
    every dense point that wins a conservative z-buffer (3x3 minimum filter).  Everything else is unknown.
    Occupied wins over free.

    The z-buffer runs on dense points only (`zbuffer_xyz`, default the store's dense cloud).  On sparse points or
    a mesh interpolated from them it looks through holes and carves real surfaces that were never reconstructed:
    against sim3d ground truth it put 26-32 % of the true surface in 'free' voxels, tracks alone 5.8 %."""
    from scipy.ndimage import minimum_filter

    if len(surface_xyz) == 0:
        raise ValueError("no observed surface to build an observation volume from")
    origin, voxel, shape = _grid_from_points(surface_xyz, resolution)
    vol = ObservationVolume(np.zeros(shape, np.uint8), origin, voxel)
    free = np.zeros(shape, bool)
    stop = 1.5 * voxel

    # 1) SfM tracks: exact visibility.
    centres = {iid: -qvec_to_rotmat(im.qvec).T @ im.tvec for iid, im in store.images.items()}
    s_list, e_list = [], []
    for p in store.points3D.values():
        for iid in np.unique(p.image_ids):
            c = centres.get(int(iid))
            if c is not None:
                s_list.append(c)
                e_list.append(p.xyz)
    if s_list and use_tracks:
        _carve_segments(free, vol, np.array(s_list), np.array(e_list), stop)
    n_track = len(s_list) if use_tracks else 0

    # 2) Conservative z-buffer visibility of the surface samples per camera.
    zsrc = np.asarray(store.dense_points if zbuffer_xyz is None else zbuffer_xyz, np.float64).reshape(-1, 3)
    rng = np.random.default_rng(1)
    n_vis = 0
    for iid, im in store.images.items():
        if not len(zsrc):
            break
        cam = store.cameras[im.camera_id]
        intr, _ = params_to_full(cam.model_id, cam.params, cam.width, cam.height)
        R = qvec_to_rotmat(im.qvec)
        pts = zsrc
        if len(pts) > max_samples_per_camera * 4:
            pts = pts[rng.choice(len(pts), max_samples_per_camera * 4, replace=False)]
        Xc = pts @ R.T + im.tvec
        # Keep points the pinhole model puts near the image before applying distortion: the polynomial folds back
        # far outside the calibrated field of view and would place them inside it.
        z0 = np.maximum(Xc[:, 2], 1e-9)
        u0 = intr[0] * Xc[:, 0] / z0 + intr[2]
        v0 = intr[1] * Xc[:, 1] / z0 + intr[3]
        near = ((Xc[:, 2] > 1e-6) & (u0 > -0.2 * cam.width) & (u0 < 1.2 * cam.width)
                & (v0 > -0.2 * cam.height) & (v0 < 1.2 * cam.height))
        Xc, pts = Xc[near], pts[near]
        if not len(pts):
            continue
        uv = project_points(Xc, intr)
        ok = np.all(np.isfinite(uv), axis=1)
        uv, Xc, pts = uv[ok], Xc[ok], pts[ok]
        s = depth_px / float(max(cam.width, cam.height))
        W, H = max(1, int(round(cam.width * s))), max(1, int(round(cam.height * s)))
        px = np.floor(uv * s).astype(np.int64)
        inside = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
        px, z, pts = px[inside], Xc[inside, 2], pts[inside]
        if not len(z):
            continue
        flat = px[:, 1] * W + px[:, 0]
        zbuf = np.full(W * H, np.inf)
        np.minimum.at(zbuf, flat, z)
        zmin = minimum_filter(zbuf.reshape(H, W), size=3, mode="nearest").ravel()
        vis = z <= zmin[flat] * 1.02 + voxel
        vis_pts = pts[vis]
        if len(vis_pts) > max_samples_per_camera:
            vis_pts = vis_pts[rng.choice(len(vis_pts), max_samples_per_camera, replace=False)]
        _carve_segments(free, vol, np.broadcast_to(centres[iid], vis_pts.shape).copy(), vis_pts, stop)
        n_vis += len(vis_pts)

    vol.labels[free] = FREE
    ijk, inside = vol.index(surface_xyz)
    ijk = ijk[inside]
    vol.labels[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = OCCUPIED
    if log:
        c = vol.counts()
        log(f"[COMPLETION] observation volume {shape} at {voxel:.4g} {store.unit_name}/voxel: "
            f"{c['occupied']:,} occupied, {c['free']:,} free, {c['unknown']:,} unknown "
            f"({n_track:,} track rays, {n_vis:,} z-buffer rays)")
    return vol


def unsigned_distance(vol: ObservationVolume) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt

    occ = vol.labels == OCCUPIED
    if not occ.any():
        return np.full(vol.labels.shape, np.inf, np.float32)
    return (distance_transform_edt(~occ) * vol.voxel_size).astype(np.float32)


# --------------------------------------------------------------------------- posed frames

def opengl_c2w(qvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """COLMAP world-to-camera (x right, y down, z forward) -> nerfstudio/OpenGL camera-to-world (y up, z back)."""
    R = qvec_to_rotmat(qvec)
    c2w = np.eye(4)
    c2w[:3, :3] = R.T
    c2w[:3, 3] = -R.T @ np.asarray(tvec, np.float64)
    return c2w @ np.diag([1.0, -1.0, -1.0, 1.0])


def _intrinsics_entry(cam) -> Dict[str, object]:
    full, exact = params_to_full(cam.model_id, cam.params, cam.width, cam.height)
    fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6 = (float(x) for x in full)
    e: Dict[str, object] = {"fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy, "w": int(cam.width), "h": int(cam.height),
                            "k1": k1, "k2": k2, "p1": p1, "p2": p2, "k3": k3}
    if k4 or k5 or k6:
        e.update({"camera_model": "OPENCV_RATIONAL", "k4": k4, "k5": k5, "k6": k6})
    else:
        e["camera_model"] = "OPENCV"
    if not exact:
        e["approximated_as_pinhole"] = True
    return e


def write_posed_frames(store: MutableSceneStore, frames_dir: Path, n_frames: int) -> Dict[str, object]:
    ims = sorted(store.images.values(), key=lambda im: im.name)
    if n_frames > 0 and len(ims) > n_frames:
        ims = [ims[int(round(i))] for i in np.linspace(0, len(ims) - 1, n_frames)]
    src_dir = Path(store.keyframes_dir) if store.keyframes_dir else None
    frames_dir.mkdir(parents=True, exist_ok=True)
    frames: List[Dict[str, object]] = []
    missing = 0
    for im in ims:
        src = src_dir / im.name if src_dir else None
        rel = Path(im.name).name
        if src is not None and src.is_file():
            shutil.copy2(src, frames_dir / rel)
        else:
            missing += 1
        entry: Dict[str, object] = {"file_path": rel, "colmap_image_id": int(im.image_id),
                                    "transform_matrix": opengl_c2w(im.qvec, im.tvec).tolist()}
        entry.update(_intrinsics_entry(store.cameras[im.camera_id]))
        frames.append(entry)
    doc: Dict[str, object] = {"camera_convention": "opengl camera-to-world (nerfstudio); x right, y up, z back",
                              "unit": store.unit_name, "up_axis": store.up_axis, "frames": frames}
    if len({im.camera_id for im in ims}) == 1 and frames:
        doc.update({k: v for k, v in frames[0].items() if k not in ("file_path", "colmap_image_id", "transform_matrix")})
    (frames_dir / "transforms.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return {"count": len(frames), "missing_images": missing}


# --------------------------------------------------------------------------- package

def write_completion_package(store: MutableSceneStore, out_dir: Path, resolution: int = 128, n_frames: int = 32,
                             log: Optional[LogFn] = None) -> Tuple[Path, ObservationVolume, np.ndarray]:
    from . import __version__
    from .export import write_ply_points

    pkg = Path(out_dir) / "completion"
    pkg.mkdir(parents=True, exist_ok=True)
    surf, rgb = observed_surface_samples(store)
    vol = build_observation_volume(store, surf, resolution=resolution, log=log)
    np.savez_compressed(pkg / "observation_volume.npz", labels=vol.labels, udf=unsigned_distance(vol),
                        origin=vol.origin, voxel_size=np.float64(vol.voxel_size),
                        unit=np.str_(store.unit_name), up_axis=np.str_(store.up_axis))
    write_ply_points(pkg / "scan_surface.ply", surf, rgb)
    frames = write_posed_frames(store, pkg / "frames", n_frames)
    meta = {
        "producer": f"vid2sfm {__version__}",
        "purpose": "conditioning for learned scan completion (observed surface + occupied/free/unknown + posed RGB)",
        "labels": {"0": "unknown", "1": "free", "2": "occupied"},
        "voxel_centre": "origin + (ijk + 0.5) * voxel_size",
        "grid_shape": list(vol.labels.shape), "voxel_size": vol.voxel_size, "origin": vol.origin.tolist(),
        "unit": store.unit_name, "up_axis": store.up_axis, "counts": vol.counts(),
        "surface_samples": int(len(surf)), "frames": frames,
        "free_space_evidence": ["SfM track rays"] + (["dense-point z-buffer rays"] if len(store.dense_points) else []),
        "caveat": "free = seen through by a camera; unknown = never observed.  Reconstruction error leaks some "
                  "true surface into free voxels near the observed surface.",
        "files": {"volume": "observation_volume.npz", "surface": "scan_surface.ply",
                  "frames": "frames", "transforms": "frames/transforms.json", "colmap_model": "../sparse"},
    }
    (pkg / "package.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return pkg, vol, surf


# --------------------------------------------------------------------------- provenance

def label_provenance(vertices: np.ndarray, observed_xyz: np.ndarray, vol: ObservationVolume,
                     tol: Optional[float] = None) -> np.ndarray:
    """Per vertex: OBSERVED if within `tol` (default 2 voxels) of the measured surface; otherwise CONFLICT if the
    vertex lies in space a camera saw through, else GENERATED."""
    from scipy.spatial import cKDTree

    tol = 2.0 * vol.voxel_size if tol is None else float(tol)
    v = np.asarray(vertices, np.float64)
    if not len(v):
        return np.zeros(0, np.uint8)
    observed = np.asarray(observed_xyz, np.float64)
    out = np.full(len(v), GENERATED, np.uint8)
    if len(observed):
        dist, _ = cKDTree(observed).query(v, k=1, distance_upper_bound=tol * 1.0001)
        near = np.isfinite(dist)
    else:
        # No measured points means nothing can be OBSERVED, but the volume can still prove that a
        # vertex lies in space a camera saw through, so CONFLICT labelling must still run.
        near = np.zeros(len(v), bool)
    out[near] = OBSERVED
    out[~near & (vol.label_at(v) == FREE)] = CONFLICT
    return out


def write_provenance_ply(path: Path, vertices: np.ndarray, faces: np.ndarray, rgb: np.ndarray,
                         provenance: np.ndarray) -> Path:
    """Binary PLY with float64 xyz, rgb (generated vertices tinted magenta, conflicts red) and a `provenance`
    uchar per vertex (0 observed, 1 generated, 2 conflict)."""
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64).reshape(-1, 3)
    c = np.asarray(rgb, np.float64).copy()
    c[provenance == GENERATED] = 0.45 * c[provenance == GENERATED] + 0.55 * np.array([235.0, 60.0, 200.0])
    c[provenance == CONFLICT] = [230.0, 30.0, 30.0]
    header = "\n".join(["ply", "format binary_little_endian 1.0", "comment vid2sfm completion provenance",
                        "comment provenance 0 observed, 1 generated, 2 generated in observed-free space",
                        f"element vertex {len(v)}", "property double x", "property double y", "property double z",
                        "property uchar red", "property uchar green", "property uchar blue",
                        "property uchar provenance", f"element face {len(f)}",
                        "property list uchar int vertex_indices", "end_header"]) + "\n"
    vr = np.empty(len(v), dtype=[("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("r", "u1"), ("g", "u1"), ("b", "u1"),
                                  ("p", "u1")])
    vr["x"], vr["y"], vr["z"] = v[:, 0], v[:, 1], v[:, 2]
    cc = np.clip(np.round(c), 0, 255).astype(np.uint8)
    vr["r"], vr["g"], vr["b"], vr["p"] = cc[:, 0], cc[:, 1], cc[:, 2], provenance
    fr = np.empty(len(f), dtype=[("n", "u1"), ("i", "<i4", (3,))])
    fr["n"], fr["i"] = 3, f
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(vr.tobytes())
        fh.write(fr.tobytes())
    return path


def _find_result_mesh(result_dir: Path) -> Optional[Path]:
    cands = [p for p in result_dir.rglob("*") if p.is_file() and p.suffix.lower() in MESH_SUFFIXES]
    if not cands:
        return None
    return max(cands, key=lambda p: (MESH_SUFFIXES.index(p.suffix.lower()) * -1, p.stat().st_size))


def run_completion_tool(template: str, pkg: Path, vol: ObservationVolume, observed_xyz: np.ndarray,
                        cancel: Optional[CancelToken] = None, log: Optional[LogFn] = None,
                        tol: Optional[float] = None) -> Dict[str, object]:
    """Run a completion command template and label what it adds.  Placeholders: {package} {volume} {surface}
    {frames} {transforms} {output} {python}."""
    out = pkg / "result"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    subs = {"package": str(pkg), "volume": str(pkg / "observation_volume.npz"),
            "surface": str(pkg / "scan_surface.ply"), "frames": str(pkg / "frames"),
            "transforms": str(pkg / "frames" / "transforms.json"), "output": str(out), "python": sys.executable}
    cmd = split_command_template(template, **subs)
    run_preemptible(cmd, cancel, on_log=log)
    mesh_path = _find_result_mesh(out)
    if mesh_path is None:
        raise RuntimeError(f"completion tool wrote no mesh ({', '.join(MESH_SUFFIXES)}) into {out}")
    v, f, rgb = load_mesh(mesh_path)
    stats = label_and_write(v, f, rgb, observed_xyz, vol, pkg / "completed_provenance.ply", tol, log)
    return {"tool_output": str(mesh_path), **stats}


def load_mesh(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(vertices float64, faces int64, per-vertex rgb uint8; grey when the mesh has no vertex colours)."""
    import trimesh  # type: ignore

    geo = trimesh.load(path, force="mesh", process=False)
    v = np.asarray(geo.vertices, np.float64)
    f = np.asarray(getattr(geo, "faces", np.zeros((0, 3))), np.int64)
    try:
        rgb = np.asarray(geo.visual.vertex_colors)[:, :3]
    except Exception:  # noqa: BLE001 - texture-only or colourless meshes
        rgb = np.full((len(v), 3), 180, np.uint8)
    if len(rgb) != len(v):
        rgb = np.full((len(v), 3), 180, np.uint8)
    return v, f, np.asarray(rgb, np.uint8)


def label_and_write(v: np.ndarray, f: np.ndarray, rgb: np.ndarray, observed_xyz: np.ndarray,
                    vol: ObservationVolume, out_path: Path, tol: Optional[float] = None,
                    log: Optional[LogFn] = None) -> Dict[str, object]:
    """Label a world-frame completed mesh per vertex and write it as a provenance PLY."""
    prov = label_provenance(v, observed_xyz, vol, tol)
    labelled = write_provenance_ply(out_path, v, f, rgb, prov)
    n = max(1, len(v))
    stats = {"labelled_mesh": str(labelled), "vertices": int(len(v)),
             "faces": int(len(f)),
             "observed_fraction": round(float(np.sum(prov == OBSERVED)) / n, 4),
             "generated_fraction": round(float(np.sum(prov == GENERATED)) / n, 4),
             "conflict_fraction": round(float(np.sum(prov == CONFLICT)) / n, 4),
             "tolerance": float(2.0 * vol.voxel_size if tol is None else tol),
             "note": "generated geometry is a learned guess, not a measurement; the measured model is unchanged"}
    if log:
        log(f"[COMPLETION] {len(v):,} vertices: {100 * stats['observed_fraction']:.1f}% observed, "
            f"{100 * stats['generated_fraction']:.1f}% generated, {100 * stats['conflict_fraction']:.1f}% in "
            f"observed-free space -> {labelled}")
    return stats


def complete_scene(store: MutableSceneStore, out_dir: Path, template: str = "", resolution: int = 128,
                   n_frames: int = 32, cancel: Optional[CancelToken] = None,
                   log: Optional[LogFn] = None) -> Dict[str, object]:
    pkg, vol, surf = write_completion_package(store, out_dir, resolution, n_frames, log)
    info: Dict[str, object] = {"package": str(pkg), "grid_shape": list(vol.labels.shape),
                               "voxel_size": vol.voxel_size, "counts": vol.counts()}
    if template:
        info["result"] = run_completion_tool(template, pkg, vol, surf, cancel, log)
    return info


def read_observation_volume(npz_path: Path) -> ObservationVolume:
    d = np.load(npz_path)
    return ObservationVolume(d["labels"], d["origin"], float(d["voxel_size"]))


__all__: Sequence[str] = ("UNKNOWN", "FREE", "OCCUPIED", "OBSERVED", "GENERATED", "CONFLICT", "ObservationVolume",
                          "observed_surface_samples", "build_observation_volume", "write_completion_package",
                          "label_provenance", "write_provenance_ply", "run_completion_tool", "complete_scene",
                          "read_observation_volume", "opengl_c2w", "sample_mesh_surface", "load_mesh",
                          "label_and_write")
