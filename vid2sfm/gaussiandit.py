# SPDX-License-Identifier: Apache-2.0
"""GaussianDiT scene completion: a metric, gravity-aligned 3DGS scene and an observation-driven known mask.

GaussianDiT (Yang et al., arXiv 2612.02454; github.com/GaussianDiT/GaussianDiT, MIT code) generates and completes
indoor 3D Gaussian scenes.  A VAE encodes the scene into one latent per 32 cm cell of a fixed metric lattice; a
rectified-flow transformer denoises one token per 64 cm block (2x2x2 cells), holding "known" tokens at their
encoded values.  Its own tools only offer two synthetic masks (a half-plane or a box); the sampler itself takes
any boolean mask over tokens.

What vid2sfm knows and GaussianDiT needs:

1. **A metric, gravity-aligned frame.**  The lattice is metric (metres, z up, floor at z = -1.28 m, xy box centred
   on 0).  Gravity comes from the cameras' up vectors refined by a RANSAC floor plane; scale comes from a metric
   reconstruction, an explicit metres-per-unit, or an assumed camera height above the floor.  The export applies
   GaussianDiT's own translation rule, so its store conversion leaves the coordinates unchanged.
2. **Which tokens were actually observed.**  The observation volume (vid2sfm.completion) is resampled onto the
   32 cm lattice; `known_token_mask` turns it into GaussianDiT's per-token mask after tokenisation.  Seen-through
   empty blocks stay known (and therefore void), so the generator only fills space no camera saw.
3. **Provenance.**  The completed splats are mapped back to the SfM frame and labelled per Gaussian as observed,
   generated, or generated in space the cameras saw as empty.

Package layout (``<output>/completion/gaussiandit/``)::

    scene.ply          degree-0 3DGS PLY in GaussianDiT's evaluation frame (metres)
    cells.npz          cells32 int32 [K,3] lattice cells; unknown, free, occupied float32 [K] label fractions
    transform.json     Sim(3) SfM -> evaluation frame and back; lattice constants; how scale and gravity were found

Status (December 2026): GaussianDiT's weights are announced for the end of December 2026, and its public
repository lacks the ``gaussiandit.data`` package that its VAE codec imports (its ``.gitignore`` rule ``data/``
also matches ``src/gaussiandit/data/``), so scenes cannot be encoded with the released code yet.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from .completion import ObservationVolume, label_provenance, write_completion_package
from .geometry import qvec_to_rotmat, rotmat_to_qvec
from .scene import MutableSceneStore

LogFn = Callable[[str], None]

ORIGIN = np.array([-5.12, -5.12, -1.28])   # GaussianDiT lattice origin, evaluation frame (metres)
CELL = 0.32                                # VAE latent cell
FLOOR_Z = -1.28                            # lowest Gaussian goes here
SUBS = np.stack(np.meshgrid(*(np.arange(2),) * 3, indexing="ij"), -1).reshape(8, 3)  # sub-cell order (x, y, z) bits
SH_C0 = 0.28209479177387814
UNIT_TO_METRES = {"m": 1.0, "metre": 1.0, "meter": 1.0, "cm": 0.01, "mm": 0.001, "um": 1e-6, "in": 0.0254,
                  "ft": 0.3048}


# --------------------------------------------------------------------------- 3DGS PLY

def read_3dgs_ply(path: Path) -> Dict[str, np.ndarray]:
    """Standard 3DGS PLY -> means, scales (linear), quats (wxyz, normalised), colors (SH DC, 0..1), opacities."""
    from plyfile import PlyData  # type: ignore

    v = PlyData.read(str(path))["vertex"].data
    names = v.dtype.names
    q = np.column_stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]]).astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    g = {"means": np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float64),
         "scales": np.exp(np.column_stack([v["scale_0"], v["scale_1"], v["scale_2"]]).astype(np.float64)),
         "quats": q,
         "colors": np.clip(0.5 + SH_C0 * np.column_stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]]), 0, 1),
         "opacities": 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], np.float64)))}
    rest = sorted((n for n in names if n.startswith("f_rest_")), key=lambda n: int(n.split("_")[-1]))
    if rest:
        g["f_rest"] = np.column_stack([v[n] for n in rest]).astype(np.float32)
    if "provenance" in names:
        g["provenance"] = np.asarray(v["provenance"], np.uint8)
    return g


def write_3dgs_ply(path: Path, g: Dict[str, np.ndarray], extra_uchar: Optional[Dict[str, np.ndarray]] = None) -> Path:
    """Degree-0 3DGS PLY (log scales, logit opacity, SH DC; the layout GaussianDiT writes), keeping f_rest when
    present, plus optional uchar properties such as `provenance` (viewers ignore unknown properties)."""
    n = len(g["means"])
    rest = g.get("f_rest")
    fields = [(k, "<f4") for k in ("x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2")]
    if rest is not None:
        fields += [(f"f_rest_{i}", "<f4") for i in range(rest.shape[1])]
    fields += [(k, "<f4") for k in ("opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")]
    extra_uchar = extra_uchar or {}
    fields += [(k, "u1") for k in extra_uchar]
    rec = np.zeros(n, dtype=fields)
    m = np.asarray(g["means"], np.float64)
    rec["x"], rec["y"], rec["z"] = m[:, 0], m[:, 1], m[:, 2]
    dc = (np.clip(np.asarray(g["colors"], np.float64), 0, 1) - 0.5) / SH_C0
    rec["f_dc_0"], rec["f_dc_1"], rec["f_dc_2"] = dc[:, 0], dc[:, 1], dc[:, 2]
    if rest is not None:
        for i in range(rest.shape[1]):
            rec[f"f_rest_{i}"] = rest[:, i]
    a = np.clip(np.asarray(g["opacities"], np.float64), 1e-6, 1 - 1e-6)
    rec["opacity"] = np.log(a / (1 - a))
    ls = np.log(np.maximum(np.asarray(g["scales"], np.float64), 2.0 ** -24))
    rec["scale_0"], rec["scale_1"], rec["scale_2"] = ls[:, 0], ls[:, 1], ls[:, 2]
    q = np.asarray(g["quats"], np.float64)
    rec["rot_0"], rec["rot_1"], rec["rot_2"], rec["rot_3"] = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    for k, val in extra_uchar.items():
        rec[k] = val
    header = ["ply", "format binary_little_endian 1.0", "comment vid2sfm 3DGS", f"element vertex {n}"]
    header += [f"property {'float' if t == '<f4' else 'uchar'} {k}" for k, t in fields] + ["end_header"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        fh.write(rec.tobytes())
    return path


def points_to_gaussians(xyz: np.ndarray, rgb: np.ndarray, k: int = 4, opacity: float = 0.9) -> Dict[str, np.ndarray]:
    """Isotropic Gaussians at measured points: radius half the mean distance to the k nearest neighbours."""
    from scipy.spatial import cKDTree

    xyz = np.asarray(xyz, np.float64)
    d, _ = cKDTree(xyz).query(xyz, k=min(k + 1, len(xyz)))
    r = 0.5 * (d[:, 1:].mean(1) if d.ndim == 2 and d.shape[1] > 1 else np.full(len(xyz), 1e-3))
    r = np.clip(r, np.percentile(r, 1), np.percentile(r, 99))
    c = np.asarray(rgb, np.float64)
    c = c / 255.0 if c.max(initial=0) > 1.0 else c
    return {"means": xyz, "scales": np.repeat(r[:, None], 3, 1), "quats": np.tile([1.0, 0, 0, 0], (len(xyz), 1)),
            "colors": c, "opacities": np.full(len(xyz), opacity)}


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = np.moveaxis(np.atleast_2d(a), -1, 0)
    w2, x2, y2, z2 = np.moveaxis(np.atleast_2d(b), -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def transform_gaussians(g: Dict[str, np.ndarray], s: float, R: np.ndarray, t: np.ndarray) -> Dict[str, np.ndarray]:
    """X' = s R X + t applied to means, scales and orientations."""
    out = dict(g)
    out["means"] = s * np.asarray(g["means"], np.float64) @ R.T + t
    out["scales"] = np.asarray(g["scales"], np.float64) * s
    out["quats"] = _quat_mul(np.asarray(rotmat_to_qvec(R), np.float64)[None], np.asarray(g["quats"], np.float64))
    return out


# --------------------------------------------------------------------------- metric, gravity-aligned frame

def camera_up_vectors(store: MutableSceneStore) -> np.ndarray:
    """World direction of each camera's image-up (-y in the COLMAP camera frame)."""
    return np.array([qvec_to_rotmat(im.qvec).T @ np.array([0.0, -1.0, 0.0]) for im in store.images.values()])


def fit_floor(points: np.ndarray, up0: np.ndarray, cam_heights: np.ndarray, max_refine_deg: float = 3.0,
              min_share: float = 0.05) -> Tuple[np.ndarray, float, int]:
    """Floor below the cameras: the LOWEST height band along `up0` holding at least `min_share` of the busiest
    band's points (desks and shelves are horizontal and large too, so "most points" is not the floor).  The band's
    plane normal replaces `up0` only if within `max_refine_deg` of it.  Returns (up, offset along up, points)."""
    h_all = points @ up0
    below = points[h_all < np.median(cam_heights)]
    if len(below) < 3:
        return up0, float(np.min(h_all)) if len(h_all) else 0.0, 0
    h = below @ up0
    tol = 0.01 * (float(np.ptp(points, axis=0).max()) or 1.0)
    edges = np.arange(h.min(), h.max() + 2 * tol, tol)
    counts, _ = np.histogram(h, edges)
    floor_bin = int(np.argmax(counts >= max(3, min_share * counts.max())))
    centre = 0.5 * (edges[floor_bin] + edges[floor_bin + 1])
    P = below[np.abs(h - centre) < tol]
    up, d = up0, float(np.median(P @ up0))
    for band in (tol, tol / 4):  # least-squares plane, then again on a tighter band around it
        Q = below[np.abs(below @ up - d) < band]
        if len(Q) < 3:
            break
        c = Q.mean(0)
        _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
        n2 = vt[2] if vt[2] @ up0 > 0 else -vt[2]
        if n2 @ up0 < np.cos(np.radians(max_refine_deg)):
            break
        up, d = n2, float(n2 @ c)
    return up, d, int(len(P))


def _rotation_to_z(up: np.ndarray, x_hint: np.ndarray) -> np.ndarray:
    z = up / np.linalg.norm(up)
    x = x_hint - (x_hint @ z) * z
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(z, [1.0, 0, 0]) if abs(z[0]) < 0.9 else np.cross(z, [0, 1.0, 0])
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])  # rows: new axes in old coordinates


def metric_gravity_frame(store: MutableSceneStore, points: np.ndarray, metres_per_unit: Optional[float] = None,
                         camera_height_m: Optional[float] = None) -> Tuple[float, np.ndarray, np.ndarray, Dict[str, object]]:
    """(s, R, t, info) with X_eval = s R X + t before GaussianDiT's translation: metres, z along gravity, the
    floor plane at z = 0, x along the floor's principal axis.  Scale, in order of preference: an explicit
    `metres_per_unit`; the store's metric unit; `camera_height_m` / median camera height above the floor."""
    centres = store.camera_centers()
    if store.up_axis == "+Z":
        up0, how = np.array([0.0, 0.0, 1.0]), "canonical turntable frame (+Z)"
    else:
        # Hand-held capture keeps the image x axis roughly level while the camera pitches freely, so gravity is
        # the direction most orthogonal to every camera's x axis; the mean image-up only fixes its sign.
        rights = np.array([qvec_to_rotmat(im.qvec).T @ np.array([1.0, 0.0, 0.0]) for im in store.images.values()])
        ups = camera_up_vectors(store)
        _, sv, vt = np.linalg.svd(rights, full_matrices=False)
        mean_up = ups.mean(0)
        if len(rights) >= 2 and sv[1] > 0.2 * sv[0]:
            up0 = vt[-1]
        else:  # x axes (nearly) all parallel: gravity is only known to lie in their normal plane
            up0 = mean_up - (mean_up @ vt[0]) * vt[0]
        if up0 @ mean_up < 0:
            up0 = -up0
        up0 /= np.linalg.norm(up0)
        roll = float(np.degrees(np.arcsin(np.clip(np.sqrt(np.mean((rights @ up0) ** 2)), 0, 1))))
        how = f"normal to {len(rights)} camera x axes (rms roll {roll:.1f} deg)"
    up, d, inl = fit_floor(points, up0, centres @ up0)
    tilt = float(np.degrees(np.arccos(np.clip(up @ up0, -1, 1))))
    cam_h = centres @ up - d
    info: Dict[str, object] = {"gravity": how, "floor_inliers": inl, "floor_vs_camera_up_deg": round(tilt, 2),
                               "camera_height_units_median": float(np.median(cam_h))}
    if metres_per_unit:
        s, info["scale_from"] = float(metres_per_unit), "explicit metres per unit"
    elif store.unit_name.lower() in UNIT_TO_METRES:
        s, info["scale_from"] = UNIT_TO_METRES[store.unit_name.lower()], f"metric reconstruction ({store.unit_name})"
    elif camera_height_m:
        if not np.median(cam_h) > 0:
            raise ValueError("cameras are not above the detected floor; cannot scale from camera height")
        s = float(camera_height_m) / float(np.median(cam_h))
        info["scale_from"] = f"assumed camera height {camera_height_m} m above the floor"
    else:
        raise ValueError("GaussianDiT's lattice is metric but this reconstruction is up to scale (Sim(3)): give "
                         "metres per unit, calibrate (--metric-scale / Studio Measure), or assume a camera height")
    flat = points - np.outer(points @ up, up)
    _, _, vt = np.linalg.svd(flat - flat.mean(0), full_matrices=False)
    R = _rotation_to_z(up, vt[0])
    t = -s * np.array([0.0, 0.0, d])  # floor plane -> z = 0 (R maps up to +z, so z' = s (up . X) - s d)
    info.update({"metres_per_unit": s, "up_world": up.tolist()})
    return s, R, t, info


def gaussiandit_translation(means: np.ndarray) -> np.ndarray:
    """GaussianDiT's store rule: xy bounding-box midpoint to 0, lowest Gaussian to z = -1.28 m."""
    lo, hi = means.min(0), means.max(0)
    return np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, FLOOR_Z - lo[2]])


# --------------------------------------------------------------------------- lattice cells and token mask

def lattice_cell_labels(vol: ObservationVolume, s: float, R: np.ndarray, t: np.ndarray,
                        samples_per_axis: int = 3) -> Dict[str, np.ndarray]:
    """Fractions of unknown / free / occupied space in every 32 cm lattice cell the volume covers, sampled on a
    regular sub-grid and looked up in the SfM-frame volume (eval frame X' = s R X + t)."""
    shape = np.array(vol.labels.shape)
    corners = vol.origin + np.stack(np.meshgrid(*[[0, n] for n in shape], indexing="ij"), -1).reshape(-1, 3) * vol.voxel_size
    ce = s * corners @ R.T + t
    lo = np.floor((ce.min(0) - ORIGIN) / CELL).astype(np.int64)
    hi = np.floor((ce.max(0) - ORIGIN) / CELL).astype(np.int64)
    cells = np.stack(np.meshgrid(*[np.arange(lo[i], hi[i] + 1) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    k = samples_per_axis
    off = (np.stack(np.meshgrid(*(np.arange(k),) * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) / k
    pts = ORIGIN + (cells[:, None, :] + off[None]) * CELL                      # eval frame
    world = ((pts.reshape(-1, 3) - t) @ R) / s                                 # back to SfM frame
    lab = vol.label_at(world).reshape(len(cells), -1)
    frac = {name: (lab == code).mean(1).astype(np.float32) for name, code in (("unknown", 0), ("free", 1), ("occupied", 2))}
    seen = frac["unknown"] < 1.0
    return {"cells32": cells[seen].astype(np.int32), **{n: f[seen] for n, f in frac.items()}}


def known_token_mask(blocks: np.ndarray, lo: np.ndarray, phase: Sequence[int], cells32: np.ndarray,
                     unknown: np.ndarray, max_unknown: float = 0.1) -> np.ndarray:
    """Per-token known mask for GaussianDiT's sampler.  Block b (``tokenize``'s block grid, box lower corner `lo`
    in lattice cells, `phase`) holds lattice cells lo + 2 b + sub - phase.  A token is known when at most
    `max_unknown` of its volume was never observed; cells outside the table count as unobserved."""
    blocks = np.asarray(blocks, np.int64)
    cells = 2 * blocks[:, None, :] + SUBS[None] - np.asarray(phase, np.int64)[None, None] + np.asarray(lo, np.int64)
    table = {tuple(c): float(u) for c, u in zip(np.asarray(cells32).tolist(), np.asarray(unknown).tolist())}
    unk = np.array([[table.get(tuple(c), 1.0) for c in row] for row in cells.tolist()])
    return unk.mean(1) <= max_unknown


# --------------------------------------------------------------------------- export / import

def _scene_gaussians(store: MutableSceneStore, out_dir: Path, surf: np.ndarray, surf_rgb: np.ndarray
                     ) -> Tuple[Dict[str, np.ndarray], str]:
    splat = Path(out_dir) / "splats" / "scene_3dgs.ply"
    if splat.is_file():
        return read_3dgs_ply(splat), str(splat)
    return points_to_gaussians(surf, surf_rgb), "measured surface samples as isotropic Gaussians"


def export_gaussiandit(store: MutableSceneStore, out_dir: Path, metres_per_unit: Optional[float] = None,
                       camera_height_m: Optional[float] = None, resolution: int = 128,
                       log: Optional[LogFn] = None) -> Dict[str, object]:
    from .completion import observed_surface_samples

    pkg, vol, surf = write_completion_package(store, out_dir, resolution, 0, log)
    _, surf_rgb = observed_surface_samples(store)
    s, R, t0, info = metric_gravity_frame(store, surf, metres_per_unit, camera_height_m)
    g, source = _scene_gaussians(store, out_dir, surf, surf_rgb)
    ge = transform_gaussians(g, s, R, t0)
    # Keep the observed room: inside the observation volume's robust extent, nothing below the floor.
    m = ge["means"]
    lo, hi = np.percentile(m, 0.5, axis=0), np.percentile(m, 99.5, axis=0)
    keep = np.all((m >= lo - 0.05) & (m <= hi + 0.05), axis=1) & (m[:, 2] >= -0.04)
    ge = {k: v[keep] for k, v in ge.items()}
    tg = gaussiandit_translation(ge["means"])
    ge["means"] = ge["means"] + tg
    t = t0 + tg
    work = pkg / "gaussiandit"
    write_3dgs_ply(work / "scene.ply", ge)
    cells = lattice_cell_labels(vol, s, R, t)
    np.savez_compressed(work / "cells.npz", **cells)
    room = np.ptp(ge["means"], axis=0)
    doc = {"sfm_to_eval": {"scale": s, "rotation": R.tolist(), "translation": t.tolist()},
           "convention": "X_eval = scale * rotation @ X_sfm + translation; metres, z up, floor at z = -1.28 m",
           "lattice": {"origin": ORIGIN.tolist(), "cell": CELL, "block": 2 * CELL}, "source": source,
           "gaussians": int(len(ge["means"])), "dropped_outside_room": int((~keep).sum()),
           "room_extent_m": [round(float(x), 3) for x in room], **info,
           "mask": "after tokenize(): batch['known'] = known_token_mask(tok['blocks'], scene.lo, tok['phase'], "
                   "cells['cells32'], cells['unknown'])",
           "cells_observed": int(len(cells["cells32"])),
           "status": "GaussianDiT weights unreleased and its gaussiandit.data package missing upstream (Dec 2026)"}
    (work / "transform.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    if log:
        log(f"[GAUSSIANDIT] {len(ge['means']):,} Gaussians, room {room[0]:.2f} x {room[1]:.2f} x {room[2]:.2f} m "
            f"({info['scale_from']}; floor fit {info['floor_inliers']} inliers, {info['floor_vs_camera_up_deg']} deg "
            f"from camera up); {len(cells['cells32']):,} observed 32 cm cells -> {work}")
    return {"package": str(work), **doc}


def import_gaussiandit(store: MutableSceneStore, out_dir: Path, ply: Path, resolution: int = 128,
                       log: Optional[LogFn] = None) -> Dict[str, object]:
    """Map a completed GaussianDiT scene (evaluation frame) back to the SfM frame and label each Gaussian."""
    work = Path(out_dir) / "completion" / "gaussiandit"
    tj = work / "transform.json"
    if not tj.is_file():
        raise FileNotFoundError(f"{tj} is missing: run export first")
    T = json.loads(tj.read_text(encoding="utf-8"))["sfm_to_eval"]
    s, R, t = float(T["scale"]), np.array(T["rotation"]), np.array(T["translation"])
    pkg, vol, surf = write_completion_package(store, out_dir, resolution, 0, log)
    g = read_3dgs_ply(Path(ply))
    gw = transform_gaussians(g, 1.0 / s, R.T, -(R.T @ t) / s)
    prov = label_provenance(gw["means"], surf, vol)
    out = write_3dgs_ply(work / "completed_provenance_3dgs.ply", gw, {"provenance": prov})
    n = max(1, len(prov))
    stats = {"labelled_splats": str(out), "gaussians": int(len(prov)),
             "observed_fraction": round(float(np.sum(prov == 0)) / n, 4),
             "generated_fraction": round(float(np.sum(prov == 1)) / n, 4),
             "conflict_fraction": round(float(np.sum(prov == 2)) / n, 4),
             "note": "generated Gaussians are a learned guess, not a measurement; the measured model is unchanged"}
    if log:
        log(f"[GAUSSIANDIT] {len(prov):,} Gaussians: {100 * stats['observed_fraction']:.1f}% observed, "
            f"{100 * stats['generated_fraction']:.1f}% generated, {100 * stats['conflict_fraction']:.1f}% in "
            f"observed-free space -> {out}")
    return stats


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    from .grog3d import load_output_store

    p = argparse.ArgumentParser(prog="python -m vid2sfm.gaussiandit",
                                description="GaussianDiT completion: export a metric, gravity-aligned 3DGS scene "
                                            "with an observation mask; import the completed scene.")
    sub = p.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("export")
    pe.add_argument("output")
    pe.add_argument("--metres-per-unit", type=float, default=None)
    pe.add_argument("--camera-height", type=float, default=None,
                    help="assumed camera height above the floor in metres, for an up-to-scale reconstruction")
    pe.add_argument("--resolution", type=int, default=128)
    pi = sub.add_parser("import")
    pi.add_argument("output")
    pi.add_argument("ply")
    pi.add_argument("--resolution", type=int, default=128)
    a = p.parse_args(argv)
    store = load_output_store(Path(a.output))
    if a.cmd == "export":
        res = export_gaussiandit(store, Path(a.output), a.metres_per_unit, a.camera_height, a.resolution, log=print)
        print(json.dumps({k: v for k, v in res.items() if k not in ("sfm_to_eval",)}, indent=1))
    else:
        print(json.dumps(import_gaussiandit(store, Path(a.output), Path(a.ply), a.resolution, log=print), indent=1))
    return 0


__all__: Sequence[str] = ("read_3dgs_ply", "write_3dgs_ply", "points_to_gaussians", "transform_gaussians",
                          "camera_up_vectors", "fit_floor", "metric_gravity_frame", "gaussiandit_translation",
                          "lattice_cell_labels", "known_token_mask", "export_gaussiandit", "import_gaussiandit", "main")

if __name__ == "__main__":
    raise SystemExit(main())
