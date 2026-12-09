# SPDX-License-Identifier: Apache-2.0
"""SDFleap meshing: a ready-to-run scan from the vid2sfm model, and the returned mesh checked and labelled.

SDFleap (Chelak et al., arXiv 2612.08739; github.com/ilia-chelak/SDFleap) turns a COLMAP scan into a sharp mesh.
Depth Anything 3 predicts per-view depth conditioned on the COLMAP poses; the depths are fused, observed free space
is carved and screened Poisson (with an envelope) gives a watertight start; an instant-NGP NeuS SDF pretrained on
it is refined photometrically.  Its `images_to_colmap.py` would re-run COLMAP from scratch; vid2sfm's model is
better conditioned (keyframe gate, two-motion segmentation, rolling-shutter-aware BA, optional known intrinsics),
so this module writes the scan SDFleap reads directly:

    <output>/sdfleap/scan/images/      undistorted keyframes (RGBA with the object mask as alpha in turntable mode)
    <output>/sdfleap/scan/sparse/0/    TEXT COLMAP model, ONE shared PINHOLE camera (SDFleap rejects anything else)
    <output>/sdfleap/scan.json         what was written, the config to use and the command line

SDFleap accepts only one distortion-free camera.  pycolmap's undistorter removes the lens model; frames whose
undistorted intrinsics still differ (per-frame focal "breathing") are resampled to a common camera with the exact
pinhole homography K K_i^-1, and their 2D observations moved with it.  The poses are unchanged, so SDFleap's mesh
comes back in the SfM frame.

`import_sdfleap` measures how well the mesh agrees with the SfM points and labels every vertex against the
observation volume: Poisson closes the surface everywhere, including where no camera looked, and those parts are a
guess.  Licence: SDFleap's code is under the NVIDIA Source Code License for instant-ngp (non-commercial research and
evaluation only); it needs Linux (or WSL2), CUDA 12.8 and about 24 GB of GPU memory with its default settings.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .completion import MIN_SURFACE_AGREEMENT, label_and_write, load_mesh, sample_mesh_surface, write_completion_package
from .geometry import params_to_full
from .scene import MutableSceneStore

LogFn = Callable[[str], None]

SDFLEAP_LICENCE = "NVIDIA Source Code License (instant-ngp): non-commercial research and evaluation only"
SDFLEAP_COMMAND = "python scripts/reconstruct.py --scan {scan} --config configs/{config} --out {out}"


# --------------------------------------------------------------------------- COLMAP text model

def read_text_model(sparse: Path) -> Tuple[Dict[int, Tuple[str, int, int, np.ndarray]], List[List[str]], List[str]]:
    """(cameras {id: (model, w, h, params)}, images [[pose fields...], [point2D fields...]] pairs, points3D lines)."""
    cams: Dict[int, Tuple[str, int, int, np.ndarray]] = {}
    for line in (sparse / "cameras.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            f = line.split()
            cams[int(f[0])] = (f[1], int(f[2]), int(f[3]), np.array([float(x) for x in f[4:]]))
    lines = [ln for ln in (sparse / "images.txt").read_text().splitlines() if not ln.startswith("#")]
    pairs: List[List[str]] = []
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        pairs.append([lines[i], lines[i + 1] if i + 1 < len(lines) else ""])
        i += 2
    pts = [ln for ln in (sparse / "points3D.txt").read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    return cams, pairs, pts


def pinhole_k(model: str, params: np.ndarray) -> np.ndarray:
    if model == "PINHOLE":
        fx, fy, cx, cy = params[:4]
    elif model == "SIMPLE_PINHOLE":
        fx = fy = params[0]
        cx, cy = params[1:3]
    else:
        raise ValueError(f"expected an undistorted (PINHOLE) camera, got {model}")
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def common_camera(cams: Dict[int, Tuple[str, int, int, np.ndarray]]) -> Tuple[np.ndarray, int, int]:
    """One camera every frame can be resampled to without empty borders: the largest focal lengths (narrowest
    field of view), the median principal point, the most common image size."""
    Ks = {cid: pinhole_k(m, p) for cid, (m, w, h, p) in cams.items()}
    sizes = [(w, h) for (_m, w, h, _p) in cams.values()]
    w, h = max(set(sizes), key=sizes.count)
    K = np.eye(3)
    K[0, 0] = max(k[0, 0] for k in Ks.values())
    K[1, 1] = max(k[1, 1] for k in Ks.values())
    K[0, 2] = float(np.median([k[0, 2] for k in Ks.values()]))
    K[1, 2] = float(np.median([k[1, 2] for k in Ks.values()]))
    return K, w, h


def write_single_camera_model(src: Path, dst: Path, K: np.ndarray, w: int, h: int,
                              homographies: Dict[int, np.ndarray]) -> Dict[str, int]:
    """Rewrite a TEXT model with every image on camera 1 (PINHOLE K, w x h) and its 2D points moved by the image's
    camera homography (identity when it already matches)."""
    cams, pairs, pts = read_text_model(src)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "cameras.txt").write_text(
        "# Camera list with one line of data per camera:\n#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        f"1 PINHOLE {w} {h} {K[0, 0]:.12g} {K[1, 1]:.12g} {K[0, 2]:.12g} {K[1, 2]:.12g}\n")
    out = ["# Image list with two lines of data per image:",
           "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
           "#   POINTS2D[] as (X, Y, POINT3D_ID)"]
    for pose, obs in pairs:
        f = pose.split()
        cam_id = int(f[8])
        H = homographies.get(cam_id, np.eye(3))
        f[8] = "1"
        out.append(" ".join(f))
        o = obs.split()
        if len(o) >= 3 and not np.allclose(H, np.eye(3)):
            a = np.array(o, dtype=object).reshape(-1, 3)
            xy = np.column_stack([a[:, 0].astype(float), a[:, 1].astype(float), np.ones(len(a))]) @ H.T
            xy = xy[:, :2] / xy[:, 2:3]
            o = [tok for (x, y), pid in zip(xy, a[:, 2]) for tok in (f"{x:.6f}", f"{y:.6f}", str(pid))]
        out.append(" ".join(o))
    (dst / "images.txt").write_text("\n".join(out) + "\n")
    (dst / "points3D.txt").write_text(
        "# 3D point list with one line of data per point:\n"
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n" + "\n".join(pts) + "\n")
    return {"cameras_in": len(cams), "images": len(pairs), "points": len(pts)}


# --------------------------------------------------------------------------- export

def _alpha_for(store: MutableSceneStore, image_name: str, rgba_dir: Path, K_new: np.ndarray, w: int,
               h: int) -> Optional[np.ndarray]:
    """The turntable object mask of one keyframe, undistorted into the scan's camera (nearest neighbour)."""
    import cv2

    cut = rgba_dir / image_name
    if not cut.is_file():
        return None
    a = cv2.imread(str(cut), cv2.IMREAD_UNCHANGED)
    if a is None or a.ndim != 3 or a.shape[2] != 4:
        return None
    im = next(i for i in store.images.values() if i.name == image_name)
    cam = store.cameras[im.camera_id]
    full, _ = params_to_full(cam.model_id, cam.params, cam.width, cam.height)
    K = np.array([[full[0], 0, full[2]], [0, full[1], full[3]], [0, 0, 1]])
    mx, my = cv2.initUndistortRectifyMap(K, full[[4, 5, 6, 7, 8, 9, 10, 11]], None, K_new, (w, h), cv2.CV_32FC1)
    return cv2.remap(a[:, :, 3], mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def export_sdfleap_scan(store: MutableSceneStore, out_dir: Path, masks: str = "auto", config: str = "",
                        log: Optional[LogFn] = None) -> Dict[str, object]:
    """Write <out>/sdfleap/scan (see the module docstring).  `masks`: auto (use the turntable masks when present),
    on, off.  `config`: an SDFleap config name; default object_masked.json with masks, object_womask.json for a
    turntable without masks, large.json otherwise."""
    import cv2
    import pycolmap

    out_dir = Path(out_dir)
    work = out_dir / "sdfleap"
    undist, scan = work / "_undistorted", work / "scan"
    for d in (undist, scan):
        if d.exists():
            shutil.rmtree(d)
    undist.mkdir(parents=True)
    pycolmap.undistort_images(str(undist), str(out_dir / "sparse"), str(out_dir / "_work" / "keyframes"),
                              output_type="COLMAP")
    text = work / "_undistorted_text"
    if text.exists():
        shutil.rmtree(text)
    text.mkdir()
    pycolmap.Reconstruction(str(undist / "sparse")).write_text(str(text))
    cams, pairs, _ = read_text_model(text)
    K, w, h = common_camera(cams)
    Hs = {cid: K @ np.linalg.inv(pinhole_k(m, p)) for cid, (m, _w, _h, p) in cams.items()}
    resampled = sum(1 for cid, (m, cw, ch, p) in cams.items()
                    if not (np.allclose(Hs[cid], np.eye(3), atol=1e-9) and (cw, ch) == (w, h)))
    stats = write_single_camera_model(text, scan / "sparse" / "0", K, w, h, Hs)

    rgba_dir = out_dir / "_work" / "masks" / "rgba_cutouts"
    use_masks = masks == "on" or (masks == "auto" and rgba_dir.is_dir() and any(rgba_dir.iterdir()))
    if masks == "on" and not rgba_dir.is_dir():
        raise FileNotFoundError(f"no turntable masks at {rgba_dir}")
    (scan / "images").mkdir(parents=True)
    masked = 0
    for pose, _obs in pairs:
        f = pose.split()
        cid, name = int(f[8]), " ".join(f[9:])
        img = cv2.imread(str(undist / "images" / name), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"undistorted image {name} is missing")
        if resampled and not (np.allclose(Hs[cid], np.eye(3), atol=1e-9) and img.shape[1::-1] == (w, h)):
            img = cv2.warpPerspective(img, Hs[cid], (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        dst = scan / "images" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if use_masks:
            if Path(name).suffix.lower() != ".png":
                raise ValueError(f"{name}: masked images must be PNG for the alpha channel")
            alpha = _alpha_for(store, name, rgba_dir, K, w, h)
            if alpha is None:  # SDFleap needs RGBA throughout; an unmasked frame counts as all object
                alpha = np.full(img.shape[:2], 255, np.uint8)
            else:
                masked += 1
            img = np.dstack([img, alpha])
        cv2.imwrite(str(dst), img)
    cfg = config or ("object_masked.json" if use_masks and masked else
                     "object_womask.json" if store.turntable_detected else "large.json")
    doc = {"scan": str(scan), "config": cfg, "images": stats["images"], "points": stats["points"],
           "camera": {"model": "PINHOLE", "width": w, "height": h,
                      "params": [K[0, 0], K[1, 1], K[0, 2], K[1, 2]]},
           "cameras_merged": stats["cameras_in"], "frames_resampled_to_common_camera": resampled,
           "masked_images": masked, "frame": "SfM frame of <output>/sparse (poses unchanged)",
           "unit": store.unit_name, "licence": SDFLEAP_LICENCE,
           "command": SDFLEAP_COMMAND.format(scan=scan.as_posix(), config=cfg, out=(work / "result").as_posix()),
           "notes": ["rolling-shutter models are exported at the mid-row pose; SDFleap assumes a global shutter"]}
    (work / "scan.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    shutil.rmtree(text, ignore_errors=True)
    if log:
        log(f"[SDFLEAP] scan: {stats['images']} images, one PINHOLE camera {w}x{h} ({stats['cameras_in']} merged, "
            f"{resampled} resampled), {masked} masked; config {cfg} -> {scan}")
    return doc


# --------------------------------------------------------------------------- import

def surface_agreement(points: np.ndarray, vertices: np.ndarray, faces: np.ndarray, tol: float,
                      n_samples: int = 400_000) -> Dict[str, float]:
    """Distances from SfM points to a mesh (dense surface samples): fraction within `tol`, median, 90th pct."""
    from scipy.spatial import cKDTree

    smp, _, _ = sample_mesh_surface(vertices, faces, n_samples)
    if not len(smp):
        smp = np.asarray(vertices, np.float64)
    d, _ = cKDTree(smp).query(np.asarray(points, np.float64), k=1)
    return {"within_tolerance": round(float(np.mean(d <= tol)), 4), "median": float(np.median(d)),
            "p90": float(np.percentile(d, 90)), "tolerance": float(tol), "points": int(len(d))}


def import_sdfleap(store: MutableSceneStore, out_dir: Path, mesh_path: Path, resolution: int = 128,
                   min_agreement: float = MIN_SURFACE_AGREEMENT, log: Optional[LogFn] = None) -> Dict[str, object]:
    """Check SDFleap's mesh against the SfM points and label each vertex observed / generated / conflict."""
    out_dir = Path(out_dir)
    pkg, vol, surf = write_completion_package(store, out_dir, resolution, 0, log)
    v, f, rgb = load_mesh(Path(mesh_path))
    xyz, _ = store.sparse_arrays()
    agree = surface_agreement(xyz, v, f, 2.0 * vol.voxel_size)
    info: Dict[str, object] = {"mesh": str(mesh_path), "agreement": agree, "licence": SDFLEAP_LICENCE}
    if agree["within_tolerance"] < min_agreement:
        info["status"] = "rejected"
        info["reason"] = (f"only {100 * agree['within_tolerance']:.0f}% of SfM points lie within "
                          f"{agree['tolerance']:.3g} of the mesh; is it in this model's frame?")
        if log:
            log(f"[SDFLEAP] {info['reason']}")
        return info
    stats = label_and_write(v, f, rgb, surf, vol, out_dir / "sdfleap" / "mesh_provenance.ply", None, log)
    if log:
        log(f"[SDFLEAP] {100 * agree['within_tolerance']:.1f}% of SfM points within {agree['tolerance']:.3g} "
            f"(median {agree['median']:.3g})")
    return {"status": "done", **info, **stats}


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    from .grog3d import load_output_store

    p = argparse.ArgumentParser(prog="python -m vid2sfm.sdfleap",
                                description="SDFleap meshing from a vid2sfm model: export the scan, import the mesh.")
    sub = p.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("export")
    pe.add_argument("output")
    pe.add_argument("--masks", choices=("auto", "on", "off"), default="auto")
    pe.add_argument("--config", default="")
    pi = sub.add_parser("import")
    pi.add_argument("output")
    pi.add_argument("mesh")
    pi.add_argument("--resolution", type=int, default=128)
    a = p.parse_args(argv)
    store = load_output_store(Path(a.output))
    if a.cmd == "export":
        print(json.dumps(export_sdfleap_scan(store, Path(a.output), a.masks, a.config, log=print), indent=1))
        return 0
    res = import_sdfleap(store, Path(a.output), Path(a.mesh), a.resolution, log=print)
    print(json.dumps(res, indent=1, default=str))
    return 0 if res["status"] == "done" else 2


__all__: Sequence[str] = ("SDFLEAP_LICENCE", "read_text_model", "pinhole_k", "common_camera",
                          "write_single_camera_model", "export_sdfleap_scan", "surface_agreement", "import_sdfleap",
                          "main")

if __name__ == "__main__":
    raise SystemExit(main())
