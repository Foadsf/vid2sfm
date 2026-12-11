# SPDX-License-Identifier: Apache-2.0
"""Grog3D scene completion, grounded and checked against the SfM model.

Grog3D (Meta, huggingface.co/facebook/grog3d) turns a few unposed images into a complete scene mesh: VGGT-Omega
predicts points for the visible surfaces and a TRELLIS.2 flow model generates the rest.  Its mesh comes out in
the first image's camera frame (OpenCV axes) in VGGT-Omega's arbitrary units.

vid2sfm adds what Grog3D cannot know by itself:

1. view choice: the reference view sees the most SfM points; the others are picked greedily to cover the most
   points not yet seen.  Images are undistorted with the calibrated lens model, since VGGT-Omega assumes a
   pinhole camera;
2. registration, the best the run allows: a grounded run (vid2sfm.grog3d_vggt --ground gave Grog3D the SfM
   cameras) needs only its recorded scale; with VGGT-Omega's saved geometry, VGGT's 3D point at each SfM
   point's pixel pairs with it exactly and RANSAC + Umeyama fits the similarity without the mesh; otherwise the
   reference camera's SfM pose fixes the rotation and origin, the scale comes from SfM points along the
   reference view's rays and a trimmed Sim(3) ICP refines it.  The run is rejected unless most SfM points end up
   on the mesh;
3. provenance: each vertex is labelled observed, generated, or "generated in space a camera saw as empty",
   using the observation volume from vid2sfm.completion.

Code (github.com/facebookresearch/grog3d) and weights are under the FAIR Noncommercial Research License, so the
run needs --allow-noncommercial-weights.  Grog3D needs Linux and a GPU with at least 48 GB, so the command
template may wrap a remote call: it must leave Grog3D's output files in {output}.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .completion import (MIN_SURFACE_AGREEMENT, label_and_write, load_mesh, sample_mesh_surface,
                         write_completion_package)
from .geometry import params_to_full, qvec_to_rotmat
from .grog3d_vggt import correspondences, robust_similarity, umeyama, view_points
from .runtime import CancelToken, run_preemptible, split_command_template
from .scene import MutableSceneStore

LogFn = Callable[[str], None]

GROG3D_DEFAULT_CMD = "grog3d {images} --out {output}"
GROG3D_WEIGHT_LICENCE = "FAIR Noncommercial Research License"
GROG3D_RESULT_NAMES = ("single_repaired.ply", "single.ply")
_IMAGES_TOKEN = "\x00vid2sfm-images\x00"


def licence_check(allow_noncommercial: bool) -> Optional[str]:
    if allow_noncommercial:
        return None
    return (f"Grog3D weights are licensed '{GROG3D_WEIGHT_LICENCE}' (as is the bundled VGGT-Omega); "
            "pass --allow-noncommercial-weights to use them")


# --------------------------------------------------------------------------- view selection

def _observations(store: MutableSceneStore) -> Dict[int, set]:
    obs: Dict[int, set] = {iid: set() for iid in store.images}
    for pid, p in store.points3D.items():
        for iid in np.asarray(p.image_ids).tolist():
            if int(iid) in obs:
                obs[int(iid)].add(pid)
    return obs


def select_views(store: MutableSceneStore, n_views: int, reference: str = "") -> List[int]:
    """Image ids for Grog3D, reference first.  The reference is `reference` (an image name) or the image that
    sees the most SfM points.  The other views are added greedily, each covering the most points not yet seen,
    with ties going to the camera farthest from those already chosen.  Only images the reference's size
    qualify, since Grog3D needs all inputs the same size."""
    if not store.images:
        raise ValueError("no registered images")
    obs = _observations(store)
    by_name = {im.name: iid for iid, im in store.images.items()}
    by_base = {Path(im.name).name: iid for iid, im in store.images.items()}
    if reference:
        ref = by_name.get(reference, by_base.get(Path(reference).name))
        if ref is None:
            raise ValueError(f"reference image '{reference}' is not registered")
    else:
        ref = max(obs, key=lambda i: (len(obs[i]), -i))
    size = (store.cameras[store.images[ref].camera_id].width, store.cameras[store.images[ref].camera_id].height)
    pool = [i for i in store.images if i != ref
            and (store.cameras[store.images[i].camera_id].width,
                 store.cameras[store.images[i].camera_id].height) == size]
    centre = {i: -qvec_to_rotmat(im.qvec).T @ im.tvec for i, im in store.images.items()}
    chosen = [ref]
    covered = set(obs[ref])
    while pool and len(chosen) < max(1, n_views):
        def score(i: int) -> Tuple[int, float]:
            return len(obs[i] - covered), min(float(np.linalg.norm(centre[i] - centre[c])) for c in chosen)
        best = max(pool, key=score)
        chosen.append(best)
        covered |= obs[best]
        pool.remove(best)
    rest = sorted(chosen[1:], key=lambda i: store.images[i].name)
    return [ref] + rest


def write_views(store: MutableSceneStore, image_ids: Sequence[int], out_dir: Path) -> List[Path]:
    """Undistorted copies (same size and focal length) named `NN_<original>`, reference first."""
    import cv2

    src_dir = Path(store.keyframes_dir) if store.keyframes_dir else None
    if src_dir is None:
        raise RuntimeError("the scene has no keyframe directory; Grog3D needs the images")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    paths: List[Path] = []
    for k, iid in enumerate(image_ids):
        im = store.images[iid]
        src = src_dir / im.name
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"keyframe {src} is missing")
        cam = store.cameras[im.camera_id]
        full, exact = params_to_full(cam.model_id, cam.params, cam.width, cam.height)
        dist = full[[4, 5, 6, 7, 8, 9, 10, 11]]
        if exact and np.any(dist != 0):
            K = np.array([[full[0], 0, full[2]], [0, full[1], full[3]], [0, 0, 1]])
            img = cv2.undistort(img, K, dist)
        dst = out_dir / f"{k:02d}_{Path(im.name).stem}.png"
        cv2.imwrite(str(dst), img)
        paths.append(dst)
    return paths


# --------------------------------------------------------------------------- registration

def sfm_views(store: MutableSceneStore, image_ids: Sequence[int]) -> Dict[str, np.ndarray]:
    """What the VGGT driver needs about the chosen views, in view order: pinhole K of each undistorted view
    (COLMAP convention), image size, world-to-camera poses, and every SfM point a view observed."""
    first = store.cameras[store.images[image_ids[0]].camera_id]
    K, R, t, ov, op = [], [], [], [], []
    pids = list(store.points3D)
    index = {p: k for k, p in enumerate(pids)}
    for v, iid in enumerate(image_ids):
        im = store.images[iid]
        cam = store.cameras[im.camera_id]
        full, _ = params_to_full(cam.model_id, cam.params, cam.width, cam.height)
        K.append([[full[0], 0.0, full[2]], [0.0, full[1], full[3]], [0.0, 0.0, 1.0]])
        R.append(qvec_to_rotmat(im.qvec))
        t.append(np.asarray(im.tvec, np.float64))
    view_of = {int(iid): v for v, iid in enumerate(image_ids)}
    for p in pids:
        for iid in set(np.asarray(store.points3D[p].image_ids).tolist()):
            if int(iid) in view_of:
                ov.append(view_of[int(iid)])
                op.append(index[p])
    return {"K": np.array(K), "size": np.array([first.width, first.height]), "R": np.array(R), "t": np.array(t),
            "xyz": np.array([store.points3D[p].xyz for p in pids], np.float64).reshape(-1, 3),
            "obs_view": np.array(ov, np.int64), "obs_point": np.array(op, np.int64)}


def initial_scale(samples: np.ndarray, ref_points: np.ndarray, max_angle: float = 0.01) -> Tuple[float, int]:
    """Scale from mesh frame to the reference camera frame: median depth ratio of SfM points the reference view
    sees to the front-most mesh sample along the same ray.  Returns (scale, number of rays used)."""
    from scipy.spatial import cKDTree

    pts = ref_points[ref_points[:, 2] > 0]
    smp = samples[samples[:, 2] > 0]
    if not len(pts) or not len(smp):
        return float("nan"), 0
    d_s = np.linalg.norm(smp, axis=1)
    d_p = np.linalg.norm(pts, axis=1)
    tree = cKDTree(smp / d_s[:, None])
    k = min(32, len(smp))
    dist, idx = tree.query(pts / d_p[:, None], k=k, distance_upper_bound=max_angle)
    # cKDTree.query with k == 1 returns 1-D arrays; reshape to (N, k) explicitly — np.atleast_2d
    # would give (1, N) and collapse the per-point minimum across all points.
    dist, idx = np.asarray(dist).reshape(-1, k), np.asarray(idx).reshape(-1, k)
    hit = np.isfinite(dist)
    depth = np.where(hit, d_s[np.minimum(idx, len(smp) - 1)], np.inf).min(axis=1)
    ok = np.isfinite(depth) & (depth > 0)
    if not ok.any():
        return float("nan"), 0
    return float(np.median(d_p[ok] / depth[ok])), int(ok.sum())


def _rot_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def mesh_fit(samples: np.ndarray, s: float, R: np.ndarray, t: np.ndarray, points_cam: np.ndarray,
             ref_mask: np.ndarray, tol: float) -> Dict[str, object]:
    """How well SfM points (reference camera frame) lie on mesh samples placed by s R x + t."""
    from scipy.spatial import cKDTree

    d, _ = cKDTree(s * samples @ R.T + t).query(points_cam, k=1)
    return {"inlier_fraction": round(float(np.mean(d <= tol)), 4),
            "inlier_fraction_reference_view": round(float(np.mean(d[ref_mask] <= tol)) if ref_mask.any() else 0.0, 4),
            "median_residual": float(np.median(d)), "tolerance": float(tol), "points": int(len(points_cam))}


def register_mesh(vertices: np.ndarray, faces: np.ndarray, points_cam: np.ndarray, ref_mask: np.ndarray,
                  tol: float, iters: int = 40, trim: float = 0.8, n_samples: int = 200_000,
                  seed: int = 0, init: Optional[Tuple[float, np.ndarray, np.ndarray]] = None
                  ) -> Tuple[np.ndarray, Dict[str, object]]:
    """Similarity (4x4) taking the mesh frame to the reference camera frame, and fit statistics.  `points_cam`
    are SfM points in the reference camera frame; `ref_mask` marks the ones the reference view observed.
    ICP starts from `init` (s, R, t) when given, else from the reference pose and the ray-depth scale."""
    from scipy.spatial import cKDTree

    smp, _, _ = sample_mesh_surface(vertices, faces, n_samples, seed)
    if not len(smp):
        smp = np.asarray(vertices, np.float64)
    if init is None:
        s0, rays = initial_scale(smp, points_cam[ref_mask])
        info: Dict[str, object] = {"initial_scale": s0, "scale_rays": rays}
        if not np.isfinite(s0) or s0 <= 0:
            info.update({"accepted": False, "reason": "no SfM point of the reference view lies on a mesh ray"})
            return np.eye(4), info
        s, R, t = s0, np.eye(3), np.zeros(3)
    else:
        s, R, t = init
        info = {"initial_scale": float(s)}
    R_init = np.array(R, np.float64)
    prev = np.inf
    for _ in range(iters):
        cur = s * smp @ R.T + t
        d, j = cKDTree(cur).query(points_cam, k=1)
        keep = d <= np.quantile(d, trim)
        if keep.sum() < 3:
            break
        s, R, t = umeyama(smp[j[keep]], points_cam[keep])
        err = float(np.mean(d[keep]))
        if abs(prev - err) <= 1e-6 * max(err, 1e-12):
            break
        prev = err
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = s * R, t
    info.update({"scale": float(s), "rotation_deg": _rot_deg(R @ R_init.T),
                 **mesh_fit(smp, s, R, t, points_cam, ref_mask, tol)})
    return T, info


MIN_VIEW_PAIRS = 20


def piecewise_vggt_map(geom: Dict[str, np.ndarray], sfm: Dict[str, np.ndarray], vertices: np.ndarray,
                       power: float = 2.0, eps_frac: float = 0.005, view_trees=None
                       ) -> Tuple[np.ndarray, Dict[str, object]]:
    """Grog3D's mesh in the SfM reference camera's frame, bent to follow VGGT-Omega's per-view errors.

    VGGT places each view with its own small pose and depth-scale error, so one similarity cannot fit them all.
    Each view's exact pairs (VGGT point at an SfM point's pixel) give that view its own similarity; a vertex
    moves by the inverse-distance blend (to each view's VGGT points, power `power`) of those similarities, so
    surface near a view follows that view and generated surface in between is interpolated.  Views with fewer
    than MIN_VIEW_PAIRS pairs use the global similarity."""
    from scipy.spatial import cKDTree

    src, dst, vid = correspondences(geom, sfm)
    sg, Rg, tg, _ = robust_similarity(src, dst)
    V = len(sfm["R"])
    sims, per = [], []
    for i in range(V):
        k = vid == i
        if int(k.sum()) >= MIN_VIEW_PAIRS:
            s, R, t, res = robust_similarity(src[k], dst[k])
            per.append({"pairs": int(k.sum()), "scale": float(s), "rotation_vs_global_deg": _rot_deg(R @ Rg.T),
                        "median_pair_residual": float(np.median(res))})
        else:
            s, R, t = sg, Rg, tg
            per.append({"pairs": int(k.sum()), "fallback": "global similarity"})
        sims.append((s, R, t))
    v = np.asarray(vertices, np.float64)
    trees = view_trees or [cKDTree(view_points(geom, i)) for i in range(V)]
    side = float(np.ptp(v, axis=0).max()) if len(v) else 1.0
    dist = np.column_stack([trees[i].query(v)[0] for i in range(V)])
    w = 1.0 / (dist + eps_frac * side) ** power
    w /= w.sum(1, keepdims=True)
    out = np.zeros_like(v)
    for i, (s, R, t) in enumerate(sims):
        out += w[:, i:i + 1] * (s * v @ R.T + t)
    return out, {"global_scale": float(sg), "views": per, "power": power}


def _edge_stretch(f: np.ndarray, a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    la = np.linalg.norm(a[e[:, 0]] - a[e[:, 1]], axis=1)
    lb = np.linalg.norm(b[e[:, 0]] - b[e[:, 1]], axis=1)
    r = la / np.maximum(lb, 1e-12)
    return {"p1": float(np.percentile(r, 1)), "median": float(np.median(r)), "p99": float(np.percentile(r, 99))}


def _seen_agreement(vertices: np.ndarray, faces: np.ndarray, points_cam: np.ndarray, test: np.ndarray,
                    tol: float, seed: int = 0) -> float:
    from scipy.spatial import cKDTree

    smp, _, _ = sample_mesh_surface(vertices, faces, 200_000, seed)
    if not len(smp) or not test.any():
        return 0.0
    d, _ = cKDTree(smp).query(points_cam[test], k=1)
    return float(np.mean(d <= tol))


def register_by_vggt(geom: Dict[str, np.ndarray], sfm: Dict[str, np.ndarray], vertices: np.ndarray,
                     faces: np.ndarray, points_cam: np.ndarray, ref_mask: np.ndarray, tol: float,
                     n_samples: int = 200_000, seed: int = 0
                     ) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Place Grog3D's mesh (VGGT-Omega's camera-0 frame) in the SfM reference camera frame, using VGGT's saved
    geometry.  Two candidates: ICP from the reference pose, and the per-view piecewise map from exact pairs
    (`piecewise_vggt_map`).  Each is fitted on one half of the SfM points and scored on the other half (both
    ways); the better held-out agreement wins and is refitted on all points.  Neither candidate is scored on
    the points it was fitted to.  On the office clip VGGT's four views disagreed with the SfM poses by 2-7 deg,
    so the single similarity from the pairs scored 51 % held out, ICP 78 % and the piecewise map 81 %.

    Returns (vertices in the reference camera frame, approximate 4x4 similarity mesh -> reference camera, info)."""
    from scipy.spatial import cKDTree

    src, dst, vid = correspondences(geom, sfm)
    V = len(sfm["R"])
    if len(src) < 10:
        T, info = register_mesh(vertices, faces, points_cam, ref_mask, tol, n_samples=n_samples, seed=seed)
        info.update({"method": "ICP from the reference pose", "pairs": int(len(src)),
                     "note": "too few VGGT/SfM pairs for the VGGT methods"})
        return np.asarray(vertices) @ T[:3, :3].T + T[:3, 3], T, info
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    trees = [cKDTree(view_points(geom, i)) for i in range(V)]
    seen = np.zeros(len(points_cam), bool)
    seen[sfm["obs_point"]] = True

    def icp(train):
        T, _ = register_mesh(v, f, points_cam[train], ref_mask[train], tol, n_samples=n_samples, seed=seed)
        return v @ T[:3, :3].T + T[:3, 3]

    def piecewise(train):
        keep = train[sfm["obs_point"]]
        sub = {**sfm, "obs_view": sfm["obs_view"][keep], "obs_point": sfm["obs_point"][keep]}
        return piecewise_vggt_map(geom, sub, v, view_trees=trees)[0]

    half = np.random.default_rng(seed).random(len(points_cam)) < 0.5
    held: Dict[str, List[float]] = {"icp": [], "piecewise": []}
    for train in (half, ~half):
        test = ~train & seen
        held["icp"].append(_seen_agreement(icp(train), f, points_cam, test, tol, seed))
        held["piecewise"].append(_seen_agreement(piecewise(train), f, points_cam, test, tol, seed))
    score = {k: float(np.mean(x)) for k, x in held.items()}
    best = max(score, key=lambda k: score[k])
    every = np.ones(len(points_cam), bool)
    T_icp, icp_info = register_mesh(v, f, points_cam, ref_mask, tol, n_samples=n_samples, seed=seed)
    sg, Rg, tg, res = robust_similarity(src, dst)
    if best == "icp":
        out, T = v @ T_icp[:3, :3].T + T_icp[:3, 3], T_icp
        info: Dict[str, object] = {**icp_info, "method": "ICP from the reference pose (won held-out)"}
    else:
        out, pw = piecewise_vggt_map(geom, sfm, v, view_trees=trees)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = sg * Rg, tg
        smp, _, _ = sample_mesh_surface(out, f, n_samples, seed)
        info = {"method": "VGGT per-view piecewise map (won held-out)", "scale": float(sg), **pw,
                "edge_stretch_vs_global": _edge_stretch(f, out, sg * v @ Rg.T + tg),
                "grog3d_to_world_note": "the mesh is bent per view; grog3d_to_world is the global pair "
                                        "similarity only (approximate for a textured GLB)",
                **mesh_fit(smp, 1.0, np.eye(3), np.zeros(3), points_cam, ref_mask, tol)}
    info.update({"heldout_agreement": {k: round(s_, 4) for k, s_ in score.items()},
                 "heldout_folds": {k: [round(x, 4) for x in xs] for k, xs in held.items()},
                 "pairs": int(len(src)), "pair_inliers_global": round(float(np.mean(res <= tol)), 4),
                 "pair_inliers_per_view_global": [round(float(np.mean(res[vid == i] <= tol)), 4)
                                                  if np.any(vid == i) else None for i in range(V)],
                 "icp_rotation_deg": icp_info.get("rotation_deg"), "points_fit": int(every.sum())})
    return out, T, info


# --------------------------------------------------------------------------- run

def _find_grog3d_mesh(out: Path) -> Optional[Path]:
    for name in GROG3D_RESULT_NAMES:
        hits = sorted(out.rglob(name))
        if hits:
            return hits[0]
    cands = [p for p in out.rglob("*") if p.is_file() and p.suffix.lower() in (".ply", ".obj", ".glb")]
    return max(cands, key=lambda p: p.stat().st_size) if cands else None


def build_command(template: str, images: Sequence[Path], subs: Dict[str, str]) -> List[str]:
    """Split the template; a token that is exactly {images} expands to one argument per image."""
    parts = split_command_template(template, images=_IMAGES_TOKEN, **subs)
    cmd: List[str] = []
    for p in parts:
        if p == _IMAGES_TOKEN:
            cmd.extend(str(x) for x in images)
        elif _IMAGES_TOKEN in p:
            raise ValueError(
                f"{{images}} must be a standalone token in the Grog3D command template (got {p!r}); "
                "put a space around it so each view becomes its own argument, e.g. "
                "'grog3d {images} --out {output}'")
        else:
            cmd.append(p)
    return cmd


def run_grog3d(store: MutableSceneStore, out_dir: Path, template: str = GROG3D_DEFAULT_CMD, n_views: int = 4,
               reference: str = "", allow_noncommercial: bool = False, resolution: int = 128, n_frames: int = 32,
               min_inlier_fraction: float = MIN_SURFACE_AGREEMENT, cancel: Optional[CancelToken] = None,
               log: Optional[LogFn] = None) -> Dict[str, object]:
    """Write the completion package, run Grog3D on chosen views, register its mesh to the SfM frame and label
    it.  The measured model is never modified."""
    blocked = licence_check(allow_noncommercial)
    if blocked:
        raise PermissionError(blocked)
    views = prepare_grog3d(store, out_dir, n_views, reference, log)
    work = Path(out_dir) / "completion" / "grog3d"
    out = work / "output"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    subs = {"output": str(out), "views": str(work / "views"), "package": str(work.parent), "python": sys.executable}
    run_preemptible(build_command(template, views, subs), cancel, on_log=log)
    mesh_path = _find_grog3d_mesh(out)
    if mesh_path is None:
        raise RuntimeError(f"Grog3D wrote no mesh into {out}")
    return import_grog3d(store, out_dir, mesh_path, resolution, n_frames, min_inlier_fraction, log)


def prepare_grog3d(store: MutableSceneStore, out_dir: Path, n_views: int = 4, reference: str = "",
                   log: Optional[LogFn] = None) -> List[Path]:
    """Choose and undistort the views into <out>/completion/grog3d/views and record them in views.json.  For a
    Grog3D run elsewhere (a Colab or cluster GPU): copy the views there, run Grog3D on them in file-name order,
    then bring single_repaired.ply back to `import_grog3d`."""
    work = Path(out_dir) / "completion" / "grog3d"
    ids = select_views(store, n_views, reference)
    views = write_views(store, ids, work / "views")
    doc = {"reference": store.images[ids[0]].name, "image_ids": [int(i) for i in ids],
           "names": [store.images[i].name for i in ids], "files": [p.name for p in views],
           "order": "reference first; pass the files to grog3d in this order"}
    (work / "views.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    # for the VGGT driver on the GPU VM: the views' SfM cameras and observations, and the driver itself
    np.savez_compressed(work / "sfm_views.npz", **sfm_views(store, ids))
    shutil.copyfile(Path(__file__).with_name("grog3d_vggt.py"), work / "grog3d_vggt.py")
    if log:
        log(f"[GROG3D] {len(ids)} views, reference {doc['reference']}: " + ", ".join(doc["names"]))
    return views


def import_grog3d(store: MutableSceneStore, out_dir: Path, mesh_path: Path, resolution: int = 128,
                  n_frames: int = 32, min_inlier_fraction: float = MIN_SURFACE_AGREEMENT,
                  log: Optional[LogFn] = None) -> Dict[str, object]:
    """Register a Grog3D mesh made from the views `prepare_grog3d` chose, and label its provenance."""
    say = log or (lambda _m: None)
    work = Path(out_dir) / "completion" / "grog3d"
    vj = work / "views.json"
    if not vj.is_file():
        raise FileNotFoundError(f"{vj} is missing: run prepare first, so the reference view is known")
    ref_name = json.loads(vj.read_text(encoding="utf-8"))["reference"]
    ids = [i for i, im in store.images.items() if im.name == ref_name]
    if not ids:
        raise ValueError(f"reference view {ref_name} is not in this reconstruction")
    ids += [int(i) for i in json.loads(vj.read_text(encoding="utf-8"))["image_ids"] if int(i) != ids[0]]
    ref = store.images[ids[0]]
    pkg, vol, surf = write_completion_package(store, out_dir, resolution, n_frames, log)
    mesh_path = Path(mesh_path)
    v, f, rgb = load_mesh(mesh_path)

    Rw = qvec_to_rotmat(ref.qvec)
    tw = np.asarray(ref.tvec, np.float64)
    pids = list(store.points3D)
    P = np.array([store.points3D[p].xyz for p in pids], np.float64).reshape(-1, 3)
    ref_mask = np.array([ids[0] in set(np.asarray(store.points3D[p].image_ids).tolist()) for p in pids], bool)
    tol = 2.0 * vol.voxel_size
    grounding = mesh_path.parent / "grounding.json"
    geometry = mesh_path.parent / "vggt_geometry.npz"
    v_ref = None  # vertices already placed in the reference camera frame (non-rigid methods)
    if grounding.is_file():
        # grounded run: Grog3D's frame is s * (SfM reference camera frame) by construction
        s = float(json.loads(grounding.read_text(encoding="utf-8"))["scale"])
        T = np.diag([1.0 / s, 1.0 / s, 1.0 / s, 1.0])
        smp, _, _ = sample_mesh_surface(v, f, 200_000, 0)
        _T, icp = register_mesh(v, f, P @ Rw.T + tw, ref_mask, tol, init=(1.0 / s, np.eye(3), np.zeros(3)))
        fit = {"method": "grounded (SfM cameras inside Grog3D)", "scale": 1.0 / s,
               "icp_refinement_deg": icp.get("rotation_deg"), "icp_refinement_inliers": icp.get("inlier_fraction"),
               **mesh_fit(smp, 1.0 / s, np.eye(3), np.zeros(3), P @ Rw.T + tw, ref_mask, tol)}
    elif geometry.is_file():
        with np.load(geometry) as z:
            geom = {k: z[k] for k in z.files}
        v_ref, T, fit = register_by_vggt(geom, sfm_views(store, ids), v, f, P @ Rw.T + tw, ref_mask, tol)
    else:
        T, fit = register_mesh(v, f, P @ Rw.T + tw, ref_mask, tol=tol)
        fit["method"] = "ICP from the reference pose"
    c2w = np.eye(4)
    c2w[:3, :3], c2w[:3, 3] = Rw.T, -Rw.T @ tw
    to_world = c2w @ T
    if fit.get("scale"):
        # per view: how many of the SfM points it saw lie on the placed mesh.  A view near zero means that part
        # of the scene is missing or misplaced, whatever the overall figure says.
        from scipy.spatial import cKDTree

        vr = v_ref if v_ref is not None else v @ T[:3, :3].T + T[:3, 3]
        smp, _, _ = sample_mesh_surface(vr, f, 200_000, 0)
        d, _ = cKDTree(smp if len(smp) else vr).query(P @ Rw.T + tw, k=1)
        sv = sfm_views(store, ids)
        fit["inlier_fraction_per_view"] = {
            store.images[iid].name: round(float(np.mean(d[np.unique(sv["obs_point"][sv["obs_view"] == k])] <= tol)), 4)
            for k, iid in enumerate(ids) if np.any(sv["obs_view"] == k)}
        weak = [n for n, x in fit["inlier_fraction_per_view"].items() if x < 0.2]
        if weak:
            fit["warning"] = (f"under 20% of the SfM points seen by {', '.join(weak)} lie on the mesh: that part of "
                              "the scene is missing or misplaced")
            say(f"[GROG3D] warning: {fit['warning']}")
    info: Dict[str, object] = {"views": [store.images[i].name for i in ids if i in store.images],
                               "reference": ref.name,
                               "tool_output": str(mesh_path), "registration": fit,
                               "grog3d_to_world": to_world.tolist(), "weights_licence": GROG3D_WEIGHT_LICENCE}
    accepted = bool(fit.get("scale")) and float(fit.get("inlier_fraction", 0.0)) >= min_inlier_fraction
    fit["accepted"] = accepted
    if not accepted:
        fit.setdefault("reason", f"only {100 * float(fit.get('inlier_fraction', 0)):.0f}% of SfM points lie within "
                                 f"{fit.get('tolerance', 0):.3g} of the registered mesh (need "
                                 f"{100 * min_inlier_fraction:.0f}%)")
    (work / "registration.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if not accepted:
        say(f"[GROG3D] registration rejected: {fit['reason']}; nothing labelled")
        return {"status": "rejected", **info}
    say(f"[GROG3D] registered ({fit.get('method')}): scale {fit['scale']:.4g}, "
        f"{100 * fit['inlier_fraction']:.1f}% of SfM points on the mesh"
        + (f", held out: {fit['heldout_agreement']}" if "heldout_agreement" in fit else ""))
    if v_ref is not None:
        vw = v_ref @ c2w[:3, :3].T + c2w[:3, 3]
    else:
        vw = v @ to_world[:3, :3].T + to_world[:3, 3]
    stats = label_and_write(vw, f, rgb, surf, vol, work / "completed_provenance.ply", None, log)
    glb = sorted(mesh_path.parent.rglob("*.glb"))
    if glb:
        info["textured_glb_note"] = (f"{glb[0].name} stays in Grog3D's frame; apply grog3d_to_world from "
                                     "registration.json to place it")
    return {"status": "done", **info, **stats}


def load_output_store(out_dir: Path) -> MutableSceneStore:
    """The scene of a finished vid2sfm output folder: COLMAP model, keyframes, measured mesh, dense points."""
    from .colmap_io import read_colmap_binary_model
    from .export import read_ply_mesh

    out = Path(out_dir).expanduser().resolve()
    cams, ims, pts = read_colmap_binary_model(out / "sparse")
    store = MutableSceneStore.from_model(cams, ims, pts, out / "_work" / "keyframes")
    mf = out / "manifest.json"
    manifest = json.loads(mf.read_text(encoding="utf-8")) if mf.is_file() else {}
    store.unit_name = str(manifest.get("unit", "Sim(3)"))
    store.up_axis = str((manifest.get("frame") or {}).get("up_axis", "-Y"))
    if (out / "meshes" / "model.ply").is_file():
        store.mesh_vertices, store.mesh_faces, store.mesh_colors = read_ply_mesh(out / "meshes" / "model.ply")
    n_dense = int((manifest.get("surface") or {}).get("dense_points", 0) or 0)
    if n_dense:
        for p in sorted((out / "pointclouds").glob("*.ply")):
            v, _f, c = read_ply_mesh(p)
            if len(v) == n_dense:
                store.dense_points = v
                store.dense_colors = (np.asarray(c) * 255).astype(np.uint8) if len(c) == len(v) else \
                    np.full((len(v), 3), 180, np.uint8)
                break
    return store


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import zipfile

    p = argparse.ArgumentParser(prog="python -m vid2sfm.grog3d",
                                description="Grog3D on a GPU elsewhere: prepare the views here, run Grog3D there, "
                                            "import its mesh here.")
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare", help="choose and undistort views; write views/, views.json and views.zip")
    pp.add_argument("output", help="a finished vid2sfm output folder")
    pp.add_argument("--views", type=int, default=4)
    pp.add_argument("--reference", default="")
    pi = sub.add_parser("import", help="register Grog3D's mesh to the SfM frame and label its provenance")
    pi.add_argument("output", help="the same vid2sfm output folder")
    pi.add_argument("mesh", help="single_repaired.ply (or single.ply) from Grog3D")
    pi.add_argument("--resolution", type=int, default=128)
    pi.add_argument("--min-inliers", type=float, default=MIN_SURFACE_AGREEMENT)
    a = p.parse_args(argv)
    store = load_output_store(Path(a.output))
    if a.cmd == "prepare":
        views = prepare_grog3d(store, Path(a.output), a.views, a.reference, log=print)
        zpath = views[0].parent.parent / "views.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
            for v in views:
                z.write(v, v.name)
            for extra in ("views.json", "sfm_views.npz", "grog3d_vggt.py"):
                z.write(views[0].parent.parent / extra, extra)
        print(f"[GROG3D] {zpath}  (weights: {GROG3D_WEIGHT_LICENCE})")
        return 0
    res = import_grog3d(store, Path(a.output), Path(a.mesh), a.resolution, 0, a.min_inliers, log=print)
    print(json.dumps({k: v for k, v in res.items() if k != "grog3d_to_world"}, indent=1, default=str))
    return 0 if res["status"] == "done" else 2


__all__: Sequence[str] = ("GROG3D_DEFAULT_CMD", "GROG3D_WEIGHT_LICENCE", "licence_check", "select_views",
                          "write_views", "sfm_views", "umeyama", "initial_scale", "mesh_fit", "register_mesh",
                          "piecewise_vggt_map", "register_by_vggt", "build_command", "run_grog3d",
                          "prepare_grog3d", "import_grog3d", "load_output_store", "main")

if __name__ == "__main__":
    raise SystemExit(main())
