#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Turn one camera of a sim3d run (https://github.com/Foadsf/sim3d) into a vid2sfm test case:
<out>.mp4 (frames in timestamp order at the camera's frame rate, near-lossless H.264) and <out>_gt.json in the
format tools/evaluate_against_gt.py reads (K, fps, per-frame world->camera poses, path of the true mesh).

    python tools/sim3d_to_vid2sfm.py <sim3d_run_dir> <out_stem> [--cam cam0_wide]
    python -m vid2sfm <out_stem>.mp4 --fps-cap <fps> --keyframe-window 1 -o out
    python tools/evaluate_against_gt.py out <out_stem>_gt.json --model sparse
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vid2sfm.geometry import qvec_to_rotmat  # noqa: E402


def read_gt(run: Path, cam: str):
    cams_txt = (run / "colmap_gt" / "cameras.txt").read_text().splitlines()
    cam_line = [ln for ln in cams_txt if ln and not ln.startswith("#")][0].split()
    model, w, h = cam_line[1], int(cam_line[2]), int(cam_line[3])
    params = [float(x) for x in cam_line[4:]]
    poses = []
    lines = [ln for ln in (run / "colmap_gt" / "images.txt").read_text().splitlines() if ln and not ln.startswith("#")]
    for ln in lines[0::2]:  # pose line, then the 2-D observation line
        t = ln.split()
        name = t[9]
        if not name.startswith(f"{cam}/"):
            continue
        q, tv = np.array([float(x) for x in t[1:5]]), np.array([float(x) for x in t[5:8]])
        stamp = int(Path(name).stem)
        poses.append((stamp, name, qvec_to_rotmat(q), tv))
    poses.sort(key=lambda p: p[0])
    return model, w, h, params, poses


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="sim3d output directory (holds colmap_gt/, <cam>/data/, gt_mesh.ply)")
    ap.add_argument("out", help="output stem")
    ap.add_argument("--cam", default="cam0_wide")
    a = ap.parse_args()
    run, out = Path(a.run_dir), Path(a.out)
    model, w, h, params, poses = read_gt(run, a.cam)
    if len(poses) < 3:
        raise SystemExit(f"only {len(poses)} frames for {a.cam}")
    dt = np.diff([p[0] for p in poses]) * 1e-9
    fps = float(round(1.0 / np.median(dt), 6))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        for k, (_s, name, _R, _t) in enumerate(poses):
            shutil.copyfile(run / name, Path(td) / f"f_{k:06d}.png")
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-framerate", f"{fps}", "-i",
                        str(Path(td) / "f_%06d.png"), "-c:v", "libx264", "-crf", "10", "-preset", "slow",
                        "-pix_fmt", "yuv420p", str(out.with_suffix(".mp4"))], check=True)
    K = [[params[0], 0.0, params[2]], [0.0, params[1], params[3]], [0.0, 0.0, 1.0]]
    gt = {"K": K, "width": w, "height": h, "fps": fps, "camera_model": model, "camera_params": params,
          "poses": [{"R": R.tolist(), "t": t.tolist(), "source": name} for _s, name, R, t in poses],
          "mesh_ply": str((run / "gt_mesh.ply").resolve()), "source": "sim3d", "run_dir": str(run.resolve())}
    Path(str(out) + "_gt.json").write_text(json.dumps(gt, indent=1), encoding="utf-8")
    print(f"{out.with_suffix('.mp4')}  ({len(poses)} frames @ {fps} fps, {w}x{h}, f = {params[0]:.2f} px)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
