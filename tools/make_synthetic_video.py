#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Render a ground-truth monocular test video: a textured box on a textured floor in front of two
textured walls, filmed by an orbiting pinhole camera (or, with --turntable, a static camera
watching the box + printed ArUco mat spin on a platter in front of a static textured room).
Writes <out>.mp4 (libx264, CRF 12) and <out>_gt.json with K, per-frame world-to-camera poses and
the scene's planar faces (for point-to-surface accuracy checks).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


def texture(seed: int, size: int = 768) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.float32)
    for octave, w in ((6, 0.45), (24, 0.3), (96, 0.25)):
        small = rng.uniform(0, 1, (octave, octave, 3)).astype(np.float32)
        img += w * cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    for _ in range(140):
        c = tuple(int(x) for x in rng.integers(0, 255, 3))
        p = tuple(int(x) for x in rng.integers(0, size, 2))
        if rng.random() < 0.5:
            cv2.circle(img, p, int(rng.integers(4, 28)), c, -1, cv2.LINE_AA)
        else:
            q = (p[0] + int(rng.integers(-40, 40)), p[1] + int(rng.integers(-40, 40)))
            cv2.rectangle(img, p, q, c, -1, cv2.LINE_AA)
    return img


def box_faces(center, size, seed0):
    cx, cy, cz = center
    sx, sy, sz = size
    x0, x1, y0, y1, z0, z1 = cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2, cz, cz + sz
    P = lambda x, y, z: np.array([x, y, z], float)  # noqa: E731
    quads = [  # corners counter-clockwise seen from outside (outward normal)
        [P(x0, y0, z1), P(x1, y0, z1), P(x1, y1, z1), P(x0, y1, z1)],  # top
        [P(x0, y0, z0), P(x1, y0, z0), P(x1, y0, z1), P(x0, y0, z1)],  # -y
        [P(x1, y1, z0), P(x0, y1, z0), P(x0, y1, z1), P(x1, y1, z1)],  # +y
        [P(x1, y0, z0), P(x1, y1, z0), P(x1, y1, z1), P(x1, y0, z1)],  # +x
        [P(x0, y1, z0), P(x0, y0, z0), P(x0, y0, z1), P(x0, y1, z1)],  # -x
    ]
    return [{"corners": q, "tex": seed0 + k, "cull": True} for k, q in enumerate(quads)]


def tiles(x_range, y_range, z, step, seed0, vertical=None):
    out = []
    xs = np.arange(x_range[0], x_range[1] - 1e-9, step)
    ys = np.arange(y_range[0], y_range[1] - 1e-9, step)
    k = 0
    for x in xs:
        for y in ys:
            if vertical == "x":  # wall at x = z (constant), spanning y (horizontal) and height
                c = [np.array([z, x, y]), np.array([z, x + step, y]), np.array([z, x + step, y + step]),
                     np.array([z, x, y + step])]
            elif vertical == "y":
                c = [np.array([x, z, y]), np.array([x + step, z, y]), np.array([x + step, z, y + step]),
                     np.array([x, z, y + step])]
            else:
                c = [np.array([x, y, z]), np.array([x + step, y, z]), np.array([x + step, y + step, z]),
                     np.array([x, y + step, z])]
            out.append({"corners": c, "tex": seed0 + k, "cull": False})
            k += 1
    return out


def look_at(C, target, up=(0, 0, 1)):
    f = np.asarray(target, float) - C
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.vstack([r, d, f])
    return R, -R @ C


def render(faces, texs, K, R, t, W, H, ss=2, bg=(18, 18, 22)):
    Ks = K.copy()
    Ks[:2] *= ss
    Wd, Hd = W * ss, H * ss
    img = np.zeros((Hd, Wd, 3), np.uint8)
    img[:] = bg
    C = -R.T @ t
    items = []
    for f in faces:
        c = np.array(f["corners"])
        Xc = c @ R.T + t
        if np.any(Xc[:, 2] < 0.05):
            continue
        if f["cull"]:
            n = np.cross(c[1] - c[0], c[3] - c[0])
            if np.dot(n, C - c.mean(axis=0)) <= 0:
                continue
        items.append((float(np.mean(Xc[:, 2])), f, c))
    items.sort(key=lambda x: -x[0])
    for _d, f, c in items:
        tex = texs[f["tex"]]
        th, tw = tex.shape[:2]
        a, b = (c[1] - c[0]) / tw, (c[3] - c[0]) / th
        Hm = Ks @ np.column_stack([R @ a, R @ b, R @ c[0] + t])
        uv = (c @ R.T + t) @ Ks.T
        uv = uv[:, :2] / uv[:, 2:3]
        x0, y0 = np.floor(uv.min(axis=0)).astype(int) - 2
        x1, y1 = np.ceil(uv.max(axis=0)).astype(int) + 2
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, Wd), min(y1, Hd)
        if x1 <= x0 or y1 <= y0:
            continue
        T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
        Hb = T @ Hm
        warped = cv2.warpPerspective(tex, Hb, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT)
        mask = cv2.warpPerspective(np.full((th, tw), 255, np.uint8), Hb, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
        m = (mask.astype(np.float32) / 255.0)[..., None]
        roi = img[y0:y1, x0:x1].astype(np.float32)
        img[y0:y1, x0:x1] = (roi * (1 - m) + warped.astype(np.float32) * m).astype(np.uint8)
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="output path stem, e.g. data/orbit")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--arc-deg", type=float, default=140.0)
    ap.add_argument("--turntable", action="store_true")
    a = ap.parse_args()

    W, H = a.width, a.height
    f = 0.9 * W
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    rng_tex = {}
    if a.turntable:
        obj = box_faces((0, 0, 0.0), (0.9, 0.6, 0.7), 100) + box_faces((0.0, 0.0, 0.7), (0.4, 0.3, 0.35), 120)
        platter = tiles((-1.0, 1.0), (-1.0, 1.0), 0.0, 0.5, 300)
        room = (tiles((-3.0, 3.0), (-0.5, 3.5), -3.0, 1.0, 500, vertical="y")
                + tiles((-3.0, 3.0), (-0.5, 3.5), -3.5, 1.0, 600, vertical="x"))
        static, rotating = room, obj + platter
    else:
        static = (box_faces((0, 0, 0.0), (1.2, 0.8, 0.6), 100) + box_faces((-0.9, 0.7, 0.0), (0.5, 0.5, 0.9), 110)
                  + tiles((-3.0, 3.0), (-3.0, 3.0), 0.0, 0.75, 200)
                  + tiles((-3.0, 3.0), (0.0, 2.5), 3.0, 0.75, 400, vertical="y")
                  + tiles((-1.5, 3.0), (0.0, 2.5), 5.0, 0.75, 500, vertical="x"))
        rotating = []
    for fc in static + rotating:
        if fc["tex"] not in rng_tex:
            rng_tex[fc["tex"]] = texture(fc["tex"])

    n = int(round(a.seconds * a.fps))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg required")
    proc = subprocess.Popen([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{W}x{H}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-crf", "12",
                             "-pix_fmt", "yuv420p", str(out.with_suffix(".mp4"))], stdin=subprocess.PIPE)
    poses = []
    for k in range(n):
        s = k / max(1, n - 1)
        if a.turntable:
            th = 2 * math.pi * k / n  # one full revolution
            Rz = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
            C = np.array([3.2, -0.6, 1.9])
            R, t = look_at(C, (0, 0, 0.45))
            faces = static + [{"corners": [Rz @ p for p in fc["corners"]], "tex": fc["tex"], "cull": fc["cull"]}
                              for fc in rotating]
            # object-centric pose: camera in the rotating object frame
            R_obj, t_obj = R @ Rz, t
            poses.append({"frame": k, "time": k / a.fps, "R": R_obj.tolist(), "t": t_obj.tolist()})
        else:
            ang = math.radians(-a.arc_deg / 2 + a.arc_deg * s) - math.pi / 2
            rad = 4.2 + 0.4 * math.sin(2 * math.pi * s)
            C = np.array([rad * math.cos(ang), rad * math.sin(ang), 1.6 + 0.5 * math.sin(math.pi * s)])
            R, t = look_at(C, (0.0, 0.0, 0.35))
            faces = static
            poses.append({"frame": k, "time": k / a.fps, "R": R.tolist(), "t": t.tolist()})
        frame = render(faces, rng_tex, K, R, t, W, H)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    proc.wait()
    planes = [] if a.turntable else [[c.tolist() for c in fc["corners"]] for fc in static]
    if a.turntable:
        planes = [[c.tolist() for c in fc["corners"]] for fc in rotating]
    out.with_name(out.name + "_gt.json").write_text(json.dumps(
        {"K": K.tolist(), "width": W, "height": H, "fps": a.fps, "turntable": a.turntable, "poses": poses,
         "faces": planes}), encoding="utf-8")
    print(out.with_suffix(".mp4"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
