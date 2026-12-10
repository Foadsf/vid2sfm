# SPDX-License-Identifier: Apache-2.0
"""
Byte-exact COLMAP binary model I/O (cameras.bin / images.bin / points3D.bin) and a
legacy raw-SQLite database writer for external COLMAP <= 3.x binaries.

COLMAP >= 4 additionally writes rigs.bin / frames.bin.  When a model is rewritten by
vid2sfm those two files are omitted on purpose: COLMAP 4 re-creates trivial rigs and
frames from images.bin, whereas a copied frames.bin would carry stale poses.
"""

from __future__ import annotations

import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from .geometry import CAMERA_MODEL_NUM_PARAMS


@dataclass
class BinCamera:
    camera_id: int
    model_id: int
    width: int
    height: int
    params: np.ndarray  # float64


@dataclass
class BinImage:
    image_id: int
    qvec: np.ndarray  # (qw, qx, qy, qz) world-to-camera
    tvec: np.ndarray  # world-to-camera translation
    camera_id: int
    name: str
    xys: np.ndarray  # (M, 2) float64
    point3D_ids: np.ndarray  # (M,) int64, -1 if untriangulated


@dataclass
class BinPoint3D:
    point3D_id: int
    xyz: np.ndarray
    rgb: np.ndarray
    error: float
    image_ids: np.ndarray
    point2D_idxs: np.ndarray


Model = Tuple[Dict[int, BinCamera], Dict[int, BinImage], Dict[int, BinPoint3D]]

_INVALID_P3D = np.uint64(18446744073709551615)  # COLMAP kInvalidPoint3DId (uint64 max)


def _read_exact(f, n: int, what: str) -> bytes:
    """Read exactly `n` bytes or raise a descriptive error (truncated model file)."""
    data = f.read(n)
    if len(data) != n:
        raise ValueError(f"truncated COLMAP model: expected {n} bytes for {what}, got {len(data)}")
    return data


def _unpack(fmt: str, f, what: str):
    return struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt), what))


def read_colmap_binary_model(model_dir: Path) -> Model:
    model_dir = Path(model_dir)
    cameras: Dict[int, BinCamera] = {}
    with (model_dir / "cameras.bin").open("rb") as f:
        (num_cams,) = _unpack("<Q", f, "cameras.bin header (camera count)")
        for _ in range(num_cams):
            cid, mid, w, h = _unpack("<iiQQ", f, "cameras.bin camera header")
            if mid not in CAMERA_MODEL_NUM_PARAMS:
                raise ValueError(f"cameras.bin: unknown camera model id {mid} for camera {cid}")
            n_p = CAMERA_MODEL_NUM_PARAMS[mid]
            params = np.frombuffer(_read_exact(f, 8 * n_p, f"cameras.bin params of camera {cid}"),
                                   dtype="<f8").astype(np.float64)
            cameras[cid] = BinCamera(cid, mid, int(w), int(h), params)

    images: Dict[int, BinImage] = {}
    with (model_dir / "images.bin").open("rb") as f:
        (num_imgs,) = _unpack("<Q", f, "images.bin header (image count)")
        for _ in range(num_imgs):
            (iid,) = _unpack("<I", f, "images.bin image id")
            qvec = np.frombuffer(_read_exact(f, 32, f"images.bin qvec of image {iid}"),
                                 dtype="<f8").astype(np.float64)
            tvec = np.frombuffer(_read_exact(f, 24, f"images.bin tvec of image {iid}"),
                                 dtype="<f8").astype(np.float64)
            (cid,) = _unpack("<I", f, f"images.bin camera id of image {iid}")
            chars = bytearray()
            while True:
                ch = f.read(1)
                if ch in (b"\x00", b""):
                    break
                chars.extend(ch)
            (n_pts,) = _unpack("<Q", f, f"images.bin point count of image {iid}")
            raw = np.frombuffer(_read_exact(f, 24 * n_pts, f"images.bin points of image {iid}"),
                                dtype=[("x", "<f8"), ("y", "<f8"), ("p3d", "<u8")])
            xys = np.column_stack([raw["x"], raw["y"]]).astype(np.float64) if n_pts else np.zeros((0, 2))
            p3d = raw["p3d"].copy()
            ids = np.where(p3d == _INVALID_P3D, -1, p3d.astype(np.int64)).astype(np.int64)
            # A non-UTF-8 name is corrupt input, but it must not block reading the rest of the model.
            images[iid] = BinImage(iid, qvec, tvec, cid, chars.decode("utf-8", errors="replace"), xys, ids)

    points3D: Dict[int, BinPoint3D] = {}
    with (model_dir / "points3D.bin").open("rb") as f:
        (num_p3d,) = _unpack("<Q", f, "points3D.bin header (point count)")
        for _ in range(num_p3d):
            (pid,) = _unpack("<Q", f, "points3D.bin point id")
            xyz = np.frombuffer(_read_exact(f, 24, f"points3D.bin xyz of point {pid}"),
                                dtype="<f8").astype(np.float64)
            rgb = np.frombuffer(_read_exact(f, 3, f"points3D.bin rgb of point {pid}"), dtype=np.uint8).copy()
            (err,) = _unpack("<d", f, f"points3D.bin error of point {pid}")
            (t_len,) = _unpack("<Q", f, f"points3D.bin track length of point {pid}")
            trk = np.frombuffer(_read_exact(f, 8 * t_len, f"points3D.bin track of point {pid}"),
                                dtype=[("iid", "<u4"), ("idx", "<u4")])
            points3D[int(pid)] = BinPoint3D(int(pid), xyz, rgb, float(err), trk["iid"].copy(), trk["idx"].copy())
    return cameras, images, points3D


def write_colmap_binary_model(
    model_dir: Path,
    cameras: Dict[int, BinCamera],
    images: Dict[int, BinImage],
    points3D: Dict[int, BinPoint3D],
) -> None:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("rigs.bin", "frames.bin"):
        (model_dir / stale).unlink(missing_ok=True)

    with (model_dir / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(cameras)))
        for c in cameras.values():
            if c.model_id not in CAMERA_MODEL_NUM_PARAMS:
                raise ValueError(f"cannot write camera {c.camera_id}: unknown camera model id {c.model_id}")
            n_p = CAMERA_MODEL_NUM_PARAMS[c.model_id]
            if len(np.asarray(c.params)) != n_p:
                raise ValueError(f"cannot write camera {c.camera_id}: model {c.model_id} needs {n_p} params, "
                                 f"got {len(np.asarray(c.params))}")
            f.write(struct.pack("<iiQQ", c.camera_id, c.model_id, c.width, c.height))
            f.write(np.asarray(c.params, dtype="<f8").tobytes())

    with (model_dir / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(images)))
        for im in images.values():
            f.write(struct.pack("<I", im.image_id))
            f.write(np.asarray(im.qvec, dtype="<f8").tobytes())
            f.write(np.asarray(im.tvec, dtype="<f8").tobytes())
            f.write(struct.pack("<I", im.camera_id))
            f.write(im.name.encode("utf-8") + b"\x00")
            n_pts = len(im.xys)
            f.write(struct.pack("<Q", n_pts))
            rec = np.empty(n_pts, dtype=[("x", "<f8"), ("y", "<f8"), ("p3d", "<u8")])
            if n_pts:
                rec["x"] = im.xys[:, 0]
                rec["y"] = im.xys[:, 1]
                ids = np.asarray(im.point3D_ids, dtype=np.int64)
                rec["p3d"] = np.where(ids < 0, _INVALID_P3D, ids.astype(np.uint64))
            f.write(rec.tobytes())

    with (model_dir / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(points3D)))
        for pt in points3D.values():
            f.write(struct.pack("<Q", pt.point3D_id))
            f.write(np.asarray(pt.xyz, dtype="<f8").tobytes())
            f.write(np.asarray(pt.rgb, dtype=np.uint8).tobytes())
            f.write(struct.pack("<d", float(pt.error)))
            t_len = len(pt.image_ids)
            f.write(struct.pack("<Q", t_len))
            trk = np.empty(t_len, dtype=[("iid", "<u4"), ("idx", "<u4")])
            if t_len:
                trk["iid"] = pt.image_ids
                trk["idx"] = pt.point2D_idxs
            f.write(trk.tobytes())


def model_arrays(points3D: Dict[int, BinPoint3D]) -> Tuple[np.ndarray, np.ndarray]:
    """Return (xyz float64 (N,3), rgb uint8 (N,3)) of a points3D dict."""
    if not points3D:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8)
    xyz = np.array([p.xyz for p in points3D.values()], dtype=np.float64)
    rgb = np.array([p.rgb for p in points3D.values()], dtype=np.uint8)
    return xyz, rgb


# ---------------------------------------------------------------------------
# Legacy raw-SQLite database writer (COLMAP <= 3.x schema) for environments where
# pycolmap is unavailable but an external `colmap` / `glomap` binary is.
# ---------------------------------------------------------------------------

MAX_IMAGE_ID = 2147483647


def image_ids_to_pair_id(image_id1: int, image_id2: int) -> Tuple[int, bool]:
    if image_id1 > image_id2:
        return image_id2 * MAX_IMAGE_ID + image_id1, True
    return image_id1 * MAX_IMAGE_ID + image_id2, False


_LEGACY_SCHEMA = """
CREATE TABLE IF NOT EXISTS cameras (camera_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
    model INTEGER NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL, params BLOB,
    prior_focal_length INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS images (image_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
    name TEXT NOT NULL UNIQUE, camera_id INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS keypoints (image_id INTEGER PRIMARY KEY NOT NULL, rows INTEGER NOT NULL,
    cols INTEGER NOT NULL, data BLOB);
CREATE TABLE IF NOT EXISTS descriptors (image_id INTEGER PRIMARY KEY NOT NULL, rows INTEGER NOT NULL,
    cols INTEGER NOT NULL, data BLOB);
CREATE TABLE IF NOT EXISTS matches (pair_id INTEGER PRIMARY KEY NOT NULL, rows INTEGER NOT NULL,
    cols INTEGER NOT NULL, data BLOB);
CREATE TABLE IF NOT EXISTS two_view_geometries (pair_id INTEGER PRIMARY KEY NOT NULL,
    rows INTEGER NOT NULL, cols INTEGER NOT NULL, data BLOB, config INTEGER NOT NULL,
    F BLOB, E BLOB, H BLOB, qvec BLOB, tvec BLOB);
"""


class LegacySQLiteDatabase:
    """Raw-SQL writer.  If `db_path` was created by `colmap database_creator` its schema is
    reused (including the <=3.10 prior_* image columns); otherwise a 3.x schema is bootstrapped."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.executescript(_LEGACY_SCHEMA)
        cols = {row[1] for row in self.conn.execute("PRAGMA table_info(images)").fetchall()}
        self._has_legacy_priors = "prior_qw" in cols

    def add_camera(self, model_id: int, width: int, height: int, params: np.ndarray, prior_focal: bool = False) -> int:
        cur = self.conn.execute(
            "INSERT INTO cameras(model, width, height, params, prior_focal_length) VALUES (?, ?, ?, ?, ?)",
            (model_id, width, height, np.asarray(params, dtype=np.float64).tobytes(), int(prior_focal)),
        )
        return int(cur.lastrowid)

    def add_image(self, name: str, camera_id: int) -> int:
        if self._has_legacy_priors:
            sql = ("INSERT INTO images(name, camera_id, prior_qw, prior_qx, prior_qy, prior_qz, prior_tx, prior_ty, "
                   "prior_tz) VALUES (?, ?, NULL, NULL, NULL, NULL, NULL, NULL, NULL)")
        else:
            sql = "INSERT INTO images(name, camera_id) VALUES (?, ?)"
        return int(self.conn.execute(sql, (name, camera_id)).lastrowid)

    def add_keypoints(self, image_id: int, pts: np.ndarray) -> None:
        arr = np.ascontiguousarray(pts, dtype=np.float32)
        self.conn.execute(
            "INSERT OR REPLACE INTO keypoints(image_id, rows, cols, data) VALUES (?, ?, ?, ?)",
            (image_id, arr.shape[0], arr.shape[1], arr.tobytes()),
        )

    def add_matches(self, id1: int, id2: int, matches: np.ndarray) -> None:
        pair_id, swapped = image_ids_to_pair_id(id1, id2)
        m = matches[:, [1, 0]] if swapped else matches
        m = np.ascontiguousarray(m, dtype=np.uint32)
        self.conn.execute(
            "INSERT OR REPLACE INTO matches(pair_id, rows, cols, data) VALUES (?, ?, ?, ?)",
            (pair_id, m.shape[0], 2, m.tobytes()),
        )

    def add_two_view_geometry(self, id1: int, id2: int, inliers: np.ndarray, F: np.ndarray, H: np.ndarray) -> None:
        pair_id, swapped = image_ids_to_pair_id(id1, id2)
        im = np.ascontiguousarray(inliers[:, [1, 0]] if swapped else inliers, dtype=np.uint32)
        F_use = F.T if swapped else F
        H_use = np.linalg.pinv(H) if swapped else H
        self.conn.execute(
            "INSERT OR REPLACE INTO two_view_geometries(pair_id, rows, cols, data, config, F, E, H, qvec, tvec) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (pair_id, im.shape[0], 2, im.tobytes(), 3,  # 3 = UNCALIBRATED (valid F)
             np.ascontiguousarray(F_use, dtype=np.float64).tobytes(), np.eye(3).tobytes(),
             np.ascontiguousarray(H_use, dtype=np.float64).tobytes(),
             np.array([1.0, 0.0, 0.0, 0.0]).tobytes(), np.zeros(3).tobytes()),
        )

    def commit_and_close(self) -> None:
        self.conn.commit()
        self.conn.close()
