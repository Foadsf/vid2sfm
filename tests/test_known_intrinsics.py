# SPDX-License-Identifier: Apache-2.0
"""Known-intrinsics option: argument validation, mm->px conversion, the database prior, fixed focal in mapping."""

import cv2
import numpy as np
import pytest

from vid2sfm.cli import build_cli, config_from_args
from vid2sfm.pipeline import PipelineConfig, resolve_focal_px
from vid2sfm.sfm import prior_camera_params


def _cfg(*argv):
    return config_from_args(build_cli().parse_args(["clip.mp4", *argv]))


def test_cli_focal_arguments():
    assert _cfg("--focal-px", "1450").focal_px == 1450.0
    c = _cfg("--focal-mm", "4.3", "--sensor-width-mm", "5.6", "--principal-point", "958.5,541")
    assert (c.focal_mm, c.sensor_width_mm, c.principal_px) == (4.3, 5.6, (958.5, 541.0))
    for bad in (["--focal-px", "1", "--focal-mm", "4"], ["--focal-mm", "4.3"], ["--focal-px", "-3"],
                ["--principal-point", "1,2"], ["--focal-px", "900", "--principal-point", "oops"]):
        with pytest.raises(ValueError):
            _cfg(*bad)


def test_focal_resolution():
    assert resolve_focal_px(PipelineConfig(), 1920) is None
    assert resolve_focal_px(PipelineConfig(focal_px=1500.0), 1920) == 1500.0
    # 4.3 mm lens on a 5.6 mm-wide sensor, 1920 px long side -> 1474.3 px
    assert resolve_focal_px(PipelineConfig(focal_mm=4.3, sensor_width_mm=5.6), 1920) == pytest.approx(1474.2857, 1e-4)
    with pytest.raises(ValueError):
        resolve_focal_px(PipelineConfig(focal_mm=4.3), 1920)


def test_prior_params_per_model():
    assert prior_camera_params("PINHOLE", 1280, 720, 1000) == [1000, 1000, 640, 360]
    assert prior_camera_params("SIMPLE_RADIAL", 1280, 720, 1000, (630, 350)) == [1000, 630, 350, 0]
    assert prior_camera_params("OPENCV", 1280, 720, 1000)[:4] == [1000, 1000, 640, 360]
    with pytest.raises(ValueError):
        prior_camera_params("OPENCV", 1280, 720, 0)


def test_database_carries_focal_prior(tmp_path):
    """The prior reaches COLMAP's database (as a focal prior) for every image."""
    pycolmap = pytest.importorskip("pycolmap")
    from vid2sfm.features import HybridFeatureMatcher
    from vid2sfm.sfm import build_verified_database

    rng = np.random.default_rng(0)
    frames = []
    for k in range(3):
        img = cv2.GaussianBlur(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8), (0, 0), 1.2)
        p = tmp_path / f"kf_{k:06d}.png"
        cv2.imwrite(str(p), img)
        frames.append(p)
    build_verified_database(frames, tmp_path / "db.db", HybridFeatureMatcher("rootsift", max_features=500),
                            [(0, 1), (1, 2)], "single", "OPENCV", focal_px=410.0)
    db = pycolmap.Database.open(str(tmp_path / "db.db"))
    cams = db.read_all_cameras()
    db.close()
    assert len(cams) == 1
    cam = cams[0]
    assert cam.has_prior_focal_length
    np.testing.assert_allclose(np.asarray(cam.params)[:4], [410.0, 410.0, 160.0, 120.0])
