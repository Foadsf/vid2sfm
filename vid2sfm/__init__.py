# SPDX-License-Identifier: Apache-2.0
"""vid2sfm — FLOSS, vendor-agnostic monocular video-to-3D reconstruction engine.

The names re-exported here keep the API of the design document's single-file
`vid2sfm.py` (e.g. ``from vid2sfm import BinCamera, refine_rolling_shutter_and_breathing_ba``).
"""

from .colmap_io import (BinCamera, BinImage, BinPoint3D, read_colmap_binary_model,
                        write_colmap_binary_model)
from .geometry import qvec_to_rotmat as _qvec_to_rotmat
from .geometry import rotmat_to_qvec as _rotmat_to_qvec
from .geometry import so3_exp_batch as _so3_exp_batch
from .gric import (VerifiedPairGeometry, compute_gric, sampson_error_sq, symmetric_homography_error_sq,
                   verify_two_view_gric_and_segment)
from .rsba import BAReport, bundle_adjust_rs, refine_rolling_shutter_and_breathing_ba
from .runtime import DAGCheckpoint, PipelineAborted
from .sharpness import HeterogeneousSharpnessScorer

__version__ = "1.0.0"

__all__ = [
    "BAReport", "BinCamera", "BinImage", "BinPoint3D", "DAGCheckpoint", "HeterogeneousSharpnessScorer",
    "PipelineAborted", "VerifiedPairGeometry", "bundle_adjust_rs", "compute_gric",
    "read_colmap_binary_model", "refine_rolling_shutter_and_breathing_ba", "sampson_error_sq",
    "symmetric_homography_error_sq", "verify_two_view_gric_and_segment", "write_colmap_binary_model",
    "_qvec_to_rotmat", "_rotmat_to_qvec", "_so3_exp_batch", "__version__",
]
