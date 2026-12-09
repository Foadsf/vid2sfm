# SPDX-License-Identifier: Apache-2.0
"""
Stage 4: dense reconstruction and radiance fields, orchestrated through external FLOSS tools.

* OpenMVS (AGPL-3.0 binaries, invoked as separate processes): InterfaceCOLMAP -> DensifyPointCloud
  -> ReconstructMesh -> RefineMesh (variational photometric) -> TextureMesh.  Undistortion uses
  pycolmap.undistort_images (CPU) or `colmap image_undistorter`.
* 3D Gaussian Splatting: Brush (wgpu/Vulkan/Metal/DX12) or OpenSplat, trained on the undistorted
  COLMAP workspace (RGBA cut-outs in turntable mode); PLY is converted to .splat natively.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable, Dict, Optional

from .runtime import CancelToken, run_preemptible, which

LogFn = Callable[[str], None]

OPENMVS_TOOLS = ("InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh", "RefineMesh", "TextureMesh")


def openmvs_available() -> bool:
    return all(which(t) for t in OPENMVS_TOOLS)


def undistort_workspace(model_dir: Path, image_dir: Path, out_dir: Path, cancel: Optional[CancelToken],
                        on_log: Optional[LogFn]) -> Optional[Path]:
    out_dir = Path(out_dir)
    if (out_dir / "sparse").exists():
        return out_dir
    try:
        import pycolmap

        out_dir.mkdir(parents=True, exist_ok=True)
        pycolmap.undistort_images(str(out_dir), str(model_dir), str(image_dir), output_type="COLMAP")
        if on_log:
            on_log(f"[UNDISTORT] pycolmap -> {out_dir}")
        return out_dir
    except ImportError:
        exe = which("colmap")
        if not exe:
            return None
        run_preemptible([exe, "image_undistorter", "--image_path", image_dir, "--input_path", model_dir,
                         "--output_path", out_dir, "--output_type", "COLMAP"], cancel, on_log=on_log)
        return out_dir


def run_openmvs(undist_dir: Path, mvs_dir: Path, refine_scales: int, resolution_level: int,
                cancel: Optional[CancelToken], on_log: Optional[LogFn]) -> Dict[str, str]:
    mvs_dir = Path(mvs_dir)
    mvs_dir.mkdir(parents=True, exist_ok=True)
    scene = mvs_dir / "scene.mvs"
    run_preemptible([which("InterfaceCOLMAP"), "-w", undist_dir, "-i", undist_dir, "-o", scene], cancel, on_log=on_log)
    run_preemptible([which("DensifyPointCloud"), scene, "-w", mvs_dir, "--resolution-level", str(resolution_level)],
                    cancel, on_log=on_log)
    run_preemptible([which("ReconstructMesh"), mvs_dir / "scene_dense.mvs", "-w", mvs_dir], cancel, on_log=on_log)
    run_preemptible([which("RefineMesh"), mvs_dir / "scene_dense_mesh.mvs", "-w", mvs_dir, "--scales",
                     str(refine_scales)], cancel, on_log=on_log)
    run_preemptible([which("TextureMesh"), mvs_dir / "scene_dense_mesh_refine.mvs", "-w", mvs_dir,
                     "--export-type", "ply"], cancel, on_log=on_log)
    return {"dense_ply": str(mvs_dir / "scene_dense.ply"),
            "mesh_ply": str(mvs_dir / "scene_dense_mesh_refine_texture.ply")}


def run_gaussian_splatting(algo: str, workspace: Path, splat_dir: Path, iters: int,
                           cancel: Optional[CancelToken], on_log: Optional[LogFn]) -> Dict[str, object]:
    splat_dir = Path(splat_dir)
    splat_dir.mkdir(parents=True, exist_ok=True)
    out_ply = splat_dir / "scene_3dgs.ply"
    if algo == "brush":
        exe = which("brush", "brush_app")
        if not exe:
            return {"status": "skipped", "reason": "brush not on PATH (https://github.com/ArthurBrussee/brush)"}
        run_preemptible([exe, workspace, "--total-steps", str(iters), "--export-path", splat_dir,
                         "--export-name", out_ply.name], cancel, on_log=on_log)
    elif algo == "opensplat":
        exe = which("opensplat")
        if not exe:
            return {"status": "skipped", "reason": "opensplat not on PATH (https://github.com/pierotofy/OpenSplat)"}
        run_preemptible([exe, workspace, "-n", str(iters), "-o", out_ply], cancel, on_log=on_log)
    else:
        return {"status": "skipped", "reason": "splat_algo=none"}
    files = [str(out_ply)] if out_ply.is_file() else []
    if out_ply.is_file():
        try:
            from .export import gaussian_ply_to_splat

            n = gaussian_ply_to_splat(out_ply, splat_dir / "scene_3dgs.splat")
            files.append(str(splat_dir / "scene_3dgs.splat"))
            if on_log:
                on_log(f"[3DGS] {n} gaussians -> .splat")
        except ImportError:
            pass
    return {"status": "done" if files else "no output", "files": files}


def prepare_rgba_workspace(undist_dir: Path, rgba_dir: Path, out_dir: Path) -> Path:
    """Copy an undistorted workspace but swap in RGBA cut-outs (turntable 3DGS)."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(undist_dir, out_dir)
    for img in (out_dir / "images").glob("*"):
        cut = Path(rgba_dir) / img.name
        if cut.is_file():
            shutil.copy2(cut, img)
    return out_dir
