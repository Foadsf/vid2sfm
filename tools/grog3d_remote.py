# SPDX-License-Identifier: Apache-2.0
"""Run Grog3D on a Linux GPU VM (Colab, Kaggle, a cluster node) on views from `python -m vid2sfm.grog3d prepare`.

    python grog3d_remote.py views.zip --work /content/grog3d [--ground] [--out-name out] [--texture]
                                      [--extra "--gravity --chunks 2"]

The package comes from the prebuilt Python 3.12 wheels Grog3D's Hugging Face Space installs
(huggingface.co/spaces/facebook/grog3d, wheels/), with that Space's pinned requirements: seconds to install, where
the source repository (github.com/facebookresearch/grog3d, public since 2026-12-11) compiles flash-attn and five
CUDA packages.  The tool also clones that repository at REPO_COMMIT and records whether the installed package's
pipeline files are the published ones (report.json "wheel_vs_repo").  Python 3.12 is provided by uv, whatever the
VM's own Python is.  The weights (facebook/grog3d, FAIR Noncommercial Research License) are downloaded without the
texture parts unless --texture is given.

When views.zip carries vid2sfm's VGGT driver (grog3d_vggt.py, written by `prepare`), Grog3D runs through it: VGGT-
Omega's depth and cameras are saved (out/vggt_geometry.npz) for an exact-correspondence registration on import,
and --ground replaces VGGT's cameras with the SfM ones before Grog3D generates (out/grounding.json).

Output: <work>/<out-name>/single_repaired.ply (and single.ply), then <work>/grog3d_<out-name>.zip with the meshes,
VGGT geometry, log and environment report.  Bring the mesh back with `python -m vid2sfm.grog3d import <output>
<mesh>`; keep vggt_geometry.npz / grounding.json next to it.

Progress lines are flushed; <work>/DONE or <work>/FAILED marks the end, so the job can run detached and be polled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

SPACE = "facebook/grog3d"
MODEL = "facebook/grog3d"
TEXTURE_ONLY = ["tex_flow.pt", "tex_dec_*", "shape_enc_*"]
REPO = "https://github.com/facebookresearch/grog3d"
REPO_COMMIT = "0522624e62ed656937bc6124c1ad338ef4ed14f0"  # main on 2026-12-11
# files whose behaviour the VGGT driver relies on (prepare_scene, Scene, Geometry, observations, fit_cube)
DRIVER_CONTRACT = ["grog3d/inference/run.py", "grog3d/inference/pipeline.py", "grog3d/models/encoders.py",
                   "grog3d/utils/points.py", "grog3d/inference/gravity.py", "grog3d/config.py"]
MIN_GPU_MB = 48_000  # the repository README: "an NVIDIA GPU with at least 48 GB memory (tested on H100, A100, A40)"


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd, **kw) -> subprocess.CompletedProcess:
    say("$ " + (cmd if isinstance(cmd, str) else " ".join(map(str, cmd))))
    return subprocess.run(cmd, check=True, shell=isinstance(cmd, str), **kw)


def extension_archs(env_dir: Path, runner=subprocess.run) -> str:
    """SASS architectures in the compiled extensions, without shell word-splitting paths.

    The environment path (and extension filenames) may contain spaces, so discovery stays in
    Python and cuobjdump receives each path as one argv entry.
    """
    lines = []
    pattern = re.compile(r"cumesh|flex_gemm|trellis2|nvdiffrast|flash_attn", re.IGNORECASE)
    for path in sorted(Path(env_dir).rglob("*.so")):
        if "site-packages" not in path.parts or not pattern.search(str(path)):
            continue
        try:
            out = runner(["cuobjdump", "--list-elf", str(path)], capture_output=True, text=True).stdout
        except OSError:
            return ""
        archs = sorted(set(re.findall(r"sm_[0-9a-z]+", out)))
        lines.append(f"{path.name}: {' '.join(archs)}")
    return "\n".join(lines)


def write_output_zip(work: Path, out_name: str = "out") -> Path:
    """Zip report, detached-run log (when present), meshes and VGGT geometry with portable entry names."""
    work = Path(work)
    zip_path = work / ("grog3d_out.zip" if out_name == "out" else f"grog3d_{out_name}.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        # Detached callers redirect stdout/stderr to <work>/job.log; include it when it exists.
        for p in [work / "report.json", work / "job.log"]:
            if p.is_file():
                z.write(p, p.name)
        out = work / out_name
        if out.is_dir():
            for p in sorted(out.rglob("*")):
                if p.is_file() and p.suffix.lower() in (".ply", ".glb", ".json", ".txt", ".npz"):
                    z.write(p, f"{out_name}/" + p.relative_to(out).as_posix())
    return zip_path


def compare_with_repo(installed: Path, repo: Path, files=DRIVER_CONTRACT) -> dict:
    """For each file: 'same', 'differs' or 'missing' between the installed package and the repository."""
    def digest(p: Path):
        return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
    res = {}
    for rel in files:
        a, b = digest(installed / rel), digest(repo / rel)
        res[rel] = "missing" if a is None or b is None else ("same" if a == b else "differs")
    return res


def gpu_report() -> dict:
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    if q.returncode:
        raise SystemExit("no NVIDIA GPU visible (nvidia-smi failed)")
    name, mem, cc, drv = [x.strip() for x in q.stdout.splitlines()[0].split(",")]
    return {"gpu": name, "memory_mb": int(float(mem)), "compute_capability": cc, "driver": drv}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("views_zip")
    ap.add_argument("--work", default="/content/grog3d")
    ap.add_argument("--texture", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", default="", help="extra grog3d CLI arguments, one string")
    ap.add_argument("--ground", action="store_true",
                    help="experimental, not recommended: give Grog3D the SfM cameras instead of VGGT-Omega's (on the "
                         "office clip Grog3D then dropped the views whose points moved most; see the README)")
    ap.add_argument("--out-name", default="out", help="output folder under --work (several runs can share one VM)")
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    for m in ("DONE", "FAILED"):
        (work / m).unlink(missing_ok=True)
    report: dict = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "ground": a.ground, "out_name": a.out_name}
    t0 = time.time()
    try:
        report.update(gpu_report())
        say(f"GPU {report['gpu']}, {report['memory_mb']} MB, sm_{report['compute_capability']}, "
            f"driver {report['driver']}")
        if report["memory_mb"] < MIN_GPU_MB:
            raise SystemExit(f"{report['memory_mb']} MB GPU memory; Grog3D needs at least {MIN_GPU_MB} MB")

        views = work / "views"
        shutil.rmtree(views, ignore_errors=True)
        with zipfile.ZipFile(a.views_zip) as z:
            z.extractall(views)
        meta = json.loads((views / "views.json").read_text())
        images = [str(views / f) for f in meta["files"]]
        say(f"{len(images)} views, reference {meta['reference']}")

        if not shutil.which("uv"):
            sh([sys.executable, "-m", "pip", "install", "-q", "uv"])
        sh([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=0.30"])
        from huggingface_hub import snapshot_download

        space = Path(snapshot_download(SPACE, repo_type="space", local_dir=str(work / "space"),
                                       allow_patterns=["wheels/*", "requirements.txt", "README.md"]))
        env_dir = work / "env"
        py = env_dir / "bin" / "python"
        if not py.exists():
            sh(["uv", "venv", "-q", "-p", "3.12", str(env_dir)])
        env = {**os.environ, "UV_INDEX_STRATEGY": "unsafe-best-match", "VIRTUAL_ENV": str(env_dir)}
        t = time.time()
        sh(["uv", "pip", "install", "-q", "--python", str(py), "-r", str(space / "requirements.txt"),
            "huggingface_hub"], env=env)
        sh(["uv", "pip", "install", "-q", "--python", str(py), "--no-deps",
            *map(str, sorted((space / "wheels").glob("*.whl")))], env=env)
        report["install_s"] = round(time.time() - t, 1)
        try:
            from huggingface_hub import HfApi
            report["space_revision"] = HfApi().space_info(SPACE).sha
        except Exception as exc:  # noqa: BLE001 - provenance only
            report["space_revision"] = f"unknown ({type(exc).__name__})"

        # Is the installed package the published source?  The driver relies on these files' behaviour.
        repo = work / "grog3d_repo"
        if not (repo / ".git").exists():
            sh(["git", "clone", "-q", REPO, str(repo)])
        sh(["git", "-C", str(repo), "checkout", "-q", REPO_COMMIT])
        site = subprocess.run([str(py), "-c", "import grog3d, os; print(os.path.dirname(os.path.dirname("
                               "os.path.abspath(grog3d.__file__))))"], capture_output=True, text=True).stdout.strip()
        report["repo_commit"] = REPO_COMMIT
        report["wheel_vs_repo"] = compare_with_repo(Path(site), repo) if site else "grog3d not importable"
        say(f"installed package vs {REPO}@{REPO_COMMIT[:8]}: {report['wheel_vs_repo']}")

        # Which GPU architectures the compiled extensions carry (the Space builds for its own GPU).
        arch = extension_archs(env_dir)
        report["extension_archs"] = arch
        say("extension SASS architectures:\n" + (arch or "(cuobjdump unavailable)"))

        t = time.time()
        weights = work / "weights"
        snapshot_download(MODEL, local_dir=str(weights),
                          ignore_patterns=([] if a.texture else TEXTURE_ONLY) + ["assets/*"])
        report["weights_s"] = round(time.time() - t, 1)
        report["weights_gb"] = round(sum(p.stat().st_size for p in weights.rglob("*") if p.is_file()) / 1e9, 2)
        say(f"weights {report['weights_gb']} GB in {report['weights_s']} s")

        out = work / a.out_name
        shutil.rmtree(out, ignore_errors=True)
        driver = views / "grog3d_vggt.py"
        tail = (["--texture"] if a.texture else []) + (a.extra.split() if a.extra else [])
        if driver.is_file():
            # -I: the driver must not import anything from the (untrusted) views folder it sits in
            cmd = [str(py), "-I", str(driver), "--views", str(views), "--out", str(out), "--weights", str(weights),
                   "--seed", str(a.seed)] + (["--ground"] if a.ground else []) + (["--"] + tail if tail else [])
            report["runner"] = "vid2sfm VGGT driver"
        else:
            if a.ground:
                raise SystemExit("--ground needs views.zip from a vid2sfm with the VGGT driver (re-run prepare)")
            exe = env_dir / "bin" / "grog3d"
            cli = [str(exe)] if exe.exists() else [str(py), "-m", "grog3d"]
            cmd = cli + images + ["--out", str(out), "--weights", str(weights), "--seed", str(a.seed)] + tail
            report["runner"] = "grog3d CLI"
        t = time.time()
        sh(cmd, env={**env, "PATH": f"{env_dir / 'bin'}:{os.environ.get('PATH', '')}",
                     "PYTHONUNBUFFERED": "1"})
        report["grog3d_s"] = round(time.time() - t, 1)
        peak = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip()
        report["gpu_memory_used_after_mb"] = peak
        report["outputs"] = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
        say(f"Grog3D finished in {report['grog3d_s']} s: {report['outputs']}")
        status = "DONE"
    except BaseException as exc:  # noqa: BLE001 - record any failure, including SystemExit
        report["error"] = f"{type(exc).__name__}: {exc}"
        say(f"FAILED: {report['error']}")
        status = "FAILED"
    report["total_s"] = round(time.time() - t0, 1)
    (work / "report.json").write_text(json.dumps(report, indent=2))
    if (work / a.out_name).is_dir():
        shutil.copyfile(work / "report.json", work / a.out_name / "report.json")
    write_output_zip(work, a.out_name)
    (work / status).write_text(json.dumps(report))
    return 0 if status == "DONE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
