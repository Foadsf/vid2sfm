# SPDX-License-Identifier: Apache-2.0
"""Run Grog3D on a Linux GPU VM (Colab, Kaggle, a cluster node) on views from `python -m vid2sfm.grog3d prepare`.

    python grog3d_remote.py views.zip --work /content/grog3d [--texture]

Grog3D's GitHub repository was not public when this was written (December 2026), so the package comes from the
prebuilt Python 3.12 wheels its Hugging Face Space installs (huggingface.co/spaces/facebook/grog3d, wheels/), with
that Space's pinned requirements.  Python 3.12 is provided by uv, whatever the VM's own Python is.  The weights
(facebook/grog3d, FAIR Noncommercial Research License) are downloaded without the texture parts unless --texture
is given.  Output: <work>/out/single_repaired.ply (and single.ply), then <work>/grog3d_out.zip with the meshes,
log and environment report.  Bring the mesh back with `python -m vid2sfm.grog3d import <output> <mesh>`.

Progress lines are flushed; <work>/DONE or <work>/FAILED marks the end, so the job can run detached and be polled.
"""
from __future__ import annotations

import argparse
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
MIN_GPU_MB = 40_000  # the Space README: "a GPU with at least 40 GB (the models keep about 28 GB resident)"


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


def write_output_zip(work: Path) -> Path:
    """Zip report, detached-run log (when present), and meshes with portable entry names."""
    work = Path(work)
    zip_path = work / "grog3d_out.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        # Detached callers redirect stdout/stderr to <work>/job.log; include it when it exists.
        for p in [work / "report.json", work / "job.log"]:
            if p.is_file():
                z.write(p, p.name)
        out = work / "out"
        if out.is_dir():
            for p in sorted(out.rglob("*")):
                if p.is_file() and p.suffix.lower() in (".ply", ".glb", ".json", ".txt"):
                    z.write(p, "out/" + p.relative_to(out).as_posix())
    return zip_path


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
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    for m in ("DONE", "FAILED"):
        (work / m).unlink(missing_ok=True)
    report: dict = {"started": time.strftime("%Y-%m-%dT%H:%M:%S")}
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

        exe = env_dir / "bin" / "grog3d"
        cli = [str(exe)] if exe.exists() else [str(py), "-m", "grog3d"]
        out = work / "out"
        shutil.rmtree(out, ignore_errors=True)
        cmd = cli + images + ["--out", str(out), "--weights", str(weights), "--seed", str(a.seed)]
        if a.texture:
            cmd += ["--texture"]
        if a.extra:
            cmd += a.extra.split()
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
    write_output_zip(work)
    (work / status).write_text(json.dumps(report))
    return 0 if status == "DONE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
