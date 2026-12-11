# SPDX-License-Identifier: Apache-2.0
"""Run SDFleap on a Linux GPU VM (Colab, a cluster node) on a scan from `python -m vid2sfm.sdfleap export`.

    python sdfleap_remote.py scan.zip --work /content/sdfleap [--config large.json] [--commit <sha>]

Clones SDFleap (github.com/ilia-chelak/SDFleap; NVIDIA instant-ngp licence, non-commercial research and evaluation
only) at a pinned commit, runs its own setup.sh (Miniforge, conda environments, torch cu128, Depth Anything 3,
headless instant-ngp with OptiX, PoissonRecon), then scripts/reconstruct.py.  Output: <work>/sdfleap_out.zip with
mesh.ply (in the scan's COLMAP frame, i.e. the vid2sfm SfM frame), mesh_pretrain.ply, the preview renders, the log
and a report of GPU, timings and peak memory.  Bring the mesh back with `python -m vid2sfm.sdfleap import`.

Progress lines are flushed; <work>/DONE or <work>/FAILED marks the end, so the job can run detached and be polled.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import threading
import time
import zipfile
from pathlib import Path

REPO = "https://github.com/ilia-chelak/SDFleap"
COMMIT = "d314e1dfb48400e6aa7f90c10ae992481b25fc94"  # main on 2026-12-09
MIN_GPU_MB = 20_000  # README: 24 GB for the default settings; low-VRAM tips cover 12-16 GB


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd, cwd=None, env=None) -> None:
    say("$ " + " ".join(map(str, cmd)))
    subprocess.run(list(map(str, cmd)), check=True, cwd=cwd, env=env)


def write_output_zip(work: Path) -> Path:
    """Zip report, detached-run log (when present), and nested outputs with portable entry names."""
    work = Path(work)
    zip_path = work / "sdfleap_out.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in [work / "report.json", work / "job.log"]:
            if p.is_file():
                z.write(p, p.name)
        out = work / "out"
        if out.is_dir():
            for p in sorted(out.rglob("*")):
                if p.is_file() and (p.suffix == ".ply" or p.suffix == ".png" or p.suffix == ".json"):
                    z.write(p, "out/" + p.relative_to(out).as_posix())
    return zip_path


def gpu() -> dict:
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    if q.returncode:
        raise SystemExit("no NVIDIA GPU visible (nvidia-smi failed)")
    name, mem, cc, drv = [x.strip() for x in q.stdout.splitlines()[0].split(",")]
    return {"gpu": name, "memory_mb": int(float(mem)), "compute_capability": cc, "driver": drv}


class PeakMemory(threading.Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.peak, self.stop = 0, False

    def run(self) -> None:
        while not self.stop:
            q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True)
            try:
                self.peak = max(self.peak, int(q.stdout.split()[0]))
            except (ValueError, IndexError):
                pass
            time.sleep(5)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scan_zip")
    ap.add_argument("--work", default="/content/sdfleap")
    ap.add_argument("--config", default="large.json")
    ap.add_argument("--commit", default=COMMIT)
    ap.add_argument("--config-json", default="",
                    help='a config written to configs/vid2sfm_override.json and used instead, e.g. '
                         '\'{"parent": "large.json", "prepare": {"da3_chunk_size": 32}}\' (SDFleap\'s low-VRAM tips)')
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    for m in ("DONE", "FAILED"):
        (work / m).unlink(missing_ok=True)
    report: dict = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": a.commit, "config": a.config}
    t0 = time.time()
    peak = PeakMemory()
    try:
        report.update(gpu())
        say(f"GPU {report['gpu']}, {report['memory_mb']} MB, sm_{report['compute_capability']}")
        if report["memory_mb"] < MIN_GPU_MB:
            raise SystemExit(f"{report['memory_mb']} MB GPU memory; SDFleap's defaults need about 24 GB")
        scan = work / "scan"
        shutil.rmtree(scan, ignore_errors=True)
        with zipfile.ZipFile(a.scan_zip) as z:
            z.extractall(scan)
        n_img = len(list((scan / "images").iterdir()))
        say(f"scan: {n_img} images")

        repo = work / "SDFleap"
        if not (repo / ".git").exists():
            sh(["git", "clone", "-q", REPO, repo])
        sh(["git", "-C", repo, "checkout", "-q", a.commit])
        t = time.time()
        env = {**os.environ, "MINIFORGE_DIR": str(work / "miniforge3")}
        sh(["bash", "setup.sh"], cwd=repo, env=env)
        report["setup_s"] = round(time.time() - t, 1)
        say(f"setup finished in {report['setup_s']} s")

        if a.config_json:
            (repo / "configs" / "vid2sfm_override.json").write_text(json.dumps(json.loads(a.config_json), indent=1))
            a.config = "vid2sfm_override.json"
            report["config"] = {"file": a.config, "content": json.loads(a.config_json)}
        conda = work / "miniforge3" / "bin" / "conda"
        out = work / "out"
        shutil.rmtree(out, ignore_errors=True)
        peak.start()
        t = time.time()
        sh([conda, "run", "--no-capture-output", "-n", "sdfleap", "python", "-u", "scripts/reconstruct.py",
            "--scan", scan, "--config", f"configs/{a.config}", "--out", out], cwd=repo,
           env={**env, "PYTHONUNBUFFERED": "1"})
        report["reconstruct_s"] = round(time.time() - t, 1)
        report["outputs"] = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
        say(f"reconstruct finished in {report['reconstruct_s']} s: {report['outputs']}")
        status = "DONE"
    except BaseException as exc:  # noqa: BLE001 - record any failure, including SystemExit
        report["error"] = f"{type(exc).__name__}: {exc}"
        say(f"FAILED: {report['error']}")
        status = "FAILED"
    peak.stop = True
    report["gpu_memory_peak_mb"] = peak.peak
    report["total_s"] = round(time.time() - t0, 1)
    (work / "report.json").write_text(json.dumps(report, indent=2))
    write_output_zip(work)
    (work / status).write_text(json.dumps(report))
    return 0 if status == "DONE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
