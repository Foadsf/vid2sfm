# SPDX-License-Identifier: Apache-2.0
"""Build Vid2SfM.app and its .dmg for macOS on Linux x86_64. No Mac and no Apple SDK.

    python packaging/macos/build.py arm64      # python-build-standalone plus wheels for Apple silicon
    python packaging/macos/build.py x86_64     # conda-forge (pycolmap has no Intel wheel) plus wheels for Intel
    python packaging/macos/build.py x86_64 --update-lock     # solve the conda-forge environment anew

PyInstaller cannot make a program for another system, so the app carries a whole Python with its packages:
nothing of the target is run during the build. Needs uv, git, cmake, a C compiler, the zlib, bzip2, lzma and
OpenSSL headers, and mkfs.hfsplus (hfsprogs). Everything else is fetched as pinned in toolchain.toml.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TOOLS = HERE / ".tools"
sys.path.insert(0, str(HERE))
import check  # noqa: E402
import macho  # noqa: E402

# read, not imported: the program's own dependencies need not be installed where it is built
__version__ = re.search(r'^__version__ = "([^"]+)"', (ROOT / "vid2sfm" / "__init__.py").read_text(encoding="utf-8"), re.M)[1]  # type: ignore[index]

LEAST = "15.0"  # the oldest macOS the app runs on: what the opencv wheels ask for
TRIPLE = {"arm64": "aarch64", "x86_64": "x86_64"}
CONDA_SPEC = ["python=3.12", "numpy", "pycolmap=4.*=cpu*", "pyside6", "qt6-charts"]

# The same Qt modules that packaging/vid2sfm.spec leaves out of the Linux and Windows programs.
QT_UNUSED = ("3DAnimation", "3DCore", "3DExtras", "3DInput", "3DLogic", "3DRender", "DataVisualization",
             "Designer", "Help", "Location", "Multimedia", "MultimediaWidgets", "Pdf", "PdfWidgets", "Positioning",
             "Qml", "Quick", "Quick3D", "QuickWidgets", "Sensors", "SerialPort", "Sql", "Svg", "SvgWidgets", "Test",
             "TextToSpeech", "WebChannel", "WebEngineCore", "WebEngineQuick", "WebEngineWidgets", "WebSockets")
QT_PLUGINS = {"platforms", "styles", "imageformats", "iconengines", "platforminputcontexts", "networkinformation",
              "tls", "generic"}


def run(*cmd: object, **kw: object) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)  # type: ignore[call-overload]


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name: str) -> Path:
    spec = tomllib.loads((HERE / "toolchain.toml").read_text(encoding="utf-8"))[name]
    archive = TOOLS / "downloads" / spec["url"].rsplit("/", 1)[-1]
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists() or sha256(archive) != spec["sha256"]:
        print(f"downloading {spec['url']}", flush=True)
        with urllib.request.urlopen(spec["url"], timeout=300) as r, open(archive, "wb") as f:
            shutil.copyfileobj(r, f)
    if sha256(archive) != spec["sha256"]:
        archive.unlink()
        raise SystemExit(f"{name}: SHA-256 mismatch")
    if archive.name.endswith((".tar.gz", ".tar.xz")):
        dest = TOOLS / name
        if not (dest / spec["bin"]).exists():
            with tarfile.open(archive) as t:
                t.extractall(dest, filter="tar")
        return dest / spec["bin"]
    program = TOOLS / name / spec["bin"]
    program.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(archive, program)
    program.chmod(0o755)
    return program


def libdmg() -> tuple[Path, Path]:
    spec = tomllib.loads((HERE / "toolchain.toml").read_text(encoding="utf-8"))["libdmg-hfsplus"]
    src = TOOLS / "libdmg-hfsplus"
    dmg, hfs = src / "build" / "dmg" / "dmg", src / "build" / "hfs" / "hfsplus"
    if not (dmg.exists() and hfs.exists()):
        if not src.exists():
            run("git", "clone", "--quiet", spec["repo"], src)
        run("git", "-C", src, "checkout", "--quiet", spec["commit"])
        run("cmake", "-S", src, "-B", src / "build", "-DCMAKE_BUILD_TYPE=Release", stdout=subprocess.DEVNULL)
        run("cmake", "--build", src / "build", "--target", "dmg-bin", "hfsplus", "-j", "4",
            stdout=subprocess.DEVNULL)
    return dmg, hfs


def standalone_python(home: Path) -> None:
    """Apple silicon: a relocatable CPython."""
    fetch("python-arm64")  # checks the SHA-256
    shutil.copytree(TOOLS / "python-arm64" / "python", home, symlinks=True)


def conda_python(home: Path, update_lock: bool) -> None:
    """Intel: CPython, pycolmap, numpy and Qt from conda-forge, at the versions and checksums of the lock file."""
    mamba, lock = fetch("micromamba"), HERE / "conda-osx-64.lock"
    env = dict(os.environ, CONDA_OVERRIDE_OSX=LEAST, MAMBA_ROOT_PREFIX=str(TOOLS / "mamba"))
    base = [mamba, "create", "-y", "-q", "-p", home, "--platform", "osx-64", "--override-channels", "--no-rc"]
    if update_lock or not lock.exists():
        run(*base, "-c", "conda-forge", *CONDA_SPEC, env=env)
        lock.write_text(explicit_lock(home / "conda-meta"), encoding="utf-8", newline="\n")
        print(f"wrote {lock}")
    else:
        run(*base, "-f", lock, env=env)


def explicit_lock(meta: Path) -> str:
    """An @EXPLICIT environment file from what was installed: every package's address and SHA-256, each
    package after those it depends on."""
    records = {r["name"]: r for r in (json.loads(p.read_text(encoding="utf-8")) for p in meta.glob("*.json"))}
    done: dict[str, str] = {}

    def add(name: str, above: tuple[str, ...]) -> None:
        if name in done or name not in records or name in above:
            return
        for need in sorted(records[name].get("depends", [])):
            add(need.split()[0], (*above, name))
        done[name] = f"{records[name]['url']}#sha256:{records[name]['sha256']}"

    for name in sorted(records):
        add(name, ())
    return "\n".join(["# osx-64, written by: python packaging/macos/build.py x86_64 --update-lock", "@EXPLICIT",
                      *done.values(), ""])


def install_wheels(site: Path, arch: str) -> None:
    """Vid2SfM and the wheels for the target Mac, each at the version and checksum of the lock file."""
    wheels = HERE / "dist"
    shutil.rmtree(wheels, ignore_errors=True)
    run("uv", "build", "--wheel", "--out-dir", wheels, ROOT)
    target = ["--target", site, "--python-version", "3.12", "--python-platform", f"{TRIPLE[arch]}-apple-darwin",
              "--only-binary", ":all:", "--no-deps"]
    env = dict(os.environ, MACOSX_DEPLOYMENT_TARGET=LEAST)
    run("uv", "pip", "install", *target, "--require-hashes", "-r", HERE / f"requirements-{arch}.txt", env=env)
    run("uv", "pip", "install", *target, next(wheels.glob("vid2sfm-*.whl")), env=env)
    shutil.copy2(HERE / "vid2sfm_portable.py", site / "vid2sfm_portable.py")
    shutil.copy2(ROOT / "packaging" / "entry.py", site / "vid2sfm_entry.py")


def remove(*paths: Path) -> None:
    for p in paths:
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        else:
            p.unlink(missing_ok=True)


def prune(app: Path, arch: str) -> None:
    """Take out what the program never loads, and the other processor's half of universal files."""
    launcher, home, site = check.layout(app)
    lib = home / "lib"
    remove(home / "include", home / "conda-meta", home / "man", home / "share" / "man", home / "share" / "doc",
           home / "share" / "terminfo", home / "share" / "info", lib / "pkgconfig", lib / "cmake",
           home / "sbin", home / "libexec", home / "shiboken6_generator", *lib.glob("tdbc*"), *lib.glob("thread*"),
           *(lib / "python3.12" / n for n in ("test", "idlelib", "tkinter", "turtledemo", "ensurepip")),
           *lib.glob("python3.12/lib-dynload/_tkinter*"), *lib.glob("python3.12/config-*"), *lib.glob("*.a"),
           *lib.glob("tcl*"), *lib.glob("tk*"), *lib.glob("itcl*"), *lib.glob("libtcl*"), *lib.glob("libtk*"),
           *site.glob("matplotlib*"), site / "mpl_toolkits", site / "bin")
    pyside = site / "PySide6"
    remove(*(pyside / n for n in ("examples", "include", "typesystems", "glue", "support", "scripts", "doc")),
           *pyside.glob("*.app"), pyside / "Qt" / "qml", pyside / "Qt" / "libexec", pyside / "Qt" / "translations",
           home / "lib" / "qt6" / "qml")
    for module in QT_UNUSED:
        remove(*pyside.glob(f"Qt{module}.*"))
    for plugins in (pyside / "Qt" / "plugins", lib / "qt6" / "plugins"):
        if plugins.is_dir():
            remove(*(p for p in plugins.iterdir() if p.name not in QT_PLUGINS))
    for cache in list(home.rglob("__pycache__")):
        shutil.rmtree(cache)
    for p in list(home.rglob("*")):
        if p.name.endswith((".o", ".a")) and p.is_file():
            p.unlink()

    for p in check.binaries(app):
        if p != launcher and not macho.thin(p, arch):
            print(f"removed, not for {arch}: {p.relative_to(app)}")
            p.unlink()

    # Qt libraries that nothing left over loads, and plug-ins that need a library that was never there.
    executables = [launcher, home / "bin" / "python3.12", lib / "libpython3.12.dylib"]
    for p in check.binaries(app):
        if "plugins" in p.parts and check.closure([p], executables, arch, app)[1]:
            print(f"removed, plug-in with a missing library: {p.relative_to(app)}")
            p.unlink()
    files = check.binaries(app)
    reached, _ = check.closure(check.roots_of(files) + executables, executables, arch, app)
    used = {os.path.realpath(p) for p in reached}
    for framework in [*(pyside / "Qt" / "lib").glob("*.framework")]:
        if not any(u.startswith(os.path.realpath(framework) + os.sep) for u in used):
            shutil.rmtree(framework)
    for dylib in lib.glob("libQt6*.dylib"):
        if not dylib.is_symlink() and os.path.realpath(dylib) not in used:
            dylib.unlink()
    for p in list(app.rglob("*")):
        if p.is_symlink() and not p.exists():
            p.unlink()


def bundle(app: Path, arch: str) -> None:
    launcher, home, _site = check.layout(app)
    launcher.parent.mkdir(parents=True, exist_ok=True)
    run(fetch("zig"), "cc", "-target", f"{TRIPLE[arch]}-macos.11.0", "-O2", "-Wall", "-Wextra",
        "-Wl,-headerpad_max_install_names",  # room for rcodesign's load command on Intel
        "-o", launcher, HERE / "launcher.c")
    launcher.chmod(0o755)
    (app / "Contents" / "Info.plist").write_bytes(plistlib.dumps({
        "CFBundleDevelopmentRegion": "en",
        "CFBundleDisplayName": "Vid2SfM",
        "CFBundleExecutable": "vid2sfm",
        "CFBundleIdentifier": "org.vid2sfm.Vid2SfM",
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": "Vid2SfM",
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": __version__,
        "CFBundleVersion": __version__,
        "LSMinimumSystemVersion": LEAST,
        "NSHighResolutionCapable": True,
    }))
    (app / "Contents" / "PkgInfo").write_text("APPL????", encoding="ascii")
    # compiled once here: the signed app must not be written to when it runs
    # no check: some packages carry files that are not meant to compile (templates, Python 2 examples)
    subprocess.run(["uv", "run", "--no-project", "--python", "3.12", "python", "-m", "compileall", "-q", "-j", "0",
                    "--invalidation-mode", "unchecked-hash", "-s", str(app), str(home / "lib" / "python3.12")],
                   check=False, stdout=subprocess.DEVNULL)


def sign(app: Path) -> None:
    """Ad-hoc signatures: Apple silicon runs no unsigned code. First every file, then the app as a whole."""
    rcodesign = fetch("rcodesign")
    launcher = check.layout(app)[0]
    files = [p for p in check.binaries(app) if p != launcher]
    print(f"signing {len(files)} Mach-O files", flush=True)
    for p in files:
        subprocess.run([str(rcodesign), "sign", str(p)], check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    done = subprocess.run([str(rcodesign), "sign", str(app)], capture_output=True, text=True)
    if done.returncode:
        raise SystemExit("rcodesign could not sign the app:\n" + "\n".join((done.stdout + done.stderr).splitlines()[-25:]))


def tree(top: Path) -> dict[str, object]:
    """What is in a folder: size and mode of each file, target of each link."""
    out: dict[str, object] = {}
    for folder, dirs, files in os.walk(top):
        for name in files + [d for d in dirs if os.path.islink(os.path.join(folder, d))]:
            p = Path(folder) / name
            key = p.relative_to(top).as_posix()
            out[key] = os.readlink(p) if p.is_symlink() else (p.stat().st_size, sha256(p), os.access(p, os.X_OK))
    return out


def disk_image(app: Path, target: Path, work: Path) -> None:
    """A compressed .dmg with the app and a link to /Applications, then read back and compared file by file."""
    dmg, hfs = libdmg()
    mkfs = shutil.which("mkfs.hfsplus") or shutil.which("mkfs.hfsplus", path="/usr/sbin:/sbin")
    if not mkfs:
        raise SystemExit("mkfs.hfsplus not found: install hfsprogs")
    stage = app.parent
    want = tree(app)
    size = sum(p.lstat().st_size + 8192 for p in stage.rglob("*"))
    raw, back = work / "image.hfs", work / "image.back.hfs"
    with open(raw, "wb") as f:
        f.truncate(int(size * 1.15) + 64 * 1024 * 1024)
    run(mkfs, "-v", "Vid2SfM", raw, stdout=subprocess.DEVNULL)
    # addall copies what a link points to, so the links are taken out first and made again in the image
    links = {key: value for key, value in want.items() if isinstance(value, str)}
    for key in links:
        (app / key).unlink()
    run(hfs, raw, "addall", stage, stdout=subprocess.DEVNULL)
    for key, value in links.items():
        (app / key).symlink_to(value)
        subprocess.run([str(hfs), str(raw), "symlink", f"/Vid2SfM.app/{key}", str(value)], check=True,
                       stdout=subprocess.DEVNULL)
    run(hfs, raw, "symlink", "/Applications", "/Applications", stdout=subprocess.DEVNULL)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    run(dmg, "build", raw, target, stdout=subprocess.DEVNULL)

    out = work / "extracted"
    out.mkdir()
    run(dmg, "extract", target, back, stdout=subprocess.DEVNULL)
    run(hfs, back, "extractall", "/Vid2SfM.app", out, stdout=subprocess.DEVNULL)
    got = tree(out)
    different = sorted(k for k in want.keys() | got.keys() if want.get(k) != got.get(k))
    if different:
        sample = "\n".join(f"  {k}: staged {want.get(k)!s:.80}, in the image {got.get(k)!s:.80}" for k in different[:15])
        raise SystemExit(f"the disk image differs from the app in {len(different)} entries:\n{sample}")
    print(f"disk image holds all {len(want)} files and links of the app unchanged")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arch", choices=["arm64", "x86_64"])
    ap.add_argument("--update-lock", action="store_true", help="x86_64: solve the conda-forge environment anew")
    args = ap.parse_args()
    if sys.platform != "linux":
        raise SystemExit("the macOS programs are built on Linux (mkfs.hfsplus has no port to other systems)")

    work = HERE / "work" / args.arch
    shutil.rmtree(work, ignore_errors=True)
    app = work / "stage" / "Vid2SfM.app"
    launcher, home, site = check.layout(app)
    home.parent.mkdir(parents=True)
    if args.arch == "arm64":
        standalone_python(home)
    else:
        conda_python(home, args.update_lock)
    install_wheels(site, args.arch)
    bundle(app, args.arch)
    prune(app, args.arch)
    sign(app)
    problems = check.check(app, args.arch)
    if problems:
        for p in problems[:80]:
            print(f"FAIL {p}", file=sys.stderr)
        raise SystemExit(f"{len(problems)} problem(s) in {app}")
    target = ROOT / "release" / f"vid2sfm-{__version__}-macos-{args.arch}.dmg"
    disk_image(app, target, work)
    print(f"built {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
