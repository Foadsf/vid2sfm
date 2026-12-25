# vid2sfm

Monocular video → metric-ready 3D. A keyframe gate (sharpness + GRIC parallax), GRIC/MAGSAC++-verified view graphs, COLMAP 4 / GLOMAP structure-from-motion, a rolling-shutter + focus-breathing bundle adjustment that is only adopted when the data supports it, surface meshing, and export to every common point-cloud, mesh and CAD format at full precision. A turntable mode handles object-on-platter captures (masks, circular pairs, +Z platter frame, ArUco metric scale). **Vid2SfM Studio** is an MVVM PySide6/OpenGL desktop front end for the same engine.

Apache-2.0. Cross-platform (Windows, Linux, macOS), vendor-neutral acceleration first: OpenCL (as OpenCL C or SPIR-V) for vid2sfm's own kernels, ONNX Runtime with DirectML/OpenVINO/ROCm/CoreML ahead of CUDA, OpenGL 3.3 core for the viewer. What is accelerated today is listed under [Compute](#compute), including what is not.

## Install

### Portable binaries (Releases)

Self-contained, hardware/vendor-agnostic builds for **Windows (x86_64 `.exe`)**, **Linux (x86_64, arm64 single-file binaries)**, and **macOS (arm64, x86_64 `.dmg`)** are published on the [Releases](https://github.com/Foadsf/vid2sfm/releases) page with `SHA256SUMS.txt`. Each build bundles Python, pycolmap 4, OpenCascade (AP242 STEP), PySide6/OpenGL Studio, the format libraries, and the SPIR-V sharpness kernel while binding dynamically to the host's OpenGL/OpenCL drivers.

The macOS disk images are built on Linux (`python packaging/macos/build.py arm64` or `x86_64`), without a Mac or Apple's SDK: the app carries a whole Python with its packages, every file in it is signed ad hoc and checked for missing libraries. They need macOS 15 or newer and are not notarised, so Gatekeeper asks before the first start. A real Mac is only used by the `Mac check` workflow, which is started by hand.

- Double-click (or run with no arguments, or `vid2sfm studio`) to open **Vid2SfM Studio**.
- Pass CLI flags or video paths to run headless (`vid2sfm clip.mp4`, `vid2sfm --help`, `vid2sfm --selftest --gui`).

### From source

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[all]"
```

`[all]` = `gui` (PySide6, PyOpenGL), `opencl` (pyopencl), `onnx` (onnxruntime), `step` (cadquery-ocp for AP242 STEP), `test`. The core needs only NumPy, SciPy, OpenCV, pycolmap ≥ 4 and the format libraries. `ffmpeg`/`ffprobe` on `PATH` enable 16-bit lossless frame extraction; without them OpenCV decodes 8-bit frames.

Optional external engines are found on `PATH`: OpenMVS (`DensifyPointCloud`, `ReconstructMesh`, `RefineMesh`, `TextureMesh`) for dense surfaces, Brush or OpenSplat for 3D Gaussian splats, `glomap`/`colmap`, OpenMVG and AliceVision binaries.

## Command line

```powershell
vid2sfm walkaround.mp4                         # -> walkaround_3d\
vid2sfm part.mp4 -o out --mesh-formats step,stl,glb --pc-formats e57,laz
vid2sfm spin_low.mp4 spin_high.mp4 --turntable  # two elevation rings
vid2sfm spin.mp4 --turntable --focal-px 1452    # known intrinsics (pixels at the video's resolution)
vid2sfm walk.mp4 --focal-mm 4.3 --sensor-width-mm 5.6   # same, from the lens and the sensor's long side
vid2sfm --generate-turntable-mat mat.svg        # printable A4 ArUco mat (print at 100 %)
vid2sfm --list-algos                            # engines, SPDX licences, availability
vid2sfm --list-devices                          # devices, and what --compute-backend resolves to here
```

`vid2sfm --help` documents every option. Useful ones: `--sfm-algo` (default `glomap`), `--readout-fraction` (rolling-shutter readout as a fraction of the frame time, 0 = global shutter), `--breathing auto|on|off`, `--mesher auto|openmvs|poisson|alpha|none`, `--metric-scale` / `--metric-unit`, `--json-progress` for machine-readable progress, `--force` to ignore the stage cache. Ctrl+C aborts cleanly and kills child process trees.

**Known intrinsics.** `--focal-px` (or `--focal-mm` with `--sensor-width-mm`, plus optional `--principal-point CX,CY`) writes the camera into COLMAP's database as a focal prior, keeps the focal fixed in COLMAP and GLOMAP mapping, and turns `--breathing auto` off (a known focal is a fixed-focus claim; `--breathing on` still overrides). Distortion is still estimated. Use it whenever the video alone cannot determine the focal length, above all for a single-ring turntable without the ArUco mat: on the synthetic turntable it cuts the rotation error from 8.1° to 0.006° and the structure error 350-fold. External `glomap`/OpenMVG/AliceVision binaries receive the prior in the database but cannot be told to hold it; the log says so. Exit codes: 0 ok, 1 error, 3 licence gate, 130 aborted.

Output folder: `pointclouds/cloud.{ply,pcd,las,laz,e57,xyz}`, `meshes/model.{step,glb,gltf,obj,ply,stl,3mf,dae,off,vtk,x3d}`, `sparse/` (COLMAP binary model), `manifest.json` (input SHA-256, full config, keyframe/SfM/BA/surface reports, frame and unit, every file written and every format skipped with the reason), and `_work/` (frames, database, stage cache).

## Compute

`vid2sfm/compute.py` keeps one table of the accelerators vid2sfm can reach, and resolves `--compute-backend` against it. The manifest's `compute` section records what actually ran, with a note for everything that was asked for but is not available; `--list-devices --compute-backend X` shows the same before a run. There are three stacks:

| Stack | Used for | Devices |
|---|---|---|
| vid2sfm kernels | keyframe sharpness | OpenCL, as OpenCL C built by the driver (fp64 accumulation where `cl_khr_fp64` exists) or as the SPIR-V module `vid2sfm/kernels/tenengrad_f32.spv` on devices that accept IL |
| ONNX Runtime | ONNX feature matchers | whichever execution providers are installed |
| PyTorch | aViT retrieval, VGGT | cuda / xpu / mps / cpu, as the torch build allows |

There is no Vulkan compute path. `vulkan-spirv` remains a request name: it prefers a SPIR-V-capable OpenCL device and ONNX Runtime's WebGPU provider, and the run log says so. The SPIR-V kernel is hand-written assembly (`.spvasm`), assembled and validated for OpenCL 1.2 and 2.2 by `tools/build_kernels.py` with SPIRV-Tools, so no OpenCL C → SPIR-V compiler is needed. Writing SPIR-V directly is the approach of the Octave AOT compiler design.

Dispatch follows that design's runtime tiers. Batches below `VID2SFM_GPU_MIN_ELEMS` (65,536) stay on the CPU. Above that, the first batch runs on both the device and the CPU: the faster one is kept, and the results must agree to 1e-4 or the device is dropped for the run (`VID2SFM_DISPATCH=measure|gpu|cpu` overrides). Each keyframe window is scored in one launch, and the device buffers persist between launches.

On this laptop, for three 1920 × 1080 frames:

| Path | Time per batch | Max difference vs CPU |
|---|---|---|
| NVIDIA RTX A2000, OpenCL C, fp64 | 10–22 ms | 3.6e-15 |
| Intel UHD, SPIR-V, fp32 | 35 ms | 1.4e-8 |
| NumPy/OpenCV CPU | 145 ms | (reference) |

Still on the CPU: bundle adjustment (SciPy), meshing, completion carving and MAGSAC/GRIC.

## Pair retrieval

Which keyframes get matched decides whether loop closures and turntable rings join up. By default vid2sfm matches a sequential window plus exponentially spaced strides, and turntable rings are joined by a mean-RootSIFT signature. `--retrieval avit` replaces that signature with features from an [Active Vision Transformer](https://www.shinjeongkim.com/avit/) (Fry, Kim et al., arXiv 2611.39952; code MIT). aViT reads a frame through a few foveated glimpses into a 32 × 32 canvas that predicts the full-frame features of its backbone, at a fraction of the cost. Each frame is covered with square tiles, so a 16:9 or portrait frame is not centre-cropped. The top `--retrieval-topk` frames outside the sequential window become extra candidate pairs.

Measured on the phone footage, using SfM covisibility as ground truth (frames sharing ≥ 20 points, temporal neighbours excluded): aViT ranks overlapping frames at mAP 0.65 against 0.58 for mean RootSIFT. The full reconstruction did not improve on that 35-keyframe clip: 133 extra candidate pairs, 6 more verified pairs, 35/35 registered either way, 10,281 vs 10,372 points. The sequential window already covers a short clip; retrieval is for long videos and multi-ring turntables, which these test sets don't contain. It is therefore opt-in, and the default is unchanged.

Install it with `pip install --no-deps git+https://github.com/nmjfry/active-vision-transformers` and put `avit_dinov2_vitb14_reg_512.pt` (Apache-2.0 weights, 402 MB, from huggingface.co/Small-ML/aViT) in `%LOCALAPPDATA%\vid2sfm\models` (or `$VID2SFM_MODEL_DIR`), or pass `--avit-checkpoint`. Checkpoints are loaded with `torch.load(weights_only=True)`, so the file cannot run code. The VGGT-Omega encoder checkpoints are non-commercial and need `--allow-noncommercial-weights`; the manifest records the weights' licence.

## Scan completion

A video never sees everything: the backs of furniture, the floor under a desk, the top of a cabinet. Learned scan completion such as [GenComplete](https://ychgoaround.github.io/projects/GenComplete/) (Chi et al., arXiv 2612.09978) fills those gaps. It conditions a TRELLIS.2 shape prior on the observed surface, on an occupied/free/unknown observation volume and optionally on posed RGB frames, and one of its input settings is a reconstruction from a few RGB frames.

`--completion-package` writes exactly that conditioning to `<out>/completion/`: `scan_surface.ply`, `observation_volume.npz` (labels 0 unknown / 1 free / 2 occupied, an unsigned distance field, origin and voxel size), `frames/` with a nerfstudio-style `transforms.json`, and `package.json` describing it all. Free space comes from the SfM tracks (each camera saw each of its points, so the segment between them is empty), plus a conservative z-buffer over the dense cloud when OpenMVS produced one.

`--complete-cmd "<tool> {package} {output}"` then runs a completion tool and labels every vertex of its mesh as observed, generated (in unobserved space) or conflict (in space the cameras saw as empty). The result goes to `completion/completed_provenance.ply` with a `provenance` vertex property; generated geometry is tinted magenta and conflicts red. The measured model and its exports are never modified: generated geometry is a plausible guess, not a measurement. Placeholders: `{package} {volume} {surface} {frames} {transforms} {output} {python}`; the tool writes its mesh in the package's world coordinates.

GenComplete's code and weights are not released yet (December 2026) and no licence is published, so vid2sfm ships no wrapper for it; the package and the command template are the integration point once it is.

### Grog3D

[Grog3D](https://huggingface.co/facebook/grog3d) (Meta) turns a few unposed images into a complete scene mesh. VGGT-Ω supplies points for the visible surfaces and a TRELLIS.2 flow model generates the rest. On its own it returns a mesh in the first image's camera frame, in VGGT-Ω's arbitrary units, with nothing to say which parts were seen. `--grog3d --allow-noncommercial-weights` adds what vid2sfm knows:

1. **Views**: the reference view is the keyframe that sees the most SfM points; the others are added greedily to cover the points not yet seen. All of them come from the reference's camera and are undistorted with the calibrated lens model, because VGGT-Ω assumes a pinhole camera.
2. **Registration**: the best of three methods, chosen by what the run left next to the mesh:
   - **VGGT geometry saved** (`vggt_geometry.npz`, the default with the remote tool): each SfM point has a known pixel in each view that saw it, and VGGT-Ω's 3D point at that pixel is its exact partner. VGGT-Ω places each view with its own small pose and depth-scale error (2–7° and up to 12 % against SfM on the office clip), so no single similarity fits every view. Each view therefore gets its own similarity from its pairs (RANSAC over three-pair fits, then Umeyama on the consensus), and every vertex moves by an inverse-distance blend of these, weighted by its distance to each view's VGGT points. This piecewise map competes with ICP. Each is fitted on one half of the SfM points and scored on the other half, both ways round, and the better held-out score wins (`heldout_agreement` in `registration.json`). The map bends the mesh, so `edge_stretch_vs_global` is recorded, and `grog3d_to_world` is then only the global part.
   - **ICP** (a bare mesh, or when it wins): the reference camera's SfM pose fixes rotation and origin. The scale is the median depth ratio of SfM points along the reference view's rays, and a trimmed Sim(3) ICP refines the result.
   - **Grounded** (`grounding.json`, experimental): the mesh is already in the SfM reference camera's frame times one recorded scale (see below), so no fit is needed.

   Each input view's share of its SfM points on the mesh is reported, with a warning under 20 %: a whole region missing or misplaced can hide inside a passable overall figure.

   Whatever the method, the run is rejected, and nothing labelled, unless at least half the SfM points lie within two voxels of the mesh.
3. **Provenance**: the registered mesh is labelled observed / generated / conflict against the observation volume, as above, and written to `completion/grog3d/completed_provenance.ply`. `registration.json` records the views, the method, the fit and the 4×4 `grog3d_to_world` transform. A textured GLB stays in Grog3D's frame; apply that matrix to place it.

On a laptop, run Grog3D on a rented GPU instead, in three steps:

```powershell
python -m vid2sfm.grog3d prepare <output>          # writes completion/grog3d/views.zip
# on a Linux GPU VM with >= 48 GB (Colab A100/H100/G4, a cluster node):
#   python tools/grog3d_remote.py views.zip --work /content/grog3d [--ground]   ->  grog3d_out.zip
python -m vid2sfm.grog3d import <output> <out/single_repaired.ply>   # keep the files beside the mesh
```

`views.zip` holds the undistorted views, `views.json`, the views' SfM cameras and observations (`sfm_views.npz`), and `grog3d_vggt.py`. That small numpy-only driver runs inside Grog3D's environment on the VM, without changing Grog3D's code. It wraps Grog3D's `prepare_scene`, the step that turns VGGT-Ω's per-view depth, confidence and cameras into the points the flow models are conditioned on:

- **Always**: it saves VGGT-Ω's geometry, which the registration above uses.
- **With `--ground`** (experimental, **not recommended**): it replaces VGGT-Ω's cameras with the SfM poses (camera 0's frame, in VGGT's scale) and the SfM intrinsics. It refits each view's depth map (scale and offset) to the SfM depths that view saw, then recomputes the points and the scene cube. VGGT-Ω's camera tokens and the image features stay as they were. On the office clip, Grog3D received the corrected points but generated almost no surface for the two views whose points moved most, so the import's per-view check rejects that region. The flow models evidently trust their camera tokens over moved points.

`tools/grog3d_remote.py` installs from the prebuilt Python 3.12 wheels and pinned requirements of Grog3D's Hugging Face Space, using uv. That takes seconds, whereas the source repository's `install.sh` compiles flash-attn and five CUDA packages. The wheels carry sm_80, sm_86, sm_89, sm_90 and sm_120 code, so A100, L40S, H100 and Blackwell GPUs all work. Grog3D's code was published on 2026-12-11 at [facebookresearch/grog3d](https://github.com/facebookresearch/grog3d), under the same FAIR Noncommercial Research License as the weights. The tool clones it at a pinned commit and records in `report.json` whether the installed package's pipeline files are the published ones (`wheel_vs_repo`). It then downloads the weights (texture parts only with `--texture`), runs Grog3D through the driver, and zips the meshes, VGGT geometry and a report of the GPU, timings and memory. `--extra` passes Grog3D's own options (`--gravity`, `--chunks N`, the outdoor point filters), and `--out-name` lets several runs share one VM.

### SDFleap meshing

[SDFleap](https://github.com/ilia-chelak/SDFleap) (Chelak et al., arXiv 2612.08739) turns a COLMAP scan into a sharp mesh. It fuses Depth Anything 3 depth maps, carves the free space, runs envelope Poisson, then refines a neural SDF photometrically. Its own front end re-runs COLMAP from the raw photos. `python -m vid2sfm.sdfleap export <output>` hands it vid2sfm's model instead: keyframe-gated, motion-segmented, rolling-shutter-aware, optionally with known intrinsics. The result is the scan layout SDFleap reads, in `sdfleap/scan/`:

- text COLMAP model with one shared PINHOLE camera, as SDFleap requires;
- frames undistorted by pycolmap;
- frames whose intrinsics still differ (focal breathing) resampled to a common camera with the exact homography K·Kᵢ⁻¹, and their observations moved with them;
- in turntable mode, the object masks undistorted into the alpha channel, which SDFleap's `object_masked.json` uses for bounds and culling.

`scan.json` names the config (`object_masked`, `object_womask` or `large`) and the `reconstruct.py` command. SDFleap needs Linux or WSL2, CUDA 12.8 and a GPU with 24 GB or more (16 GB with its low-VRAM settings), so this laptop's GPU is too small. Its code is under NVIDIA's non-commercial instant-ngp licence. On a rented GPU, in three steps:

```powershell
python -m vid2sfm.sdfleap export <output>          # writes sdfleap/scan/ and sdfleap/scan.zip
# on a Linux GPU VM (a Colab L4 is enough):
#   python tools/sdfleap_remote.py scan.zip --work /content/sdfleap \
#       --config-json '{"parent": "large.json", "prepare": {"da3_chunk_size": 32}}'   ->  sdfleap_out.zip
python -m vid2sfm.sdfleap import <output> <out/mesh.ply>
```

`tools/sdfleap_remote.py` clones SDFleap at a pinned commit, runs its own `setup.sh` (Miniforge, torch cu128, Depth Anything 3, instant-ngp built from source, PoissonRecon), then `reconstruct.py`. It zips the meshes, the preview renders, the log and a report of the GPU, timings and peak memory. `DONE` / `FAILED` marker files let the job run detached and be polled.

`python -m vid2sfm.sdfleap import <output> <mesh.ply>` accepts the mesh only if at least half the SfM points lie within two voxels of it, so a mesh in the wrong frame is rejected. Poisson closes the surface everywhere, including space no camera saw. Each vertex is therefore labelled observed / generated / conflict against the observation volume (`sdfleap/mesh_provenance.ply`). The `large` config marches the SDF at 2048³, which gives tens of millions of faces. A mesh above `--max-faces` (default 4 M) is read from disk through a memory map and decimated by vertex clustering before labelling. Agreement is then measured against the full-resolution vertices, because the clustering itself moves the surface by up to one cell.

### GaussianDiT

[GaussianDiT](https://github.com/GaussianDiT/GaussianDiT) (Yang et al., arXiv 2612.02454; MIT code) generates and completes indoor 3D Gaussian scenes. A VAE encodes a scene into one latent per 32 cm cell of a fixed metric lattice, and a rectified-flow transformer denoises one token per 64 cm block while holding "known" tokens fixed. Its own tools offer only two synthetic masks, a half-plane and a box. `python -m vid2sfm.gaussiandit export <output>` writes what a real scan needs, to `completion/gaussiandit/`:

- `scene.ply`: the observed scene as a degree-0 3DGS PLY, in GaussianDiT's evaluation frame (metres, z up, xy centred, floor at z = −1.28 m). It uses the Brush/OpenSplat splats when present, otherwise the measured surface as small isotropic Gaussians.
  - **Gravity**: the direction perpendicular to every camera's x axis. Hand-held capture keeps the image level while the phone pitches, so the mean "image up" would tilt with the pitch.
  - **Floor**: the lowest well-populated height band along gravity, not the largest one, which is usually a desk.
  - **Scale**: from a metric reconstruction, `--metres-per-unit`, or `--camera-height` (an assumed phone height above the floor).
  - **Frame**: GaussianDiT's own translation rule is applied first, so its store conversion leaves the coordinates unchanged.
- `cells.npz`: the observation volume resampled onto the 32 cm lattice (unknown / free / occupied fractions per cell). After `tokenize()`, `known_token_mask(tok["blocks"], scene.lo, tok["phase"], cells["cells32"], cells["unknown"])` is the sampler's `batch["known"]`. Observed blocks stay as scanned, and seen-through empty blocks stay empty, so the generator fills only space no camera saw.
- `transform.json`: the similarity back to the SfM frame. `python -m vid2sfm.gaussiandit import <output> <completed.ply>` maps the completed splats back and adds a `provenance` property per Gaussian: observed, generated, or conflict.

Status in December 2026: the weights are announced for the end of December. The public repository also cannot encode a scene yet: `vae/codec.py` imports `gaussiandit.data`, which was never committed, because the `.gitignore` rule `data/` also matches `src/gaussiandit/data/`. The export, the mask arithmetic and the import are tested against GaussianDiT's documented lattice and `tokenize` layout, not against the model.

`--grog3d-cmd` defaults to `grog3d {images} --out {output}`. `{images}` expands to one argument per view, reference first. Grog3D needs Linux and a GPU with at least 48 GB, so on a laptop the template would wrap a remote call that leaves `single_repaired.ply` in `{output}`. `--grog3d-views` (default 4, as in Grog3D's examples) and `--grog3d-reference <keyframe>` override the view choice. The weights (and the bundled VGGT-Ω) are under the FAIR Noncommercial Research License. In December 2026 the GitHub repository linked from the model card returned 404, so Grog3D's own CLI flags beyond its model card are unverified.

## Studio

```powershell
vid2sfm-studio                 # or: python -m vid2sfm.studio --demo
```

Drag a video anywhere (Shift+drop adds a turntable elevation ring), pick a workflow preset, press **Reconstruct**. The viewport has six shading modes (CAD lit + wireframe, PBR metal, normals, curvature heat-map, X-ray, points), camera frustums, a clip plane, a floor grid, an axis gizmo and a scale bar. Click a frustum or a point in the keyframe-telemetry chart to inspect that camera. **Measure** (M) picks two surface points; entering their true length converts the up-to-scale Sim(3) model to millimetres and re-exports every file. The turntable card previews masks, prints the calibration mat, and aligns the model to the +Z platter frame with an optional platter trim. `--model <output folder>` reopens a finished reconstruction.

Automation: `--control NAME` (or `$VID2SFM_STUDIO_CONTROL`) opens a local JSON control channel (one request per line: `state`, `open_model`, `set`, `select_camera`, `frame`, `view`, `grab`, `show`, `quit`; every reply carries the resulting state). The OpenGL viewport is opaque to UI Automation, so this is how test harnesses and desktop drivers drive and read back the Studio. It is off unless named.

Layering: `model.py` (and everything below it) imports no Qt; `viewmodel.py` imports only `PySide6.QtCore`, so presets, the licence gate, picking and calibration are testable headless; `studio.py` is the only widget/OpenGL code. A test enforces this.

## Pipeline

1. **Keyframe gate**: frames sampled at `--fps-cap`, the sharpest of each window (Tenengrad, OpenCL kernel with fp64 accumulation when available), then a GRIC test against the last keyframe (Torr: F vs H with λ₁ = ln r, λ₂ = ln rn, λ₃ = 2). Frames explained by a homography (pure rotation, planar) are rejected; a keyframe is forced after `--max-gap` rejections.
2. **View graph + SfM**: RootSIFT (or an ONNX matcher) on sequential + loop-closure pairs, MAGSAC++ two-motion segmentation (turntable object vs static room, or static scene vs moving clutter), COLMAP geometric verification, then GLOMAP global mapping or COLMAP incremental mapping via pycolmap.
3. **Rolling-shutter / breathing BA**: robust least squares (graduated Cauchy → cull → L2 polish) with a global-shutter stage and a rolling-shutter stage; the RS model is kept only if it lowers BIC *and* improves RMS by ≥ 5 %.
4. **Surface**: OpenMVS when installed, otherwise screened Poisson (pycolmap) or a vectorised alpha complex with Taubin smoothing and per-vertex curvature; optional 3D Gaussian splats (Brush/OpenSplat).
5. **Export**: every requested format is written or reported as skipped with the reason.

Every stage is cached under a content hash of its inputs and configuration.

### Engines

| Engine | Licence | Status in this release |
|---|---|---|
| GLOMAP (global), COLMAP (incremental) | BSD-3-Clause | Native via pycolmap 4; verified end to end |
| OpenMVG, AliceVision | MPL-2.0 | Binary drivers implemented; not exercised here (binaries absent) |
| VGGT | BSD-3-Clause code | Python-package driver implemented; not exercised (package absent) |
| ORB-SLAM3, VGGSfM, GLUE-MAP, MP-SfM, DPV-SLAM | various | Adapter contract: `--adapter-cmd "... {images} {output}"` or `VID2SFM_ADAPTER_<ALGO>`; the adapter must write a COLMAP model |
| MegaSaM, MASt3R | non-commercial weights | Blocked unless `--allow-noncommercial-weights` |

## Verification

`pytest -m "not slow"` runs 111 tests in about two minutes; `pytest -m slow` adds two end-to-end runs on rendered videos with ground truth (orbit, and turntable with known focal; about 7 minutes).

- **Design-document oracles**: GRIC disambiguates turntable vs static background; pure rotation is rejected (with a positive control); RS + breathing BA converges below 0.15 px; a global-shutter model cannot explain RS data.
- **Rolling-shutter selection**: on a hand-held-style orbit the RS model is adopted for RS-rendered data and rejected for the same scene rendered global-shutter (same noise).
- **Exports**: each format is read back by an independent library. PLY and E57 keep float64 exactly, LAS/LAZ round-trip within 1 µm at UTM-scale coordinates, all mesh formats keep every face, STEP (OCP AP242) reads back in OpenCascade with every triangle, and the native AP214 writer emits one face per triangle.
- **Turntable**: ArUco calibration from rendered mat views recovers focal length within 2 % and camera centres within 3 mm at 330 mm stand-off; clean-plate masks reach IoU > 0.85; auto-temporal masks keep ≥ 95 % of the object and reject the static room; canonicalisation puts the axis on +Z through the origin.
- **Studio**: layering check, licence gate, presets, demo picking/measurement/calibration, and an OpenGL render of all six shading modes.
- **End to end** (`tools/make_synthetic_video.py` → CLI → `tools/evaluate_against_gt.py`), 6 s 1280×720 orbit video, 12 keyframes: 12/12 registered, rotation error 0.25° median (0.38° max), trajectory RMSE 0.24 % of its extent, focal error 0.03 %, median point-to-surface error 0.016 scene units; 17 files exported with nothing skipped; 2 min 23 s on a laptop (NVIDIA RTX A2000, OpenCL keyframe scoring).

- **Turntable end to end**: 8 s rendered turntable (static textured room, rotating object on a textured platter, no ArUco mat): 16 keyframes, 16/16 registered, axis-circle residual 0.0001, canonical +Z frame, 17 files. Camera centres match ground truth to 0.006 % of the orbit, but focal length is 4–5 % off and every camera carries the same 6–8° tilt. Re-running bundle adjustment with the true focal gives 0.02° and a 350× smaller structure error at *identical* reprojection cost: single-axis circular motion is a critical motion for self-calibration. The pipeline now warns and records `frame.focal_observability` in the manifest; use the printed ArUco mat, a second elevation ring, or known intrinsics for metrology. With `--focal-px` at the true value: 16/16 registered, rotation error 0.006°, median structure error 0.0006 (p90 0.012), and the manifest reads `fixed: known focal 1152.00 px`.

- **Independent simulator** ([sim3d](https://github.com/Foadsf/sim3d), `tools/sim3d_to_vid2sfm.py` converts a run to video + ground truth): 24-frame 960 px hand-held sweep of a checkerboard room with a rolling-shutter phone camera (readout 0.2). Self-calibrated: 24/24 registered, rotation error 4.1°, focal 2.5 %, trajectory RMSE 2.7 %, median point-to-surface 0.0076 (p90 0.016). With `--focal-px` at the true value, two runs gave 3.0° / 2.5° rotation error, 2.4 % / 1.9 % trajectory RMSE and the same structure error; GLOMAP is not bit-reproducible between runs, and one earlier known-focal attempt ended without a sparse model. The repetitive checker texture is the limit here: only 46 of 210 candidate pairs survive verification. RS was rejected on this sequence (BIC worse despite an 8 % RMS gain).
- **Phone footage** (hand-held 1080p portrait video of a cluttered room, no ground truth): 35/35 keyframes registered, 8,942 points, final RMS 0.54 px, RS model selected (9 % RMS gain), noise-adaptive cull at 1.43 px. The earlier fixed 0.6 px cull discarded 45 % of the points on this footage; the threshold is now max(`--max-reproj-error`, the 99 % point of the measured residual noise).

- **Scan-completion package**: on a synthetic room with an occluder, the volume marks the walls occupied, the space in front free and the occluder's shadow unknown; `transforms.json` reproduces COLMAP's projection exactly; a stand-in completion tool's output is labelled observed / generated / conflict correctly, and a tool that writes nothing fails loudly. Against sim3d ground truth, 1.55 % of the true surface falls in "free" voxels at the default 128-voxel resolution (5.8 % at 32). A z-buffer over sparse points or the mesh interpolated from them raised that to 26–32 %, which is why it now runs on dense MVS points only. On the phone footage the measured mesh, fed back as if it were a completion, comes back 100 % observed. With sparse SfM alone most of the volume stays unknown (94 % on the sim3d scene); dense MVS adds much more free-space evidence.
- **Grog3D adapter**: a stand-in writes the true scene the way Grog3D would: in the reference camera's frame, at 0.37 of the scale, tilted 0.7°, plus a generated patch in the occluder's shadow and one in seen-through space. The adapter recovers the scale within 1 % and the tilt within 0.15°, puts every vertex back within 1 % of its world position, and labels the three parts observed, generated and conflict. An unrelated mesh is rejected. Two deliberately broken versions (rotation direction swapped, ICP removed) both fail the test. On the phone footage, with the measured office mesh returned as a stand-in (scale 0.37, 1° tilt), the adapter recovers scale 2.704 against 2.703 and a 1.04° tilt, with 93 % of 8,942 SfM points on the mesh, in 15 s.
- **Grog3D itself** (Colab A100 80 GB, four office views): setup 34 s, weights 49 s, Grog3D 185 s, a 1.62 M-face mesh (998 k after repair). The import accepted it at scale 14.8 with 76 % of SfM points within two voxels, but ICP needed a 9.4° rotation. Projected into the keyframes, the fit is coarse: the desk and paper line up in the reference view, while the monitor is visibly tilted in another view. Grog3D's four-view geometry does not match the SfM model under one similarity, so its 15 % observed / 81 % generated / 4 % conflict split is partly a registration artefact.
- **VGGT pairs and grounding** (synthetic): VGGT-style depth and cameras are rendered from the test room on Grog3D's index grid, in other units. The pairs alone recover the scale to 0.1 % and the rotation to 0.05°. With the middle fifth of every view's depth wrong by 60 % (37 % of the pairs), RANSAC still holds the scale within 1 %. Grounding undoes per-view depth scale and offset errors, a 4° relative-pose error and an 8 % focal error: every SfM point comes back within 0.1 % of its place. With views given different depth scales and a mesh that follows VGGT, the held-out score picks the piecewise map. With a mesh tilted 0.7° against exact VGGT points, it keeps ICP. Four deliberately broken versions all fail the tests: depth refit skipped, RANSAC replaced by a fit on all pairs, always-ICP, and a uniform blend. The driver runs with `python -I` and imports nothing from vid2sfm.
- **Grog3D through the driver** (Colab A100 80 GB, the same four office views; install 33 s, weights 43 s, Grog3D 185 s plain and 170 s grounded, 1.4 compute units for both): VGGT-Ω's four views disagree with the SfM poses by 2.0–3.8° in relative rotation. Its depth was off by 0.5–12 % per view against SfM, and its camera centres missed by 8–13 % of the baseline even after the best similarity. The raw mesh lies on VGGT-Ω's own points (91–99 % per view), so the mismatch is VGGT-Ω's, not the mesh's. Registered with one similarity from the pairs, views 0 and 3 fit (84 %, 100 %) and views 1 and 2 not at all (0 %). Held out on half the SfM points, ICP scores 78 % and the piecewise map 81 %. The map wins mainly on view 1 (69 % against ICP's 56 %), and overlays on an unseen keyframe and both off-reference views show a visibly better fit (monitor edge, printer, chair back), though not a tight one. Edges stretch by 0.75–1.33× (1st–99th percentile), and generated surface in seen-empty space rises to 6 % (ICP: 4 %). The grounded run is the negative result described above: views 1 and 2 got 0 % and were flagged. The Space wheel's `run.py` and `pipeline.py` differ from the published repository. The files the driver depends on for VGGT geometry (`encoders.py`, `points.py`, `gravity.py`, `config.py`) are identical.
- **GaussianDiT export**: on the synthetic room, floor, gravity and scale are recovered (floor at −1.28 m within 2 cm, scale within 0.1 %, up within 1°). The token mask matches GaussianDiT's `tokenize` layout for both phases. Completed splats return to the SfM frame labelled observed / generated / conflict. On the office clip, the floor is 1.2° from camera gravity, and with an assumed 1.5 m camera height the desks come out 0.70 m high.
- **SDFleap scan**: two focal lengths merge into one PINHOLE camera with observations moved exactly. The exported text model reprojects its own points to within 1e-3 px. Turntable masks arrive as alpha. A mesh in another frame is rejected on import, and a patch in unseen space is labelled generated. Two deliberately broken versions (homography dropped, gate removed) both fail the tests. Decimation gives the same result chunked as in one pass, and every cluster centre stays within a cell of the surface.
- **SDFleap itself** (Colab L4 24 GB, office scan: 35 frames merged into one 1062×1886 camera, `large.json` with `da3_chunk_size` 32): setup 18 min (instant-ngp compiles from source), reconstruction 2 h 49 min (2 h 41 min of it the 200 k-step NeuS refinement), peak GPU memory 10.6 GB. The result is a 76.9 M-face mesh (1.46 GB). SDFleap's own normal renders show individual keyboard keys, the mouse, the printer and the chair. Against the full-resolution vertices, 78 % of the 8,942 SfM points lie within two voxels (median 0.086). For points 6–12 units from the cameras it is 97 % (median 0.035); for the distant, low-parallax points beyond that, 68 %. Projected into three keyframes, the decimated 2 M-face mesh follows the monitor outline, chair back, printer, laptop and sloped ceiling with no offset visible at quarter resolution, a much tighter fit than Grog3D's. The provenance split (2 % observed, 98 % generated, 0.4 % conflict) reflects how little a sparse model can confirm: this model has no dense cloud, so "observed" means within two voxels of a sparse point. It does not mean SDFleap invented the rest.

Not verified here: OpenMVS, Brush/OpenSplat, OpenMVG, AliceVision, VGGT and the neural adapters (their binaries/packages were not installed), the ONNX LightGlue matcher (no model file), GenComplete itself (unreleased), GaussianDiT itself (weights unreleased), SDFleap's object configs (`object_masked`, `object_womask`; only `large` ran), metric accuracy of the SDFleap mesh, Grog3D on more than four views, or with `--chunks` or `--gravity`, and metric accuracy on real footage (no ground truth). IREE compilation from the design document is not implemented; SPIR-V is hand-assembled instead (see Compute). Not tested here: AMD, Apple and ARM OpenCL drivers, and ONNX Runtime GPU providers (only the CPU provider is installed).

## Deviations from the design document

- **STEP**: `write.step.tessellated = 1` writes a file with zero faces for surface-less triangulated faces; mode 2 ("OnNoBRep") is used. OCCT also registers these parameters only when the first `STEPControl_Writer` exists, so the writer is created before they are set (otherwise the first export in a process is silently empty).
- **Rolling-shutter BA**: applying RS terms unconditionally degraded accuracy on global-shutter footage in ground-truth tests (rotation error 0.25° → 4.8°). Per-frame zero-mean priors, a separate GS stage and BIC + RMS-gain model selection were added.
- **E57**: pye57 declares coordinates as single precision (~0.25 m error at UTM magnitudes); the export forces IEEE double.
- **Turntable gate**: a static room plus horizontal object flow is explained by one fundamental matrix, so the dominant-motion fit can swallow the object; the moving cluster is now also separated by flow magnitude. Identifying the turntable motion no longer requires GRIC(F) < GRIC(H): a textured platter makes the object cluster planar-dominant, yet the baseline is real because the rotation axis does not pass through the camera. Pure camera rotation (no static background) is still rejected.

## Licence

Apache License 2.0, see `LICENSE`. Third-party engines keep their own licences; `vid2sfm --list-algos` shows the SPDX identifier of each and the licence gate refuses non-commercial weights unless explicitly allowed.
