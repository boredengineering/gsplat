# Plan: NVIDIA GTC DC 2026 Sign — 5-Stage 3DGS Pipeline (GPU1 / RTX 5090) & `GaussianWrapping` Readiness

- **Project**: 3D Gaussian Splatting reconstruction of the **NVIDIA GTC DC 2026** sign
- **Status**: Phases A, B (`Difix3D+`), C (Multi-Source GEOINT), Stage 0 (Validation), Stage 1 (10-Year Chronological Truth), Phase D.1 (2DGS + Metric ENU TSDF Mesh), Phase E 3-Venv MVP, & **Phase E.5 / Option B (NVIDIA `fVDB 0.5.1+pt211.cu128` + Chronologically Cleaned Phase C+ 3DGS + Zero-Error Hybrid OpenUSD `26.11` with Invisible Static PhysX/ESDF — `594.4 FPS` Hilbert-ordered, `56.01 cm` LiDAR MAE, `28.035 dB` pure-static PSNR / `0.8971` SSIM)** Complete & Delivered (`E.2-v2` clean planar-UV PBR mesh parked per [`phase-e-mesh-pbr-visual-postmortem.md`](../notes/phase-e-mesh-pbr-visual-postmortem.md); see [`Nvidia_GTC-DC-2026_phase_e_simready_openusd_plan.md`](Nvidia_GTC-DC-2026_phase_e_simready_openusd_plan.md) and [`../notes/Nvidia_GTC-DC-2026-3dgs-report.md`](../notes/Nvidia_GTC-DC-2026-3dgs-report.md))
- **Target GPU**: **`GPU1` (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`) — NVIDIA GeForce RTX 5090 (32 GB, `sm_120`)**
- **Input Footage**: `media_3dgs/DJI_20261203140438_0492_D.MP4` (DJI Osmo Pocket 3; 6 streams: Stream `0:v:0` is 1920×1080 HEVC Main 10 `yuv420p10le`, `color_range=tv`, `bt709`, 59.94 fps, 177.68 s / 10,650 frames, 37.6 Mbps; Stream `0:5` is a 1280×720 MJPEG `attached_pic` thumbnail)
- **Working Storage (Most Free Space)**: Fast NVMe via repo-root symlinks `data/` and `results/` (`gsplat_3dgs` → `/mnt/models_fast/gsplat`, **2.5 TB free**, 32% used), plus `TMPDIR=/mnt/models_fast/gsplat/tmp`
- **Final `.ply` Delivery Path**: `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` (**ONLY** the single final verified `.ply` file is copied into `media_3dgs/`, preserving the 48 GB free primary NVMe)
- **Primary Reference Files**:
  - [`examples/simple_trainer.py`](../../../examples/simple_trainer.py)
  - [`examples/simple_trainer_2dgs.py`](../../../examples/simple_trainer_2dgs.py)
  - [`examples/datasets/colmap.py`](../../../examples/datasets/colmap.py)
  - [`examples/simple_viewer.py`](../../../examples/simple_viewer.py)
  - [`gsplat/strategy/default.py`](../../../gsplat/strategy/default.py)
  - [`gsplat/exporter.py`](../../../gsplat/exporter.py)
  - [`../docs/visualizing-3dgs.md`](../docs/visualizing-3dgs.md)
  - [`../notes/blackwell-garden-benchmark.md`](../notes/blackwell-garden-benchmark.md)
  - [`../notes/Nvidia_GTC-DC-2026-3dgs-report.md`](../notes/Nvidia_GTC-DC-2026-3dgs-report.md)
  - [`blackwell-benchmark-and-media-3dgs-plan.md`](blackwell-benchmark-and-media-3dgs-plan.md)

---

## 0. Preflight Readiness & DevContainer Gap Audit

### 0.1 Stages 1–5 (`gsplat` 3DGS on GPU1) — **READY NOW (No DevContainer Rebuild Needed)**

| Check | Live Verified State | Status |
| :--- | :--- | :--- |
| **GPU1 (`CUDA_VISIBLE_DEVICES=1`)** | NVIDIA GeForce RTX 5090 (`sm_120`), 31.36 GiB VRAM (31,969 MiB free, 0% util). `CUDA_LAUNCH_BLOCKING=1` forward+backward smoke (`gsplat.rasterization`, `fused_ssim`, `fused_bilagrid`, `ppisp`) passed. Prefix commands with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`. | PASS |
| **Storage Allocation & `TMPDIR`** | `data/` & `results/` symlinked to `/mnt/models_fast/gsplat/{data,results}` (**2.5 TB free**); `media_3dgs/` writable (`1000:1000`, 48 GB free) reserved strictly for the single final `.ply`. Export `TMPDIR=/mnt/models_fast/gsplat/tmp` for Stages 1–5 so `pycolmap` SQLite/temp files and `ffmpeg` temps never spill onto the 99%-full `/` volume. | PASS |
| **Video & Image Toolchain** | `ffmpeg`, `ffprobe`, `cv2 5.1.0`, `imageio` installed. `DJI_20261203140438_0492_D.MP4` probed and empirically color-verified (use `-map 0:v:0` + lossless BT.709→sRGB PNG). | PASS |
| **SfM Toolchain (`pycolmap`)** | `pycolmap 4.2.1` (CPU-only, `has_cuda=False`) on **32 CPU cores** + **67 GiB available RAM**. Verified exact 4.2.1 API: `FeatureExtractionOptions().sift.max_num_features`, `ImageReaderOptions().camera_model = "OPENCV"`, `SequentialPairingOptions().overlap/quadratic_overlap`, `incremental_mapping`, `undistort_images`. | PASS |
| **Training & Viewer Stack** | `torch 2.9.1+cu128`, `gsplat` editable JIT, `fused_ssim`, `fused_bilagrid`, `ppisp`, `viser`, `tensorboard`, `plyfile`, `trimesh` all installed; `alexnet` LPIPS weights already cached; port policy test (`python3 .devcontainer/test_port_configuration.py`) passed. | PASS |
| **DevContainer Env Drift *(Non-Blocking)*** | [`.devcontainer/devcontainer.json`](../../../.devcontainer/devcontainer.json) still points `FAST_STORAGE_DIR`/`DATASET_DIR`/`OUTPUT_DIR` at `/mnt/models_fast/3dgs/*`, whereas live symlinks `gsplat_3dgs`/`data`/`results` point at `/mnt/models_fast/gsplat/*`. All plan commands use repo-relative `data/...` and `results/...`, so **no rebuild is required**. | INFO |

### 0.2 Stage 6 (`GaussianWrapping` Meshing) — **Gaps Identified (Dedicated Sibling Container Recommended)**

Inspecting upstream `diego1401/GaussianWrapping` (`install.py` and `requirements.txt`) reveals concrete gaps relative to this devcontainer:

| Gap Category | Upstream `GaussianWrapping` Expects | Current DevContainer State | Recommended Remediation |
| :--- | :--- | :--- | :--- |
| **CUDA / PyTorch / Blackwell ABI** | `conda`, Python 3.9, `pytorch==2.3.1`, `CUDA 11.8/12.1`, `pyg` wheels for `torch-2.1.0+cu121` | Python 3.11 (`uv`), `torch 2.9.1+cu128`, CUDA 12.8 (`sm_120`). CUDA 12.1 / PyTorch 2.3.1 **cannot run on Blackwell `sm_120`**. | **Never mutate `/opt/venv`** (would break `gsplat` ABI). Build inside a **dedicated sibling container** (or isolated `cu128` venv) with `torch==2.9.1+cu128`, `TORCH_CUDA_ARCH_LIST="12.0"`, and `CUDA_ARCHITECTURES="120"`. Expect minor C++/CUDA source patches when compiling legacy PyTorch 2.1–2.3 / CUDA 11.8–12.1 submodules & PyG extensions from source against `torch 2.9.1+cu128`. |
| **C++ & OpenGL/EGL Dev Headers** | `cgal`, `gmp` (+ headers), `boost`, `eigen3` for `submodules/tetra_triangulation/`; EGL/GLVND headers if `nvdiffrast` compiles headless `RasterizeGLContext` | Runtime libs only (`libgmp10`, `libmpfr6`, `libegl1`, `libglvnd0`); **`libcgal-dev`, `libgmp-dev`, `libmpfr-dev`, `libboost-all-dev`, `libeigen3-dev`, `libegl1-mesa-dev`, `libglvnd-dev` are NOT installed**. | Prefer a **dedicated sibling container** with these `-dev` packages rather than bloating [`.devcontainer/Dockerfile`](../../../.devcontainer/Dockerfile) (any `.devcontainer/` edit requires explicit approval + rebuild). |
| **Python & Custom CUDA Submodules + Build Cache Hygiene** | `open3d==0.19.0`, `scikit-image`, `einops`, `dacite`, `wandb`, `torch_geometric` + `torch_scatter`/`torch_sparse`/`torch_cluster` + 9 CUDA submodules (`diff-gaussian-rasterization{,_ours,_ms,_sof}`, `simple-knn`, `fused-ssim`, `tetra_triangulation`, `nvdiffrast`, `warp-patch-ncc`) | Not installed in `/opt/venv`. Also note: default `/root/.cache/*` and `/tmp` live on the 98%-full primary NVMe. | Clone onto fast NVMe (`gsplat_3dgs/tools/GaussianWrapping`) and explicitly redirect `UV_CACHE_DIR`, `PIP_CACHE_DIR`, `CCACHE_DIR`, `TORCH_EXTENSIONS_DIR`, and `TMPDIR` onto `${FAST_STORAGE_DIR}` before compiling so builds cannot fill the primary NVMe. |
| **Host-Executed Docker Boundary *(Audited)*** | Building & running the dedicated sibling container with GPU passthrough. | **`docker` CLI is NOT installed and `/var/run/docker.sock` is NOT mounted** inside this devcontainer. | Author the sibling `Dockerfile` and build/run scripts inside `gsplat_3dgs/tools/GaussianWrapping/`, then execute `docker build` / `docker run --gpus ...` from the **host shell** mounting `/mnt/models_fast/gsplat` with UID/GID `1000:1000`. |

**Bottom Line on DevContainer Rebuild**:
- **Do NOT rebuild the devcontainer to run Stages 1–5.** Everything needed to ingest `DJI_20261203140438_0492_D.MP4`, run SfM, train 3DGS on **GPU1 (RTX 5090)**, visualize in `viser`, and deliver the final `.ply` to `media_3dgs/` is verified and ready right now.
- **For Stage 6 (`GaussianWrapping`)**, keep this devcontainer untouched and use a **dedicated sibling container** (or approved Dockerfile extension) on top of the already-generated `data/dji_0492_undistorted/` COLMAP dataset.

---

## Stage 1: Real-World Footage Ingestion & Sharpness/Motion-Aware Frame Extraction

**Goal**: Inspect the 177.7 s DJI Osmo Pocket 3 clip and extract ~200–280 sharp, non-stationary, color-accurate 8-bit sRGB PNG frames directly onto the 2.5 TB NVMe (`data/dji_0492/`).

### Steps
0. **Fast-NVMe Temp Directory**:
   ```bash
   mkdir -p /mnt/models_fast/gsplat/tmp data/dji_0492/{preview,candidates,images}
   export TMPDIR=/mnt/models_fast/gsplat/tmp
   ```
1. **Contact-Sheet & Motion Audit**:
   - Sample ~12 preview frames across the 177.7 s clip into `data/dji_0492/preview/` explicitly selecting video stream `0:v:0` (excluding embedded MJPEG thumbnail Stream `0:5`):
     ```bash
     ffmpeg -i media_3dgs/DJI_20261203140438_0492_D.MP4 \
       -map 0:v:0 \
       -vf "fps=1/15,scale=640:-1:in_color_matrix=bt709:in_range=tv:out_range=full" \
       -pix_fmt rgb24 data/dji_0492/preview/prev_%03d.png
     ```
   - Inspect previews to trim dead start/end segments (`-ss`, `-to`), detect stationary pauses, and check exposure/lighting shifts.
2. **Candidate Frame Extraction (Exact BT.709 10-bit HEVC → Lossless 8-bit sRGB PNG)**:
   - Extract candidate frames at **2.0 fps** (~355 frames, ~1.0–1.5 GB total on the 2.5 TB NVMe) into `data/dji_0492/candidates/`:
     ```bash
     ffmpeg -i media_3dgs/DJI_20261203140438_0492_D.MP4 \
       -map 0:v:0 \
       -vf "fps=2,scale=in_color_matrix=bt709:in_range=tv:out_range=full" \
       -pix_fmt rgb24 data/dji_0492/candidates/cand_%04d.png
     ```
   - *Why PNG instead of JPEG*: Empirically verified on frame 0 that `-pix_fmt rgb24` into `ffmpeg`'s `mjpeg` triggers a BT.709→BT.601 color shift (`mean_abs_diff=3.25`, `max=30`, green tint `[+2.0, +4.06, +2.92]`). Lossless sRGB PNG achieves `0.00` color shift and also prevents double-JPEG compression during `pycolmap.undistort_images`.
3. **Sharpness & Stationary-Frame Filtering**:
   - Score candidates with Laplacian variance (`cv2.Laplacian(gray, cv2.CV_64F).var()`) in sliding temporal windows to pick sharp frames (~0.5–0.8 s spacing), **and** drop near-identical stationary frames (low inter-frame mean absolute pixel difference on downscaled grayscale) so zero-baseline holds do not degrade SfM triangulation or trip `scipy.interpolate.splprep` during trajectory rendering.
   - Write selected frames sequentially (`frame_0001.png`, ...) into `data/dji_0492/images/` and delete `data/dji_0492/candidates/` once verified.

### Stage 1 Exit Gate
- `df -h data/dji_0492/images` confirms storage on `/mnt/models_fast` (2.5 TB NVMe).
- 180–300 valid `1920×1080` RGB PNG images, zero corrupt/black frames, zero stationary duplicate runs, sequential ordering preserved.

---

## Stage 2: Structure-from-Motion (SfM) & Undistortion (`pycolmap 4.2.1`)

**Goal**: Recover shared camera intrinsics, 6-DoF camera poses, sparse 3D points, and `PINHOLE`-undistorted images on the 2.5 TB NVMe (`data/dji_0492_undistorted/`), compatible with **both** `gsplat` and `GaussianWrapping`.

### Steps (Python script on 32 CPU cores with `TMPDIR=/mnt/models_fast/gsplat/tmp`)
1. **Clean Output Directories & Feature Extraction** (`pycolmap.extract_features`):
   - `os.makedirs("data/dji_0492/sparse_distorted", exist_ok=True)`
   - `database_path="data/dji_0492/database.db"`, `image_path="data/dji_0492/images"`
   - `camera_mode=pycolmap.CameraMode.SINGLE` (fixed DJI Osmo Pocket 3 lens)
   - `reader_options = pycolmap.ImageReaderOptions(); reader_options.camera_model = "OPENCV"`
   - `extraction_options = pycolmap.FeatureExtractionOptions(); extraction_options.num_threads = 32; extraction_options.sift.max_num_features = 8192`
   - `device=pycolmap.Device.cpu`
2. **Sequential Feature Matching** (`pycolmap.match_sequential`):
   - `pairing_options = pycolmap.SequentialPairingOptions(); pairing_options.overlap = 15; pairing_options.quadratic_overlap = True; pairing_options.num_threads = 32`
   - `matching_options = pycolmap.FeatureMatchingOptions(); matching_options.num_threads = 32`
   - `device=pycolmap.Device.cpu`
3. **Incremental Mapping & Disconnected-Model Recovery** (`pycolmap.incremental_mapping`):
   - Output to `data/dji_0492/sparse_distorted/`.
   - Assert `len(reconstructions) > 0`; select the reconstruction `best_id` with maximum `num_reg_images()`.
   - **Fallback if `reg_ratio < 0.90` or severe loop drift**: remove `data/dji_0492/database.db` and `data/dji_0492/sparse_distorted/` cleanly, then either re-run with `overlap=25`, or (for `N <= 250`) re-extract with `max_num_features=4096` and run `pycolmap.match_exhaustive` (keeping 32-core CPU runtime bounded).
4. **Undistortion to `PINHOLE` & Layout Normalization** (`pycolmap.undistort_images`):
   - Run `pycolmap.undistort_images(output_path="data/dji_0492_undistorted", input_path=f"data/dji_0492/sparse_distorted/{best_id}", image_path="data/dji_0492/images", output_type="COLMAP", num_threads=32)`.
   - **Idempotent `sparse/0/` normalization** (so both [`examples/datasets/colmap.py`](../../../examples/datasets/colmap.py) and `GaussianWrapping` load identically):
     ```bash
     mkdir -p data/dji_0492_undistorted/sparse/0
     for f in cameras.bin images.bin points3D.bin; do
       [ -f "data/dji_0492_undistorted/sparse/$f" ] && mv "data/dji_0492_undistorted/sparse/$f" "data/dji_0492_undistorted/sparse/0/$f"
     done
     ```

### Stage 2 Exit Gate
- Registered image ratio **≥ 90%** of extracted frames in the primary reconstruction.
- Mean reprojection error **< 1.5 px** and **≥ 15,000** triangulated 3D points.
- `pycolmap.Reconstruction("data/dji_0492_undistorted/sparse/0")` loads cleanly with `PINHOLE` camera model, finite intrinsics (`0.4 * W < fx, fy < 2.0 * W`), and reasonable undistorted dimensions (`W >= 1500, H >= 850`, no severe over-crop or black-border blowup on 3 inspected undistorted sample frames).

---

## Stage 3: 3DGS Initialization & Fast 7k Validation Run on GPU1 (RTX 5090)

**Goal**: Validate `Parser` loading (`data_factor=1`), scene scale normalization, Gaussian initialization, VRAM headroom on the **32 GB RTX 5090 (`GPU1`)**, and inspect eval renders/video for auto-exposure flicker before launching the 30k production run.

### VRAM & RAM Budget Notes on GPU1 (RTX 5090, 31.36 GiB VRAM)
- ~250 images at `~1920×1080` RGB8 cached in host RAM (`--cache_images`): `~1.55 GB` host RAM (67 GiB available).
- **Important LR-decay caveat**: Because `means` LR decays exponentially over `max_steps` ([`examples/simple_trainer.py`](../../../examples/simple_trainer.py)), a `--max_steps 7000` smoke run grows ~1.5× fewer Gaussians than step 7k of a 30k run (verified on `garden`: 2.60M / 3.91 GB at `7k/7k` vs. 3.98M / 5.89 GB at `7k/30k` and 5.05M / 7.46 GB at `30k/30k`). Account for ~1.5×–2× VRAM growth from Stage 3 to Stage 4.

### Command (`GPU1` — RTX 5090)
```bash
TMPDIR=/mnt/models_fast/gsplat/tmp \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
python examples/simple_trainer.py default \
  --data_dir data/dji_0492_undistorted \
  --data_factor 1 \
  --result_dir results/dji_0492_gpu1_7k \
  --max_steps 7000 \
  --eval_steps 7000 \
  --save_steps 7000 \
  --cache_images \
  --disable_viewer
```
*(If `render_traj` B-spline `splprep` errors due to sharp handheld turns/pauses, re-run with `--render_traj_path raw`.)*

### Stage 3 Exit Gate
- Zero CUDA errors, zero `NaN` losses/gradients on `GPU1`.
- Peak VRAM at 7k `< 12 GB` (leaving wide headroom for 30k on the 31.36 GiB RTX 5090).
- Inspect `results/dji_0492_gpu1_7k/stats/val_step6999.json` and `results/dji_0492_gpu1_7k/videos/traj_6999.mp4` to verify convergence and decide whether exposure compensation is needed in Stage 4.

---

## Stage 4: Full 30k Optimization & `.ply` Export on GPU1 (RTX 5090)

**Goal**: Train the production 30k-step 1080p 3DGS model on **GPU1 (RTX 5090)** with sharp geometry, controlled Gaussian count (avoiding OOM during step-29,999 `export_splats()`), and clean `.ply` export.

### Command (`GPU1` — RTX 5090)
Production configuration (native 1080p, anti-aliasing + `absgrad` paired with `--strategy.grow_grad2d 0.0008` as required by [`gsplat/strategy/default.py`](../../../gsplat/strategy/default.py) & [`EXPLORATION.md`](../../../EXPLORATION.md) to prevent over-densification):
```bash
TMPDIR=/mnt/models_fast/gsplat/tmp \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
python examples/simple_trainer.py default \
  --data_dir data/dji_0492_undistorted \
  --data_factor 1 \
  --result_dir results/dji_0492_gpu1_30k \
  --max_steps 30000 \
  --eval_steps 7000 30000 \
  --save_steps 7000 30000 \
  --save_ply \
  --ply_steps 30000 \
  --antialiased \
  --strategy.absgrad \
  --strategy.grow_grad2d 0.0008 \
  --cache_images \
  --disable_viewer
```

### Guardrails & Appearance Policy (Critical for Standalone `.ply` Delivery)
- **Step-7k Mid-Run VRAM/GS Guardrail**: Because `export_splats()` runs inside `train()` after `loss.backward()` and before `optimizer.zero_grad()`, peak VRAM at step 29,999 spikes above steady-state training memory. If step-7k stats (`stats/train_step6999_rank0.json`) exceed **`num_GS > 6.0M`** or **`mem > 18 GB`**, stop and re-run with `--strategy.grow_grad2d 0.0010` and/or `--packed`.
- **Standalone `.ply` Post-Processing Caveat**: Neither `bilateral_grid` nor `ppisp` is baked into `point_cloud_29999.ply` (and [`examples/simple_viewer.py`](../../../examples/simple_viewer.py) renders raw `.ply` splats with no ISP module).
  - **Preferred**: Keep **no post-processing** if Stage 3 shows stable DJI exposure so the standalone `.ply` matches ground-truth appearance directly.
  - **If exposure flicker is severe**: Prefer `--post_processing bilateral_grid --bilateral_grid_fused --use_color_correction_metric` over `ppisp` when a standalone `.ply` is the primary deliverable (since `ppisp` also learns per-camera CRF/vignetting, shifting raw `.ply` Gaussians into pre-ISP radiance space). If `ppisp` is used, pass `--use_color_correction_metric` and visually verify the raw `.ply` render in Stage 5.
- **Strategy Guardrail**: Keep `default` strategy (`--strategy.absgrad --strategy.grow_grad2d 0.0008`); avoid >8M Gaussian `mcmc` runs.

### Stage 4 Exit Gate
- `results/dji_0492_gpu1_30k/stats/val_step29999.json` improves clearly over step 7k (target `PSNR >= 25.0`, `SSIM >= 0.80`; record exact values).
- `results/dji_0492_gpu1_30k/ply/point_cloud_29999.ply` exists on `/mnt/models_fast/gsplat/results/...`, has exact byte length, `< 2.0 GiB` (keeping `media_3dgs/` footprint reasonable), and all `xyz`/`opacity`/`scales`/`rots` values are finite.

---

## Stage 5: Verification, Visualization & Final `.ply` Delivery to `media_3dgs/`

**Goal**: Validate the raw `.ply` via the viewer render path on **GPU1**, deliver **only** the single final `.ply` file into `media_3dgs/`, match host ownership, and log results.

### Steps
1. **Viewer-Path Smoke & Visual Verification (on `GPU1`)**:
   - Load `results/dji_0492_gpu1_30k/ply/point_cloud_29999.ply` through `gsplat.exporter.load_ply_to_splats` + `GaussianScene.from_splats` + `rasterization` on `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1` and render sample views from real training poses (saved into `results/dji_0492_gpu1_30k/ply_check/`) to confirm finite output and accurate raw `.ply` tone/exposure.
2. **Pre-Copy Disk Gate & Final `.ply` Delivery to `media_3dgs/`**:
   - Verify `media_3dgs/` has `> 10 GB` free and `point_cloud_29999.ply` is `< 2.0 GiB`.
   - Copy **only** the final `.ply`:
     ```bash
     cp results/dji_0492_gpu1_30k/ply/point_cloud_29999.ply \
        media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply
     sha256sum results/dji_0492_gpu1_30k/ply/point_cloud_29999.ply \
               media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply
     ```
   - Confirm `ls -la media_3dgs/` contains **only** the original `.MP4`/`.LRF` files plus `Nvidia_GTC-DC-2026_sign_3dgs.ply` (zero intermediate frames, COLMAP DBs, checkpoints, or videos).
   - Match file ownership (`chown` to repo owner UID/GID `1000:1000`) on `/mnt/models_fast/gsplat`, `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply`, and newly created `.agents/` notes/memory files.
3. **Interactive Inspection (Optional)**:
   - Follow [`../docs/visualizing-3dgs.md`](../docs/visualizing-3dgs.md) on `GPU1`:
     ```bash
     CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
     python examples/simple_viewer.py \
       --ply media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply \
       --output_dir results/dji_0492_gpu1_30k \
       --port 8080
     ```
4. **Notes & Session Memory**:
   - Record SfM stats, GPU1 training metrics, VRAM, final Gaussian count, and `.ply` size/SHA-256 into `.agents/references/notes/Nvidia_GTC-DC-2026-3dgs-report.md` and log a session checkpoint in [`.agents/memory/INDEX.md`](../../memory/INDEX.md).

---

## Stage 6 (Optional Downstream): Watertight Textured Mesh via `GaussianWrapping`

Once Stage 2 completes, `data/dji_0492_undistorted/` (`images/` + `sparse/0/`) is **immediately ready** as `-s data/dji_0492_undistorted` for `diego1401/GaussianWrapping`:

1. **Prerequisites (Approval Required; Prefer Dedicated Sibling Container)**:
   - Provide missing C++/EGL dev headers (`libcgal-dev`, `libgmp-dev`, `libmpfr-dev`, `libboost-all-dev`, `libeigen3-dev`, `libegl1-mesa-dev`, `libglvnd-dev`) inside a dedicated sibling container (keeping `gsplat`'s `/opt/venv` and Dockerfile untouched).
   - Clone `https://github.com/diego1401/GaussianWrapping --recurse-submodules` to `gsplat_3dgs/tools/GaussianWrapping` (fast NVMe).
   - Redirect all build caches (`UV_CACHE_DIR`, `PIP_CACHE_DIR`, `CCACHE_DIR`, `TORCH_EXTENSIONS_DIR`, `TMPDIR`) onto `/mnt/models_fast/gsplat/` and build its 9 CUDA/C++ submodules + PyG extensions with `torch==2.9.1+cu128`, `TORCH_CUDA_ARCH_LIST="12.0"`, and `CUDA_ARCHITECTURES="120"`.
2. **Execution on GPU1 (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`)**:
   - Visual quality (RaDe-GS):
     `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python gaussian_wrapping/scripts/train_and_extract_gw_radegs.py -s data/dji_0492_undistorted -m results/gw_dji_0492_radegs`
   - Faster / quantitative (Median-Depth; add `--isosurface_value 0.2` if thin structures are missing):
     `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python gaussian_wrapping/scripts/train_and_extract_gw_ours.py -s data/dji_0492_undistorted -m results/gw_dji_0492_ours -r 2`
   - Delivers watertight textured meshes (`*_texture_refined`) alongside our `gsplat` `.ply`.

---

## v2+ Optimization, World-Model & Geospatial Fusion Roadmap (Phases A–D)

### Diagnosis of v1 Baseline (`results/dji_0492_gpu1_30k`)
Visual inspection of v1 (`943,224` Gaussians, `1.48 GB` peak VRAM, `PSNR 22.90 dB / SSIM 0.7744 / LPIPS 0.271`, `212.29 MiB` `.ply`) revealed four concrete bottlenecks:
1. **Moving Pedestrians, Strollers & Street Traffic (Primary Artifact)**: Static 3DGS attempted to fit transient people/shadows/vehicles into dark ghostly floaters (visible beside the `6`, at the fountain edge, and along the plaza steps).
2. **Under-Utilized GPU1 Capacity**: Stage 4 used only **4.7% of RTX 5090 VRAM** (`1.48 GB` / `31.36 GiB`) due to conservative `--strategy.grow_grad2d 0.0008`, leaving room for 2.5×–3.5× richer micro-detail on the granite carvings, cobblestones, fountain rim, and building stonework.
3. **Unconstrained Sparse Depth**: v1 omitted sparse COLMAP depth supervision (`--depth_loss`) across our `150,602` sub-pixel (`0.5711 px`) 3D points.
4. **Single-Modality Ground-Only Coverage**: Handheld eye-level video cannot see high building roofs, occluded areas behind stationary pedestrians, or true WGS84/metric geospatial coordinates.

### State-of-the-Art Ecosystem Landscape (2025–2026)

| Pillar | Leading SOTA Techniques | What It Solves for `GTC26` | Feasibility in This Setup |
| :--- | :--- | :--- | :--- |
| **In-the-Wild Distractor Removal** | **SAM 2 / Grounded-SAM-2**, **SpotLessSplats** (semantic + robust residual masking), **WildGaussians** (DINO uncertainty + appearance), **DeSplat** (static/transient splat decomposition) | Removes pedestrians, strollers, moving cars/buses, and cast shadows cleanly without creating holes on static bronze statues or parked buses. | **Immediate (Phase A)** using built-in `torchvision 0.24.1` (`maskrcnn_resnet50_fpn_v2` + `deeplabv3_resnet101`) **gated by v1-render inconsistency** + residual distractor refinement (SpotLessSplats-lite). |
| **World Models & Diffusion Repair** | **NVIDIA Difix3D+** (CVPR 2025 Oral; 1-step diffusion Render→Repair→Retrain), **FreeFix** (2026; fine-tuning-free Flux/SDXL + Fisher confidence mask), **GSFixer / 3DGS-Enhancer / GenFusion** (reference-guided video diffusion), **Splatent** (CVPR 2026) & **RI3D** (ICCV 2025), **NVIDIA GEN3C / Lyra 1.0–2.0** (3D-cache video world models), **StreetCrafter** (LiDAR-guided video diffusion) | Repairs occluded patches left by masked pedestrians, locks well-observed text (`GTC26` / granite inscription) via Fisher confidence masks, and generates multi-view-consistent elevated/aerial flyovers beyond the handheld capture ring. | **Tiered (Phase B)**: **B.1** `Difix3D+` (`nvidia/difix_ref`, already cached) on GPU1 (RTX 5090); **B.2** `FreeFix` (Fisher-masked Flux/SDXL) if text/detail lock is needed; **B.3** `GSFixer` / `NVIDIA GEN3C` on **GPU0 (RTX PRO 6000 96 GB)** for elevated orbits; `StreetCrafter` after Phase C.2 LiDAR fusion. |
| **Geospatial Intelligence (GEOINT) & Multi-Source Fusion** | **USGS 3DEP / DC OCTO QL1/QL0 LiDAR** + **OSM / 3D Building Footprints**, **Horizon-GS** / **CityGaussian** (aerial-ground LoD fusion), **Structured-Li-GS**, **Depth Anything V2 / Depth Pro / MoGe** (scale-aligned monocular depth), **MASt3R / VGGT** (dense geometry init), **OGC 3D Tiles (`KHR_gaussian_splatting`)** | Anchors metric scale (meters) & WGS84 georeferencing at the **Oscar Straus Memorial** (`38.8938362° N, 77.0316168° W`, OSM `way/553142979`), supervises textureless green acrylic / water / pavement, fills top-down roof/plaza geometry, and enables GIS/Omniverse streaming. | **Modular (Phase C)**: Monocular depth priors (`gsplat/losses.py` already ships `pearson_depth_loss`) run in an isolated venv; public DC LiDAR + Sim(3) registration uses `laspy[lazrs]`, `pyproj` (`GEOID18`), `open3d`, `shapely` in an isolated geospatial venv. |
| **Surface-Aligned Geometry & Meshing** | **`gsplat` 2DGS** ([`examples/simple_trainer_2dgs.py`](../../../examples/simple_trainer_2dgs.py)), **GaussianWrapping** (*From Blobs to Spokes*, ECCV 2026) | Flatter specular faces on the green `GTC26` letters (`2DGS`) or watertight textured triangle meshes (`GaussianWrapping`) for Blender / Isaac Sim / Unreal. | **2DGS: Near-Term** (requires targeted masking/eval fixes in `simple_trainer_2dgs.py`, `.pt`/2DGS-viewer only); **GaussianWrapping: Phase D.2** (dedicated sibling container). |

---

### Phase A: Immediate High-ROI v2 `gsplat` Upgrade on GPU1 (No Container Rebuild Required)

**Goal**: Eliminate pedestrian/stroller/vehicle/shadow ghosting (without harming static bronze statues or the green `GTC26` sign), increase fine geometric detail, tighten sparse depth alignment, and verify measurable + visual improvement over v1 on **GPU1 (RTX 5090)**.

#### A.1 Codebase Readiness Audit & Minimal Required Edits (Audited Contracts)
Inspecting [`examples/datasets/colmap.py`](../../../examples/datasets/colmap.py), [`examples/simple_trainer.py`](../../../examples/simple_trainer.py), and [`gsplat/losses.py`](../../../gsplat/losses.py) identified exact masking and safety fixes required before running masked training:

1. **Per-Image Mask Loading & Safe Depth-Point Filtering in [`examples/datasets/colmap.py`](../../../examples/datasets/colmap.py)** (`L458–462`, `L506–556`):
   - Load optional per-image dynamic masks from `<data_dir>/masks/<image_name>` (or `<stem>.png`) as boolean keep masks (`True = static keep`, `False = dynamic ignore`), intersect with any camera ROI mask (`L506`), and apply `patch_size` random crop (`L508–515`) to `mask` **before** depth filtering.
   - When `load_depths=True` (`L534–556`), use `.get(image_name, np.empty(0, dtype=np.int32))`, apply the in-bounds `selector` (`L545–551`) **first**, and then filter out COLMAP points whose 4 bilinear sample neighbors (`floor/ceil(u, v)`) touch any `mask == False` pixel (preventing dynamic pedestrian SfM points AND `0.0` masked-boundary depth spikes).
   - *(Optional for A.5)*: Support `test_every <= 0` in `L458–462` so a true 100%-view showcase bake does not hold out hero frame `0` (`frame_0001.png`), and guard `if len(valloader) == 0: return` in `simple_trainer.py:1221`.
2. **NaN-Safe Masked Losses & Honest Masked Eval in [`examples/simple_trainer.py`](../../../examples/simple_trainer.py)** (`L756–757`, `L957–990`, `L1228–1280`):
   - **RGB-only zeroing at `L756–757`**: Zero only RGB channels (`render_colors[..., :3][~masks] = 0`) so depth channel in `RGB+ED` mode is not contaminated with `0.0` at mask edges.
   - **Empty-mask & empty-depth `NaN` guards**: Replace `l1_loss(colors[masks], pixels[masks]).mean()` (`L961`) with NaN-safe `gsplat.losses.masked_l1` (returns differentiable `0.0` if `masks.sum() == 0`), and guard depth loss at `L972` with `if cfg.depth_loss and points.shape[1] > 0:`.
   - **Un-blacked eval + honest static metrics (`L1228–1280`)**: In `eval()`, pass `masks=None` to `self.stage.render(...)` (`L1245`) so `val_step*.png` renders clean background behind vanished pedestrians (no black holes). Keep standard `psnr`/`ssim`/`lpips`, AND when `masks is not None` and `masks.any()`, compute:
     - **`masked_psnr`**: `10 * log10(1 / mse(colors[masks], pixels[masks]).clamp(min=1e-10))`.
     - **`masked_ssim`**: Per-pixel SSIM map (`return_full_image=True` / `torch_ssim_loss`) averaged **strictly over `masks == True`** (eroded by `5 px` for the `11×11` SSIM window) — **never** by averaging zeroed `0 == 0` pixels (which would artificially inflate SSIM).
   - *(All repo edits must pass `lint/format-code.sh --changed main` and `pytest tests/test_basic.py` without changing behavior on unmasked datasets.)*

#### A.2 Scene-Safe Two-Stage Distractor Masking (Pedestrians, Strollers, Vehicles & Shadows)
Export cache paths onto the 2.5 TB NVMe before loading `torchvision` weights (`~408 MB`):
```bash
export TMPDIR=/mnt/models_fast/gsplat/tmp
export TORCH_HOME=/mnt/models_fast/gsplat/cache/torch
export HF_HOME=/mnt/models_fast/gsplat/cache/hf
export XDG_CACHE_HOME=/mnt/models_fast/gsplat/cache
mkdir -p "$TMPDIR" "$TORCH_HOME" "$HF_HOME"
```

1. **Pass 1 — Inconsistency-Gated Semantic/Instance Masking (GPU1, `torchvision 0.24.1`)**:
   - Run `maskrcnn_resnet50_fpn_v2` (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`, `backpack`, `handbag`, `suitcase`, `umbrella`) unioned with `deeplabv3_resnet101` (`person`, `bicycle`, `bus`, `car`, `motorbike`) on all 250 undistorted images (`data/dji_0492_undistorted/images/`).
   - **Critical Static-Scene Protection (Caught by Scene Audit)**:
     - Two dark **bronze figurative statues** flanking the Oscar S. Straus Fountain can trigger `person` false positives, and a **parked tour bus / parked cars** along 14th St NW remain static across much of the clip.
     - **Gate**: Render each training camera from our already-converged **v1** checkpoint (`results/dji_0492_gpu1_30k/ckpts/ckpt_29999_rank0.pt`) and compute per-instance mean L1 residual (`|v1_render - gt|`). Static bronze statues and static parked vehicles have **low** v1 residual and are **kept**; genuinely moving pedestrians/vehicles have **high** v1 residual (ghosted/missing in v1) and are **masked**!
     - **Sign-Edge Protection**: Protect high-saturation NVIDIA-green `GTC26` letter pixels from asymmetric mask dilation (`~12–16 px` horizontal/upward, `~24 px` downward for foot shadows) so pedestrians standing close to the `6` never erode the green letter boundary.
2. **Pass 2 — Unlabeled Distractor Catch (Baby Strollers & Operator Shadows)**:
   - COCO has no `stroller` class; catch unmasked dynamic objects (e.g., stroller behind `6` in `prev_010`) by taking high-residual connected components (`|v1_render - gt|` blurred to ignore high-frequency static granite/cobblestones, excluding `GTC26` green pixels and filtering by minimum blob area) and merging into `data/dji_0492_undistorted/masks/<frame>.png` (`255 = static keep`, `0 = dynamic ignore`).
3. **Mask Verification Gate (Mandatory Before Training)**:
   - Inspect `data/dji_0492_undistorted/mask_check.jpg` (sample overlays) **and** a per-frame keep-ratio report + multi-view observation check confirming:
     - Pedestrians, strollers, and moving traffic are masked cleanly.
     - Static bronze statues, parked static structures, and the `GTC26` green sign are **not** falsely masked.
     - Every frame retains `> 40%` static pixels (zero all-`False` frames).

#### A.3 High-Detail Masked 40k Training on GPU1 (RTX 5090)
Run on the **exact same 250-frame `test_every=8` split** first for strict apples-to-apples A/B comparison against v1:
```bash
TMPDIR=/mnt/models_fast/gsplat/tmp \
PYTORCH_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
python examples/simple_trainer.py default \
  --data_dir data/dji_0492_undistorted \
  --data_factor 1 \
  --result_dir results/dji_0492_gpu1_v2_masked_40k \
  --max_steps 40000 \
  --eval_steps 7000 20000 40000 \
  --save_steps 20000 40000 \
  --save_ply \
  --ply_steps 40000 \
  --antialiased \
  --strategy.absgrad \
  --strategy.grow_grad2d 0.00055 \
  --strategy.refine_stop_iter 20000 \
  --strategy.reset_every 4000 \
  --strategy.pause_refine_after_reset 250 \
  --depth_loss \
  --depth_lambda 1e-2 \
  --cache_images \
  --disable_viewer
```
- **Audited Hyperparameter Rationale**:
  - **No `--opacity_reg` / `--scale_reg` under `DefaultStrategy`**: Global `opacity_reg` + `reset_opa` (which zeroes Adam's `exp_avg_sq`) causes Adam to step `-0.05` on unseen Gaussians and mass-prune valid splats within ~15 steps (`DefaultStrategy` keeps both `0.0`).
  - **No `--pose_opt` in primary v2**: COLMAP reprojection error is already `0.5711 px`, and `--pose_opt` conflicts with un-reprojected `--depth_loss` and introduces gauge drift relative to held-out eval cameras and Phases B/C. Treat `--pose_opt` (without `--depth_loss`) strictly as a separate A/B ablation if needed.
  - **`--strategy.grow_grad2d 0.00055` + `--strategy.reset_every 4000` + `--strategy.pause_refine_after_reset 250`**: Safe middle ground when compounding `absgrad`, `max_steps=40000`, `refine_stop_iter=20000`, and `--depth_loss` (last opacity reset at step `16k` leaves 4,000 full steps to recover before `20k`; 250-step pause ≈ 1 full training epoch).
- **VRAM & Size Budget on GPU1**: Expected ~1.8M–3.5M Gaussians, ~3–6 GB peak VRAM (out of 31.36 GiB), ~400–800 MB `.ply`, ~8–10 min wall time.
- **Step-7k / Step-20k Guardrail**: If `num_GS > 6.5M` or `mem > 18 GB`, raise `--strategy.grow_grad2d` to `0.00065` or add `--packed`.

#### A.4 Post-Export Floater Cleanup
- Optional standalone post-processing script producing `results/dji_0492_gpu1_v2_masked_40k/ply/point_cloud_39999_clean.ply` (keeping the raw `.ply` intact):
  - Remember [`gsplat/exporter.py`](../../../gsplat/exporter.py) stores `opacity` in **logit space** (`logit(0.02) ≈ -3.89`) and `scale_*` in **log-scale space**, and coordinates live in normalized PCA-aligned COLMAP space (`scene_scale ≈ 1.61`), not meters.
  - Prune near-invisible splats (`opacity < logit(0.02)`) and oversized background floater spikes without clipping the `GTC26` sign, fountain, or Reagan Building facade.

#### A.5 Optional 100%-View Denser Showcase Bake (After v2 A/B Passes)
- Extract ~350–400 frames (`2.5 fps` across `0–166s`), run masking at raw `1920×1080` resolution, and pass **same-polarity** masks (`255 = static keep`, `0 = dynamic ignore` — **do NOT invert!**) to `pycolmap.ImageReaderOptions.mask_path` using COLMAP's required `<image_name>.png` double-extension naming (`frame_0001.png.png` for `frame_0001.png`).
- After `pycolmap.undistort_images` (`1892×1065`), re-generate (or nearest-neighbor remap) masks for the undistorted frames and train on 100% of views (`--test_every 0 --eval_steps -1`, using the A.1 `test_every <= 0` guard; note `--eval_steps -1` skips `eval()` and `render_traj()`, while still exporting the final `.ply`).

#### Phase A Exit Gate
- `mask_check.jpg` confirms pedestrians/strollers/moving traffic are masked with **zero** false masking of the green `GTC26` sign or bronze statues.
- `val_step39999_0000.png`, `val_step39999_0015.png`, and raw `.ply` viewer-path renders show visibly eliminated pedestrian ghosts and sharper granite/fountain detail than v1.
- `masked_psnr` and `masked_ssim` improve over v1 static baseline, `.ply < 2.0 GiB`, and `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` is updated **only** after visual + SHA-256 verification.

---

### Phase B: Tiered World-Model & Diffusion View Repair (Render → Repair → Retrain)

**Goal**: Fill remaining occluded patches (e.g., areas behind stationary pedestrians) and sharpen novel/elevated viewpoints outside the handheld camera orbit without sacrificing 3DGS real-time rendering speed or distorting crisp lettering (`GTC26` / `MEMORY OF OSCAR S. STRAUS`).

Rather than relying on a single fixer for every failure mode, Phase B uses a **3-tier escalation ladder** matched to our dual-GPU workstation (**GPU1 RTX 5090 32 GB** for fast single-step / image diffusion; **GPU0 RTX PRO 6000 96 GB** for heavy video-diffusion world models):

#### Track B.1 (Primary — Fast, Weights Already Cached): NVIDIA `Difix3D+`
- **Tool**: NVIDIA **`Difix3D+`** (`https://github.com/nv-tlabs/Difix3D`, CVPR 2025 Oral) using cached `nvidia/difix_ref` (and `nvidia/difix`) in `/mnt/models_fast/gsplat/cache/hf`.
- **Decoupled Architecture (Zero Impact on `/opt/venv`; Avoids `xformers` Blackwell Failure)**:
  - Create an **inference-only** isolated `uv` venv on the 2.5 TB NVMe (`gsplat_3dgs/tools/Difix3D/.venv`) with `torch==2.9.1+cu128`, `diffusers`, `transformers`, `accelerate`, `huggingface_hub` — **do NOT install `xformers`** (use PyTorch 2.9 native SDPA `AttnProcessor2_0`, native on Blackwell `sm_120`). Redirect `HF_HOME`, `UV_CACHE_DIR`, `PIP_CACHE_DIR`, `TMPDIR` onto `/mnt/models_fast/gsplat/`.
  - Keep all 3DGS rendering and retraining inside **this repo's** `/opt/venv` + [`examples/simple_trainer.py`](../../../examples/simple_trainer.py) (avoiding upstream `simple_trainer_difix3d.py`'s older `gsplat` API & `--no-normalize-world-space` skew).
- **Workflow (Render → Pad/Repair/Unpad → Retrain on GPU1, RTX 5090 32 GB)**:
  1. Render perturbed/novel views (moderate elevation shift, tighter passes around `GTC26`, views targeting masked-pedestrian patches) from the Phase A champion checkpoint.
  2. **Pad odd dimensions to multiples of `64`** (e.g., `1892×1065` → `1920×1088`) before passing to `DifixPipeline` (SD-Turbo VAE requires multiples of 8/64), then **unpad back to exact native resolution** to preserve pixel alignment.
  3. Run single-step `Difix` (`~100 ms/view`) conditioned on the nearest clean training views and distill repaired pseudo-views back into the 3DGS model with lower loss weight (`0.2–0.3×`) than real ground-truth views.

#### Track B.2 (Precision Escalation — Zero Text/Detail Drift): `FreeFix` (Fisher-Masked Flux / SDXL)
- **When to escalate from B.1 → B.2**: If `Difix3D+` slightly softens or warps crisp scene text (`GTC26` edges, carved `MEMORY OF OSCAR S. STRAUS` granite lettering, bronze statue details) because single-step SD-Turbo edits the whole frame uniformly.
- **Tool**: **`FreeFix`** (*Zhou et al., 2026*, `https://github.com/XDimLab`) — **fine-tuning-free** interleaved 2D–3D refinement using off-the-shelf high-capacity image diffusion (**Flux** or **SDXL**) gated by a **per-pixel Fisher-information confidence mask**:
  - High-confidence, well-observed pixels (the `GTC26` sign, inscription, fountain masonry) are **mathematically locked** against generative drift.
  - Low-confidence / under-observed pixels (masked-pedestrian occlusions, grazing angles) receive targeted diffusion repair before distilling back into 3DGS.
- **Related Alternatives (Reference)**: **`Splatent`** (CVPR 2026, `https://github.com/orhir/Splatent`, reference-guided SD-Turbo diffusion in 3DGS latent space) and **`RI3D`** (ICCV 2025, `AvinashPaliwal/RI3D`, separate ControlNet+LoRA repair vs. SD2 inpainting models for unobserved holes).

#### Track B.3 (Far-Extrapolation & Aerial Orbit — Multi-View Video Consistency): `GSFixer` / `NVIDIA GEN3C` / `StreetCrafter`
- **When to escalate to B.3**: Single-image fixers (B.1/B.2) repair one view at a time and can shimmer across large viewpoint extrapolations (e.g., a high drone-like orbit above the Oscar Straus Memorial plaza and Reagan Building facade that the handheld Osmo Pocket 3 never filmed).
- **Tools (Run on GPU0 — RTX PRO 6000 96 GB for high video-diffusion VRAM headroom; isolated venvs on `/mnt/models_fast/gsplat/tools/`)**:
  - **`GSFixer`** (`https://github.com/GVCLab/GSFixer`) or **`3DGS-Enhancer`** (`https://github.com/xiliu8006/3DGS-Enhancer`): Reference-guided **video diffusion** that repairs an entire rendered 3DGS flythrough coherently in one spatio-temporal pass before fine-tuning the splats.
  - **`NVIDIA GEN3C`** (`https://github.com/nv-tlabs/GEN3C`, CVPR 2025 Highlight) & **`NVIDIA Lyra` 1.0/2.0** (`https://github.com/nv-tlabs/lyra`, ICLR 2026 / SIGGRAPH Asia): Maintains an explicit **3D point-cloud cache** to generate camera-controlled multi-view-consistent video for true aerial/elevated camera trajectories (`Lyra` self-distills directly into explorable 3DGS / Isaac Sim assets).
  - **`StreetCrafter`** (`https://github.com/zju3dv/street_crafter`, CVPR 2025) & **`ReconDreamer++`** (`https://github.com/GigaAI-research/ReconDreamer-Plus`): Outdoor street-scene video diffusion conditioned directly on **rendered LiDAR point clouds** — direct synergy once Phase C.2 USGS DC LiDAR is registered to the plaza.

#### Phase B Evaluation & Guardrail Gate (Mandatory Before Replacing Delivered `.ply`)
- Score every Phase B variant (`B.1 Difix3D+`, `B.2 FreeFix`, `B.3 GSFixer/GEN3C`) against the **exact same frozen gold static evaluation mask** (`data/dji_0492_undistorted/masks_gold_val/`) and the Phase A champion (`v2.1-HD` / A.5 dense).
- **Text & Geometry Integrity Check**: Zoomed crops on `GTC26` letter edges, carved `MEMORY OF OSCAR S. STRAUS` granite text, and both bronze statues must show **zero generative distortion** while elevated/extrapolated novel-view renders show measurably fewer floaters and cleaner hole fills.

---

### Phase C: Geospatial Intelligence (GEOINT) & Multi-Source Data Fusion

> **Detailed Master Plan**: See [`Nvidia_GTC-DC-2026_phase_c_geoint_plan.md`](Nvidia_GTC-DC-2026_phase_c_geoint_plan.md) for the full, multi-agent-audited Phase C specification (NVIDIA/Nerfstudio `gsplat` native `camera_model="ortho"` + 3DGUT contracts, live-verified March 2024 DC QL1 LiDAR `2016.las` + March 2025 8 cm `Ortho_2025` + `Planimetrics_2023`, `MoGe`/`DA-V2-Metric` temporal-gap priors, Sim(3)+ICP registration, and metric ENU / OpenUSD / 3D Tiles export).

**Goal**: Fuse our ground-level handheld 3DGS with foundation depth priors and authoritative Washington, DC geospatial data anchored to the exact site to achieve survey-grade metric accuracy, stronger geometry in textureless regions, and city-scale aerial-ground context.

#### Authoritative Site Anchor (Verified via OpenStreetMap `way/553142979` & USGS/DC Geodetic Reference)
- **Site Name**: **Oscar Straus Memorial** (Oscar Straus Memorial Fountain), 14th Street NW (Ronald Reagan Building & International Trade Center plaza, between Pennsylvania Ave NW and Constitution Ave NW), Washington, DC 20230
- **Exact WGS84 Centroid (Local ENU Origin)**: **`38.8938362° N, -77.0316168° E`** (`38°53′37.81″ N, 77°01′53.82″ W`)
- **Fountain Footprint Bounding Box (WGS84, OSM `way/553142979`)**:
  - Latitude: `38.8937756° N` to `38.8939069° N` (~14.6 m N–S)
  - Longitude: `-77.0317010° E` to `-77.0315322° E` (~14.6 m E–W)
- **Geodetic Precision Rule**: Use the WGS84 centroid as the ENU origin and LiDAR tile query center; derive final sub-decimeter metric alignment directly by Sim(3) + multi-scale ICP registration of our COLMAP cloud against the authoritative LiDAR points of the fountain basin rim, central pedestal, and Ronald Reagan Building facade.

#### Track C.1 — Scale-Aligned Monocular Depth Priors (Fastest Fusion, Works on Temporary `GTC26` Sign)
- **Why**: Historical airborne LiDAR does **not** contain the temporary `GTC26` sign, and smooth green acrylic + flat fountain water have sparse SIFT features.
- **Method**: Run **Depth Anything V2** (outputs affine-invariant **inverse depth / disparity**) or **Depth Pro / MoGe** (outputs metric **depth $Z$**) in an isolated venv (`TORCH_HOME` / `HF_HOME` on `/mnt/models_fast/gsplat/cache`) over `data/dji_0492_undistorted/images/`.
- **Integration**: Wire a dense-depth loader into `examples/datasets/colmap.py` and supervise rendered expected depth using **`gsplat.losses.pearson_depth_loss(pred_depth, gt_depth, mask)`** (already implemented at [`gsplat/losses.py`](../../../gsplat/losses.py) `L279–320` — NaN-safe and scale+shift invariant!), excluding masked dynamic pixels and sky pixels.

#### Track C.2 — Authoritative DC Airborne LiDAR + 3D Building Fusion (Metric Georeferencing & Aerial Context)
- **Data Sources (Public / Free for Federal Triangle, Washington, DC)**:
  - **USGS 3DEP / DC OCTO QL1/QL0 Airborne LiDAR** (`.laz`/`.las`, projected NAD83 `EPSG:6487` / `EPSG:6347` with **orthometric `NAVD88` heights `EPSG:5703`**).
  - **DC Open Data / OpenStreetMap 3D Building Footprints** & aerial orthophoto / 3D Tiles.
- **Fusion Pipeline (Isolated Geospatial Venv: `laspy[lazrs]`, `pyproj` with `GEOID18`, `open3d`, `shapely` on `/mnt/models_fast/gsplat/`)**:
  1. Clip the DC LiDAR tile to a 100 m radius around **`38.8938362° N, -77.0316168° E`** (OSM `way/553142979`), filter ASPRS classes (`2=ground, 6=building`, dropping noise `7/18`), and convert vertical heights via **`GEOID18` compound CRS** (`NAVD88 → WGS84` ellipsoidal height: in Washington, DC, $h_{\text{WGS84}} \approx H_{\text{NAVD88}} - 32.5\text{ m}$ — skipping geoid correction causes a ~32.5 m vertical offset in CesiumJS/Omniverse!). Transform to local metric ENU (meters, Z-up) centered on the Oscar Straus Memorial centroid.
  2. Compute a **Sim(3) registration** aligning `data/dji_0492_undistorted/sparse/0` to the ENU LiDAR cloud using 4–6 architectural GCPs (fountain center pedestal, Reagan Building arch corners) + multi-scale ICP.
  3. **Coordinate-Safe Training & Fusion**:
     - Merge LiDAR roof/upper-facade/ground-plane points (excluding the temporary `GTC26` bounding box, and projecting multi-view image RGB onto colorless LiDAR points) into initialization.
     - **Critical `normalize_world_space` rule**: [`examples/simple_trainer.py`](../../../examples/simple_trainer.py) defaults to `normalize_world_space=True`, which overwrites ENU metric scale and Z-up! Either keep normalized training for numerical stability and apply `np.linalg.inv(parser.transform)` at export time (preferred), or train with `--no-normalize_world_space` with verified `near_plane`/`far_plane`.
  4. **Geospatial Standards Delivery**: Export the georeferenced splat to **OGC 3D Tiles** (`KHR_gaussian_splatting` / `.spz`, applying the glTF Y-up ↔ ENU Z-up axis convention inside the 3D Tiles ECEF transform) or **OpenUSD** for CesiumJS, Unreal, or NVIDIA Omniverse / Isaac Sim.

---

### Phase D: Full-Stack Validation, Chronological Static-Truth Diffing & Surface-Aligned Geometry (`2DGS` + Stage 6 `GaussianWrapping`)

> **Detailed Gap-Audited Master Plan**: See [`Nvidia_GTC-DC-2026_phase_d_validation_chronology_and_mesh_plan.md`](Nvidia_GTC-DC-2026_phase_d_validation_chronology_and_mesh_plan.md) for the complete validation-first workflow:
> - **Stage 0 (Full-Stack Validation & Live `viser` Inspection Gate)** — runs FIRST before any new training or optimizations.
> - **Stage 1 (Chronological 2015–2026 Static-Truth & Change-Detection Baseline)** — fuses 5 DC LiDAR epochs (`2015/2018/2020/2022/2024`) + 6 8 cm orthophoto epochs (`2015–2025`) to separate permanent static architecture from ephemeral people/cars and verified Dec 2026 `GTC26` installations.
> - **D.1 — `gsplat` 2DGS + Decoupled Open3D TSDF Mesh**: Fixes all **14 line-numbered audited gaps** (`G1–G11` in [`examples/simple_trainer_2dgs.py`](../../../examples/simple_trainer_2dgs.py) including the `--absgrad` crash, missing `scene_scale`, unmasked `normal_loss`/`dist_loss`, empty-points `depth_loss` NaN, `--test_every 0` crash, eval NaN/missing masked metrics, missing `--save_ply`/`--cache_images`/`--disable_video`/`--depth_mode`; and `V1–V3` 4D viewer crashes in [`examples/simple_viewer_2dgs.py`](../../../examples/simple_viewer_2dgs.py)), runs 5 mandatory unit/smoke tests, and extracts a Metric ENU TSDF mesh using `open3d 0.20.0` already installed in `gsplat_3dgs/tools/geoint/.venv` (zero `/opt/venv` mutation).
> - **D.2 — Watertight Textured Mesh (`GaussianWrapping`)**: Host-executed sibling `cu128` (`sm_120`) container blueprint closing all C++ `-dev` header, PyG, 9 CUDA submodule, and dynamic-masking gaps, with a mandatory 1-step `sm_120` smoke gate.
> - **Deferred Visual Polish & Model Upgrades**: Explicitly parked until Stages 0–1 and Phase D baselines are validated.

---

### Live-Verified Model Download, `hf` CLI, Storage & Gap Matrix (All Phases)

#### Container Tooling & Storage Audit
- **`hf` CLI**: Already installed at `/opt/venv/bin/hf` (**`huggingface_hub 2.6.0`** — latest release, no install/upgrade needed).
- **HF Authentication**: Currently **anonymous** (`HF token present: False`). All 7 models below across Phases A–C are **`gated=False`** (public downloads work without login); `hf auth login` is only needed if adding gated world models later (e.g., NVIDIA Cosmos Predict).
- **Critical Storage Routing**: Primary NVMe (`/` & `/root/.cache/huggingface`, already holding `409 GB` of HF cache) has `100 GB` free (`98%` full), while `/mnt/models_fast` has **`2.5 TB` free** (`32%` used). **Every model download, `hf download`, and isolated venv MUST redirect caches to `/mnt/models_fast/gsplat/cache/{hf,torch,uv,pip}`** (never default `/root/.cache/*`):
  ```bash
  export HF_HOME=/mnt/models_fast/gsplat/cache/hf
  export TORCH_HOME=/mnt/models_fast/gsplat/cache/torch
  export UV_CACHE_DIR=/mnt/models_fast/gsplat/cache/uv
  export PIP_CACHE_DIR=/mnt/models_fast/gsplat/cache/pip
  export XDG_CACHE_HOME=/mnt/models_fast/gsplat/cache
  export TMPDIR=/mnt/models_fast/gsplat/tmp
  ```

#### Exact Model Sizes, Cache Status & Gaps by Phase

| Phase | Artifact / Model ID | Cache Status (`/mnt/models_fast/gsplat/`) | Size | Remaining Gaps Before Execution |
| :--- | :--- | :--- | ---: | :--- |
| **Phase A** *(Done)* | `maskrcnn_resnet50_fpn_v2` + `deeplabv3_resnet101` | **CACHED** (`cache/torch/hub/checkpoints/`) | **0.41 GB** | Complete (used in `v2` & SAM 2.1 seeding). |
| **Phase A** *(Done / A.5 Running)* | `facebook/sam2.1-hiera-large` | **CACHED** (`cache/hf/hub/`) + isolated venv `tools/sam2/.venv` | **1.70 GB** | Complete (`v2.1` / `v2.1-HD` verified; A.5 dense 374-frame bake running). |
| **Phase B.1** (`Difix3D+`) | `nvidia/difix_ref` + `nvidia/difix` | **CACHED** (`cache/hf/hub/`) | **8.5 GB** *(deduped)* | Create isolated venv `gsplat_3dgs/tools/Difix3D/.venv` (`torch 2.9.1+cu128`, `diffusers`, `transformers`, `accelerate`, PyTorch SDPA, no `xformers`) + pad-to-64 script. |
| **Phase B.2** *(Optional)* | `FreeFix` (Flux / SDXL + Fisher confidence mask) / `Splatent` | Not downloaded yet (Flux requires `hf auth login` if gated; SDXL public) | **6–24 GB** | Only pull if B.1 `Difix3D+` shows text/inscription softening; isolate under `gsplat_3dgs/tools/freefix/.venv`. |
| **Phase B.3** *(Optional)* | `GSFixer` (`GVCLab/GSFixer`) / `NVIDIA GEN3C` / `Lyra` / `StreetCrafter` | Not downloaded yet (public/gated varies by backbone) | **10–30 GB** | Only pull for far-extrapolated / elevated aerial flyovers; run on **GPU0 (RTX PRO 6000 96 GB)** inside isolated venv under `gsplat_3dgs/tools/`. |
| **Phase C.1** (Depth Priors) | `Depth-Anything-V2-Large-hf`, `Depth-Anything-V2-Metric-Outdoor-Large-hf`, `Ruicheng/moge-vitl`, `apple/DepthPro` | **ALL 4 CACHED** (`cache/hf/hub/`) | **5.6 GB** | Create isolated venv on `/mnt/models_fast/gsplat/tools/` (`transformers` / `timm`) + dense-depth loader wiring to `gsplat.losses.pearson_depth_loss`. |
| **Phase C.2** (DC LiDAR GEOINT) | `USGS_LPC_Sandy_Supplemental_NCR_VA_MD_DC_QL2_LiDAR_18SUJ322306.laz` | **CACHED** (`data/geoint/`, SHA-256 `4ef558fc...`) | **0.07 GB** (`68 MB` LAZ) | Create isolated geospatial venv `gsplat_3dgs/tools/geoint/.venv` (`laspy[lazrs]`, `pyproj` with `GEOID18`, `open3d`, `shapely`) + Sim(3)/ICP & `inv(parser.transform)` export script. |
| **Phase D.1** (`2DGS`) | None (uses `examples/simple_trainer_2dgs.py`) | Built-in | **0 GB** | Trainer gaps: no `--save_ply`, no `--cache_images`, no `--disable_video`, unmasked `normal_loss`/`dist_loss`, unmasked `eval()`, missing `scene_scale` in `initialize_state()`. |
| **Phase D.2** (`GaussianWrapping`) | `diego1401/GaussianWrapping` + 9 CUDA submodules | Not cloned yet | ~2–4 GB build | Missing C++/EGL dev headers (`libcgal-dev`, `libgmp-dev`, `libmpfr-dev`, `libboost-all-dev`, `libeigen3-dev`, `libegl1-mesa-dev`, `libglvnd-dev`) + `open3d`/`skimage`/`torch_geometric`/9 submodules → dedicated sibling `cu128`/`sm_120` container. |

- **Cached Footprint on `/mnt/models_fast/gsplat/`**: `16 GB` HF cache + `0.65 GB` Torch cache + `68 MB` USGS LiDAR tile (with **`2.5 TB` still free**, `33%` used).

---

### Recommended Execution Priority (Best Course of Action)

| Order | Phase | Status / Effort | Expected Visual Gain | Container Rebuild? |
| :--- | :--- | :--- | :--- | :--- |
| **1 (Done)** | **Phase A (A.1–A.3 + SAM 2.1 Upgrade)**: Mask wiring, SAM 2.1 bidirectional video tracking + 3D-anchor whitelist + shadow catch, parallel 40k `v2.1` & `v2.1-HD` runs | **DONE** (`+1.32 dB` Gold PSNR, `-25.3%` Gold LPIPS, `620 MB` `.ply` delivered) | **Huge** — 100% pedestrian ghost removal + sharper granite/sign | **No** |
| **2 (Active)** | **Phase A.4–A.5**: 374-frame dense SAM 2.1 100%-view showcase bake + optional logit/log-space floater cleanup | **In Progress** (~15–20 min remaining) | **High** — denser orbit coverage & cleaner turntable `.ply` | **No** |
| **3 (Next)** | **Phase B.1 (`Difix3D+`)** → escalate to **B.2 (`FreeFix`)** if text softens or **B.3 (`GSFixer` / `GEN3C` on GPU0 96 GB)** for aerial orbits | Medium (B.1 weights already cached; isolated SDPA venv) | **High** for occluded patches & elevated/extrapolated novel angles | **No** (isolated venv on `/mnt/models_fast`) |
| **4** | **Phase C**: `Depth Anything V2` / `MoGe` / `DepthPro` + `pearson_depth_loss` & DC LiDAR `GEOID18` Sim(3) metric fusion + 3D Tiles | Medium–High (all 4 depth models + USGS tile already cached) | **High** for metric accuracy, roof/plaza context & GIS/Omniverse delivery | **No** (isolated venv on `/mnt/models_fast`) |
| **5** | **Phase D.1 / D.2**: `2DGS` surfels (after targeted trainer fixes) or `GaussianWrapping` watertight textured mesh | Medium (D.1) / High (D.2) | **High** for flat letter faces or simulation/CAD/Blender meshes | **D.1: No / D.2: Dedicated sibling container** |

---

## Visualization & Milestone Progression Guide (All Phases: `v1` → `Phase F.2`)

Full repository viewer reference: [`../docs/visualizing-3dgs.md`](../docs/visualizing-3dgs.md). Because `--network=host` is enabled and the devcontainer defaults to headless **GPU1 (RTX 5090, 32 GB)**, `viser` binds directly on `http://localhost:8080` (and `:8081` for side-by-side comparisons; avoid `:5555` and `:8000`).

### Complete Milestone `.ply` / `.pt` Progression Table

| Milestone | Path | Size | Coord Space | Viewer Command |
| :--- | :--- | :---: | :---: | :--- |
| **1. v1 Baseline (30k unmasked)** | `results/dji_0492_gpu1_30k/ply/point_cloud_29999.ply` | `213 MB` | Normalized | `python examples/simple_viewer.py --ply <path> --port 8080` |
| **2. v2 Mask R-CNN (40k)** | `results/dji_0492_gpu1_v2_masked_40k/ply/point_cloud_39999.ply` | `390 MB` | Normalized | `python examples/simple_viewer.py --ply <path> --port 8080` |
| **3. v2.1-HD SAM 2.1 (40k)** | `results/dji_0492_gpu0_v21_sam2_hd_40k/ply/point_cloud_39999.ply` | `620 MB` | Normalized | `python examples/simple_viewer.py --ply <path> --port 8080` |
| **4. A.5 Dense 374f (45k clean)** | `results/dji_0492_gpu1_showcase_45k/ply/point_cloud_44999_clean.ply` | `412 MB` | Normalized | `python examples/simple_viewer.py --ply <path> --port 8080` |
| **5. Phase B Difix3D+ (R2 clean)** | `results/dji_0492_phase_b_difix/round2/distilled_r2_clean.ply` | `428 MB` | Normalized | `python examples/simple_viewer.py --ply <path> --port 8080` |
| **6. Phase C GEOINT (Normalized)** | `results/dji_0492_phase_c_geoint/c3b_aerial_geoint.ply` | `448 MB` | Normalized | `python examples/simple_viewer.py --ply <path> --port 8080` |
| **7. Phase C GEOINT (Metric ENU)** | `results/dji_0492_phase_c_geoint/export/straus_gtc26_metric_enu.ply` | `448 MB` | **Metric ENU** | `python examples/simready_viewer.py --ply <path> --port 8080` |
| **8. Phase D.1 2DGS Surfels** | `results/dji_0492_phase_d1_2dgs_30k/ckpts/ckpt_29999.pt` | `327 MB` | Normalized | `python examples/simple_viewer_2dgs.py --ckpt <path> --port 8080` |
| **9. Phase C+ / F.0 Baseline** | `gsplat_3dgs/backups/f0_phase_c_plus_baseline/straus_gtc26_phase_c_plus_metric_enu.ply` | `464 MB` | **Metric ENU** | `python examples/simready_viewer.py --ply <path> --port 8080` |
| **10. Phase F.2 Visual Polish** | `results/dji_0492_phase_c_plus/f2_polish/straus_gtc26_phase_f2_metric_enu.ply` | `464 MB` | **Metric ENU** | `python examples/simready_viewer.py --port 8080` *(default)* |

### Key Interactive & Comparison Commands

```bash
# 1. Recommended default: Phase F.2 polished Metric ENU 3DGS + optional ESDF/PhysX/PBR overlays
#    (sets far_plane=500.0 so the 175 m skyline & 360 m sky cap never clip, antialiased)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
python examples/simready_viewer.py --port 8080

# 2. Live side-by-side progress comparison on :8080 vs. :8081 (two browser tabs)
#    Terminal 1 (Before, e.g., Phase C+ F.0 baseline -> http://localhost:8080):
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
python examples/simready_viewer.py \
  --ply gsplat_3dgs/backups/f0_phase_c_plus_baseline/straus_gtc26_phase_c_plus_metric_enu.ply \
  --port 8080
#    Terminal 2 (After, Phase F.2 polished -> http://localhost:8081):
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
python examples/simready_viewer.py \
  --ply results/dji_0492_phase_c_plus/f2_polish/straus_gtc26_phase_f2_metric_enu.ply \
  --port 8081

# 3. Inspect Phase F.4 smoothed Microduck planar apron collider on top of F.2 splats
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
python examples/simready_viewer.py \
  --ply results/dji_0492_phase_c_plus/f2_polish/straus_gtc26_phase_f2_metric_enu.ply \
  --collider results/dji_0492_phase_f_arena/physics/straus_microduck_collision_mesh.ply \
  --port 8080

# 4. Headless 1080p60 flyby or side-by-side A/B video render from saved nerfview camera paths
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
python examples/render_flyby_video.py \
  --ply gsplat_3dgs/backups/f0_phase_c_plus_baseline/straus_gtc26_phase_c_plus_metric_enu.ply \
  --compare_ply results/dji_0492_phase_c_plus/f2_polish/straus_gtc26_phase_f2_metric_enu.ply \
  --camera_path results/dji_0492_phase_c_plus/camera_paths/02_straus_architectural_flyby.json \
  --output results/dji_0492_phase_c_plus/videos/polished_f2/ab_compare.mp4
```

- **Saved `nerfview` Camera Paths** (`results/dji_0492_phase_c_plus/camera_paths/`): `01_gtc26_hero_showcase.json`, `02_straus_architectural_flyby.json`, `03_microduck_ego_parade.json`.
- **Host OpenUSD / Isaac Sim Stages**: `results/dji_0492_phase_e_simready/usd/straus_memorial_simready.usdc`, `results/dji_0492_phase_c_plus/usd/straus_memorial_hybrid_3dgs_physx.usdc`, and `results/dji_0492_phase_f_arena/usd/straus_memorial_arena_scene.usdc` (via `gsplat_3dgs/tools/simready/host_launch_isaac_sim_audit.sh`).
