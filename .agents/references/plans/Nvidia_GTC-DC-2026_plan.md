# Plan: NVIDIA GTC DC 2026 Sign — 5-Stage 3DGS Pipeline (GPU1 / RTX 5090) & `GaussianWrapping` Readiness

- **Project**: 3D Gaussian Splatting reconstruction of the **NVIDIA GTC DC 2026** sign
- **Status**: Stages 1–5 Verified & Delivered (See [`../notes/Nvidia_GTC-DC-2026-3dgs-report.md`](../notes/Nvidia_GTC-DC-2026-3dgs-report.md); Stage 6 Optional)
- **Target GPU**: **`GPU1` (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`) — NVIDIA GeForce RTX 5090 (32 GB, `sm_120`)**
- **Input Footage**: `media_3dgs/DJI_20261203140438_0492_D.MP4` (DJI Osmo Pocket 3; 6 streams: Stream `0:v:0` is 1920×1080 HEVC Main 10 `yuv420p10le`, `color_range=tv`, `bt709`, 59.94 fps, 177.68 s / 10,650 frames, 37.6 Mbps; Stream `0:5` is a 1280×720 MJPEG `attached_pic` thumbnail)
- **Working Storage (Most Free Space)**: Fast NVMe via repo-root symlinks `data/` and `results/` (`gsplat_3dgs` → `/mnt/models_fast/gsplat`, **2.5 TB free**, 32% used), plus `TMPDIR=/mnt/models_fast/gsplat/tmp`
- **Final `.ply` Delivery Path**: `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` (**ONLY** the single final verified `.ply` file is copied into `media_3dgs/`, preserving the 48 GB free primary NVMe)
- **Primary Reference Files**:
  - [`examples/simple_trainer.py`](../../../examples/simple_trainer.py)
  - [`examples/datasets/colmap.py`](../../../examples/datasets/colmap.py)
  - [`examples/simple_viewer.py`](../../../examples/simple_viewer.py)
  - [`gsplat/strategy/default.py`](../../../gsplat/strategy/default.py)
  - [`gsplat/exporter.py`](../../../gsplat/exporter.py)
  - [`../docs/visualizing-3dgs.md`](../docs/visualizing-3dgs.md)
  - [`../notes/blackwell-garden-benchmark.md`](../notes/blackwell-garden-benchmark.md)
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
| **Python & Custom CUDA Submodules + Build Cache Hygiene** | `open3d==0.19.0`, `scikit-image`, `einops`, `dacite`, `wandb`, `torch_geometric` + `torch_scatter`/`torch_sparse`/`torch_cluster` + 9 CUDA submodules (`diff-gaussian-rasterization{,_ours,_ms,_sof}`, `simple-knn`, `fused-ssim`, `tetra_triangulation`, `nvdiffrast`, `warp-patch-ncc`) | Not installed in `/opt/venv`. Also note: default `/root/.cache/*` and `/tmp` live on the 99%-full 48 GB root NVMe. | Clone onto fast NVMe (`gsplat_3dgs/tools/GaussianWrapping`) and explicitly redirect `UV_CACHE_DIR`, `PIP_CACHE_DIR`, `CCACHE_DIR`, `TORCH_EXTENSIONS_DIR`, and `TMPDIR` onto `/mnt/models_fast/gsplat/` before compiling so builds cannot fill the 48 GB root NVMe. |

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
