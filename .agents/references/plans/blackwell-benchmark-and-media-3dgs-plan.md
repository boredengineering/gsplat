# Plan: Blackwell (`sm_120`) 3DGS Benchmark Validation & Custom `media_3dgs` Pipeline

- **Status**: Phase 1 Verified (Phase 2 Ready — Awaiting Approval)
- **Target Hardware**:
  - `cuda:0`: NVIDIA RTX PRO 6000 Blackwell Workstation Edition (98 GB, `sm_120`)
  - `cuda:1`: NVIDIA GeForce RTX 5090 (32 GB, `sm_120`)
- **Primary Reference Files**:
  - [`examples/simple_trainer.py`](../../../examples/simple_trainer.py)
  - [`examples/datasets/colmap.py`](../../../examples/datasets/colmap.py)
  - [`examples/datasets/download_dataset.py`](../../../examples/datasets/download_dataset.py)
  - [`examples/benchmarks/basic.sh`](../../../examples/benchmarks/basic.sh)
  - [`EXPLORATION.md`](../../../EXPLORATION.md)
  - [`../notes/blackwell-sm120-cuda-extensions.md`](../notes/blackwell-sm120-cuda-extensions.md)

---

## Objective

Establish a verified, reproducible **Blackwell `sm_120` 3DGS baseline** on a standard public Mip-NeRF 360 scene (`garden`) first — confirming throughput, VRAM, PSNR/SSIM/LPIPS, `fused_ssim`, `fused_bilagrid`, `ppisp`, and `.ply` export end-to-end — and **then** run a clean, disk-conscious SfM + 3DGS reconstruction pipeline on the custom DJI footage (`DJI_20261203140438_0492_D.MP4`, 1920×1080, 59.94 fps, 10-bit HEVC, 177.7 s).

---

## Resource & Safety Preconditions

- **Storage & Fast NVMe Workspace Topology**:
  - Primary NVMe (`/`): ~48 GB free (99% used) — keep datasets and training outputs off it.
  - Secondary NVMe (`/dev/nvme1n1p1` mounted at `/mnt/models_fast`): **2.5 TB free** (32% used).
  - Dedicated 3DGS workspace folder on the fast NVMe: `/mnt/models_fast/gsplat/{data,results}` (owned by repository UID/GID `1000:1000`).
  - Workspace symlinks at repository root (excluded from Git via `.gitignore` and `.git/info/exclude`):
    - `gsplat_3dgs -> /mnt/models_fast/gsplat`
    - `data -> /mnt/models_fast/gsplat/data`
    - `results -> /mnt/models_fast/gsplat/results`
  - All training and dataset commands reference repo-relative `data/...` and `results/...`, transparently storing all large data and artifacts on the 2.5 TB NVMe drive.
- **Port Policy**: Host networking (`--network=host`) exposes `viser` directly on `:8080` and TensorBoard on `:6006`. Avoid `:5555` and `:8000`.
- **Strategy Guardrail**: Prefer `default` strategy (optionally with `--strategy.absgrad`) for initial validation; avoid high-Gaussian-count (>8M) `mcmc` runs until upstream `gsplat` PR `#1060` (`RelocationCUDA.cu` `pow(-1.0f, k)` fast-math fix) is evaluated.

---

## Phase 1: Public Benchmark Baseline (`Mip-NeRF 360 / garden`)

### 1.1 Acquire Benchmark Scene (`garden`)
- Extract `garden/` from Mip-NeRF 360 (`http://storage.googleapis.com/gresearch/refraw360/360_v2.zip`) directly into `data/360_v2/garden` via HTTP range requests (~3.01 GB / 751 files instead of downloading the full 12.54 GB archive).
- Verify expected COLMAP layout and integrity:
  - `data/360_v2/garden/images/`
  - `data/360_v2/garden/images_4/`
  - `data/360_v2/garden/sparse/0/{cameras.bin,images.bin,points3D.bin}`

### 1.2 Fast 7k-Step Smoke Benchmark (RTX PRO 6000 Blackwell)
Run [`examples/simple_trainer.py`](../../../examples/simple_trainer.py) on `cuda:0` with `--cache_images` and `--disable_viewer` to validate training loop stability, `fused_ssim`, step time, VRAM, and metrics against [`EXPLORATION.md`](../../../EXPLORATION.md) (`garden` @ 7k: PSNR `~26.29`, SSIM `~0.833`, LPIPS `~0.123`):

```bash
CUDA_VISIBLE_DEVICES=0 python examples/simple_trainer.py default \
  --data_dir data/360_v2/garden \
  --data_factor 4 \
  --result_dir results/bench_garden_default_7k \
  --max_steps 7000 \
  --eval_steps 7000 \
  --save_steps 7000 \
  --cache_images \
  --disable_viewer
```

### 1.3 Full 30k-Step Baseline, Post-Processing Extension Matrix & Cross-GPU Comparison
Once the 7k smoke benchmark matches reference metrics cleanly, execute the validation matrix:

| Run ID | GPU | Output Dir | Key Config Delta | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `garden_default_7k` | `cuda:0` (RTX PRO 6000) | `results/bench_garden_default_7k` | `--max_steps 7000 --eval_steps 7000 --save_steps 7000 --cache_images` | Fast 7k smoke baseline vs. `EXPLORATION.md` |
| `garden_default_30k` | `cuda:0` (RTX PRO 6000) | `results/bench_garden_default_30k` | `--max_steps 30000 --eval_steps 7000 30000 --save_steps 7000 30000 --save_ply --ply_steps 30000 --cache_images` | Full 30k quality + throughput baseline + `.ply` export |
| `garden_bilagrid_7k` | `cuda:0` (RTX PRO 6000) | `results/bench_garden_bilagrid_7k` | `--post_processing bilateral_grid --bilateral_grid_fused --max_steps 7000 --eval_steps 7000 --save_steps 7000 --cache_images` | End-to-end validation of rebuilt `fused_bilagrid` (`sm_120`) in training |
| `garden_ppisp_7k` | `cuda:0` (RTX PRO 6000) | `results/bench_garden_ppisp_7k` | `--post_processing ppisp --ppisp_controller_activation_num_steps 5000 --max_steps 7000 --eval_steps 7000 --save_steps 7000 --cache_images` | End-to-end validation of `ppisp` + controller distillation (`sm_120`) in training |
| `garden_5090_7k` | `cuda:1` (RTX 5090) | `results/bench_garden_5090_7k` | Same as `garden_default_7k` on `CUDA_VISIBLE_DEVICES=1` | Cross-GPU Blackwell throughput comparison (RTX PRO 6000 vs. RTX 5090) |

### 1.4 Benchmark Exit Gate (Passed — See [`blackwell-garden-benchmark.md`](../notes/blackwell-garden-benchmark.md))
- [x] Zero CUDA errors, zero `NaN` losses/gradients across all 5 runs (`garden_default_7k`, `garden_default_30k`, `garden_5090_7k`, `garden_bilagrid_7k`, `garden_ppisp_7k`).
- [x] `garden_default_30k` @ 7k achieved `PSNR 26.59 dB`, `SSIM 0.8383`, `LPIPS 0.118` (beating `EXPLORATION.md` reference) and @ 30k achieved `PSNR 27.72 dB`, `SSIM 0.8714`, `LPIPS 0.071` in `581.6 s` (`5.05M` GS, `7.46 GB` peak VRAM).
- [x] `fused_ssim`, `fused_bilagrid`, and `ppisp` all completed training + evaluation + trajectory rendering without errors.
- [x] Exported `results/bench_garden_default_30k/ply/point_cloud_29999.ply` (`1.11 GiB`, `5,046,712` vertices) validated cleanly via `load_ply_to_splats` + `GaussianScene.from_splats` + `rasterization` (matching [`examples/simple_viewer.py`](../../../examples/simple_viewer.py)).
- [x] Full metrics recorded in [`../notes/blackwell-garden-benchmark.md`](../notes/blackwell-garden-benchmark.md) and [`.agents/memory/INDEX.md`](../../memory/INDEX.md).

---

## Phase 2: Custom Footage Pipeline (`media_3dgs/DJI_20261203140438_0492_D.MP4`)

### 2.1 Footage Audit & Smart Frame Extraction
Source video: `media_3dgs/DJI_20261203140438_0492_D.MP4` (1920×1080, 59.94 fps, 10-bit HEVC `yuv420p10le`, 177.7 s / 10,650 frames).

1. **Quick visual/motion inspection**: Sample ~12 contact-sheet frames across the 177.7 s clip into `data/dji_0492/preview/` to check camera motion, static/blurry segments, exposure shifts, and scene bounds (trimming dead start/end frames if present).
2. **Subsampled extraction (sharpness-aware)**:
   - Extract candidate frames with `ffmpeg` at **2 fps** (~355 frames) or **1.5 fps** (~265 frames) as 8-bit sRGB PNG/JPG (converting `yuv420p10le` → `rgb24` cleanly with `-pix_fmt rgb24` / `-q:v 2`), avoiding extracting all 10,650 frames.
   - Optionally filter motion-blurred frames using Laplacian variance (`cv2.Laplacian`) to keep the sharpest ~200–250 frames with consistent temporal overlap (~0.5–0.8 s spacing).
   - Output directory: `data/dji_0492/images/`.

### 2.2 Structure-from-Motion (SfM) & Undistortion (`pycolmap 4.2.1`)
Because both CLI `colmap 3.7` and `pycolmap 4.2.1` are CPU-only in this container, use **`pycolmap 4.2.1`** with multi-threaded CPU SIFT + **sequential matching** (ideal for continuous video trajectories, $O(N \cdot k)$ instead of $O(N^2)$ exhaustive matching):

1. **Feature extraction**: `pycolmap.extract_features` with `camera_mode=pycolmap.CameraMode.SINGLE`, `device=pycolmap.Device.cpu` (single shared camera model `OPENCV` via `ImageReaderOptions` for DJI fixed lens; `max_num_features=8192` in `FeatureExtractionOptions`).
2. **Sequential matching**: `pycolmap.match_sequential` with `pairing_options=pycolmap.SequentialPairingOptions(overlap=15, quadratic_overlap=True)` and `device=pycolmap.Device.cpu`.
3. **Incremental mapping**: `pycolmap.incremental_mapping` → `data/dji_0492/sparse_distorted/0`.
4. **Quality gate on SfM**:
   - Registered image ratio >= 90% of extracted frames.
   - Mean reprojection error < 1.5 px and >= 15,000 triangulated 3D points.
5. **Undistortion to `PINHOLE`**:
   - Run `pycolmap.undistort_images(output_path=..., input_path=..., image_path=...)` → `data/dji_0492_undistorted/{images,sparse}` (automatically accepted by [`examples/datasets/colmap.py`](../../../examples/datasets/colmap.py), which falls back from `sparse/0/` to `sparse/`).

### 2.3 3DGS Training on `dji_0492`
1. **Fast validation run (7k steps, native 1080p `data_factor=1`)** — uses `--data_factor 1` because `pycolmap.undistort_images` outputs `images/` without an `images_2/` folder (and 1080p runs comfortably on the 98 GB RTX PRO 6000 Blackwell):
   ```bash
   CUDA_VISIBLE_DEVICES=0 python examples/simple_trainer.py default \
     --data_dir data/dji_0492_undistorted \
     --data_factor 1 \
     --result_dir results/dji_0492_7k \
     --max_steps 7000 \
     --eval_steps 7000 \
     --save_steps 7000 \
     --save_ply \
     --ply_steps 7000 \
     --cache_images \
     --disable_viewer
   ```
2. **Full quality run (30k steps, `data_factor=1`, optional appearance compensation)**:
   - Train at full 1080p (`--data_factor 1 --antialiased --strategy.absgrad --save_ply --ply_steps 30000 --cache_images`).
   - If DJI auto-exposure/white-balance shifts appear across the 3-minute flight, enable `--post_processing bilateral_grid --bilateral_grid_fused` (or `--post_processing ppisp`).
3. **Interactive inspection & export**:
   - Inspect rendered orbit video (`results/dji_0492_30k/videos/`) and validation metrics (`stats/val_step29999.json`).
   - Optionally launch [`examples/simple_viewer.py`](../../../examples/simple_viewer.py) on `:8080` (`--port 8080`) for live interactive inspection and deliver the final `.ply` splat in `results/dji_0492_30k/ply/`.

---

## Phase 3: Reporting & Session Memory
- Record all Phase 1 benchmark metrics (step time, VRAM, PSNR/SSIM/LPIPS, Gaussian count) and Phase 2 SfM + training metrics into `.agents/references/notes/` and log a timestamped checkpoint in [`.agents/memory/INDEX.md`](../../memory/INDEX.md).
