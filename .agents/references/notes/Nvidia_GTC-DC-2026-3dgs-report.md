# Reconstruction Report: NVIDIA GTC DC 2026 Sign (`gsplat` 5-Stage Pipeline on GPU1)

- **Date (UTC)**: `2026-12-07`
- **Plan Reference**: [`Nvidia_GTC-DC-2026_plan.md`](../plans/Nvidia_GTC-DC-2026_plan.md)
- **Visualization Guide**: [`visualizing-3dgs.md`](../docs/visualizing-3dgs.md)
- **Hardware**: `GPU1` (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`) — **NVIDIA GeForce RTX 5090** (32 GB, `sm_120`), 32 CPU cores
- **Source Video**: `media_3dgs/DJI_20261203140438_0492_D.MP4` (DJI Osmo Pocket 3, 1920×1080 HEVC Main 10 `yuv420p10le`, `bt709`, 59.94 fps, 177.68 s / 10,650 frames)
- **Delivered Final `.ply` (Phase A Final — v2.2 Showcase Clean)**: `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` (`411.12 MiB`, `1,826,661` Gaussians after pruning `726,761` floaters/wisps from the 374-frame 100%-view masked-SfM 45k showcase bake)

---

## Stage-by-Stage Metrics & Verification

### Stage 1 — Ingestion & Sharpness/Motion-Aware Frame Extraction
- Preview audit (`data/dji_0492/preview/contact_sheet.jpg` & `tail_check.jpg`) identified a clean multi-ring 360° orbit of the **GTC26** sign and Oscar S. Straus Memorial Fountain from `t=0–166s`, followed by an 11-second street-swing/pedestrian tail after `t=166s` (`cand_0333`).
- Extracted 355 lossless BT.709→sRGB PNG candidates at 2.0 fps in `25 s` (`-map 0:v:0 -vf "fps=2,scale=in_color_matrix=bt709:in_range=tv:out_range=full" -pix_fmt rgb24`), trimmed at `t=166s` (333 candidates), and selected the 3 sharpest frames per 4-frame window (`250 / 333` frames kept, `83` blurry dropped, `0` stationary frames).
- Selected sharpness (Laplacian variance): `min=166.7`, `median=441.2`, `max=779.7`. Total PNG size: `765 MB` on `/mnt/models_fast/gsplat/data/dji_0492/images/`.

### Stage 2 — SfM & `PINHOLE` Undistortion (`pycolmap 4.2.1`, 32 CPU Cores)
- Feature extraction (`OPENCV`, `CameraMode.SINGLE`, `sift.max_num_features=8192`): `28.5 s`
- Sequential matching (`overlap=20`, `quadratic_overlap=True`): `84.2 s`
- Incremental mapping: `185.8 s` — **1 unified reconstruction**
  - **Registered images**: **`250 / 250` (100.0%)**
  - **Triangulated 3D points**: **`150,602`**
  - **Mean reprojection error**: **`0.5711 px`**
- Undistortion (`PINHOLE`, `num_threads=32`): `6.6 s` → `1892 × 1065`, `fx=1123.29, fy=1128.48, cx=946.0, cy=532.5`, normalized to `data/dji_0492_undistorted/sparse/0/` (directly compatible with both `gsplat` and `GaussianWrapping`).
- Total Stage 2 time: **`305.5 s` (~5m 06s)**.

### Stages 3 & 4 — 3DGS Training on GPU1 (NVIDIA GeForce RTX 5090, `sm_120`, `data_factor=1`)

| Run | Config | Step | Train Time | Peak VRAM | #GS | Render | PSNR (dB) | SSIM | LPIPS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 3 (`dji_0492_gpu1_7k`) | `default`, `--cache_images` | 7,000 / 7,000 | 68.6 s | 2.23 GB | 1.30M | 2.32 ms (~430 FPS) | 22.25 | 0.7361 | 0.361 |
| Stage 4 (`dji_0492_gpu1_30k`) *(mid)* | `default --antialiased --strategy.absgrad --strategy.grow_grad2d 0.0008` | 7,000 / 30,000 | 65.1 s | 1.24 GB | 0.74M | 1.78 ms (~561 FPS) | 22.06 | 0.7282 | 0.386 |
| Stage 4 (`dji_0492_gpu1_30k`) *(final)* | `default --antialiased --strategy.absgrad --strategy.grow_grad2d 0.0008 --save_ply --ply_steps 30000` | 30,000 / 30,000 | **321.4 s** | **1.48 GB** | **943,224** | **1.84 ms (~542 FPS)** | **22.90** | **0.7744** | **0.271** |

- **Qualitative Note**: Visual inspection of `val_step29999_0000.png` and `val_step29999_0015.png` confirms crisp edges on the **GTC26** sign, readable granite carvings (`MEMORY OF OSCAR S. STRAUS`), sharp fountain stonework, and clean building facades with rock-solid exposure consistency (zero post-processing required, preserving exact raw `.ply` color). The ~22.9 dB held-out PSNR reflects transient moving pedestrians/traffic in held-out street frames rather than static reconstruction error.

### Stage 5 — PLY Verification, Delivery & Storage Hygiene
- **Structural & Viewer-Path Verification (`GPU1`)**: Loaded `point_cloud_29999.ply` (`943,224` vertices, `59` float32 properties, `212.29 MiB`, `sh_degree=3`) via [`gsplat/exporter.py`](../../../gsplat/exporter.py) (`load_ply_to_splats`) + `GaussianScene.from_splats` + `rasterization` from 3 real camera poses (`results/dji_0492_gpu1_30k/ply_check/ply_render_strip.jpg`) with all finite outputs.
- **Clean Delivery**: Copied **only** `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` (`213M`, verified SHA-256 match, UID/GID `1000:1000`); all `3.3 GB` of working data, COLMAP files, checkpoints, renders, and videos remain on `/mnt/models_fast/gsplat/` (`2.5 TB` free).
- **Live Viewer Command**:
  ```bash
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  python examples/simple_viewer.py \
    --ply media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply \
    --output_dir results/dji_0492_gpu1_30k \
    --port 8080
  ```
- **Downstream `GaussianWrapping` Readiness**: `data/dji_0492_undistorted/` (`images/` + `masks/` + `sparse/0/`, 250 `PINHOLE` frames) is ready as `-s data/dji_0492_undistorted` once Stage 6's isolated container is provisioned.

---

## Phase A (v2) Upgrade: Inconsistency-Gated Distractor Masking + 40k High-Detail GPU1 Training

### Code & Infrastructure Updates
- **Persistent Fast-NVMe Caches**: Configured `/etc/profile.d/gsplat_fast_storage.sh` + [`.devcontainer/devcontainer.json`](../../../.devcontainer/devcontainer.json) to route `HF_HOME`, `TORCH_HOME`, `UV_CACHE_DIR`, `PIP_CACHE_DIR`, `XDG_CACHE_HOME`, and `TMPDIR` onto `/mnt/models_fast/gsplat/` (`2.5 TB` free) and symlink `gsplat_3dgs`/`data`/`results`.
- **Per-Image Masking & NaN-Safe Eval**: Updated [`examples/datasets/colmap.py`](../../../examples/datasets/colmap.py) (per-image `masks/` loading, `patch_size` crop alignment, 4-neighbor bilinear depth-point mask filtering, `test_every <= 0` support) and [`examples/simple_trainer.py`](../../../examples/simple_trainer.py) (RGB-only zeroing in `RGB+ED` mode, `masked_l1`, `points.shape[1] > 0` depth guard, un-blacked `eval()` renders + eroded-mask `masked_psnr` / `masked_ssim`). Verified via `lint/format-code.sh --check` and `pytest tests/test_losses.py -k "masked"`.

### Phase A.2 — Distractor Masking Audit (`104.3 s` on GPU1)
- Ensemble `maskrcnn_resnet50_fpn_v2` (`177 MiB`) + `deeplabv3_resnet101` (`233 MiB`) downloaded strictly to `/mnt/models_fast/gsplat/cache/torch` (`411 MB`; `/root/.cache/torch` unchanged at `234 MB`).
- Gated detections against our v1 checkpoint residuals + Pass 2 blurred-residual stroller catch + green `GTC26` edge protection:
  - `keep_ratio`: `min=77.97%`, `p05=87.70%`, `med=96.31%`, `max=100.00%` (`2.1 MB` total masks).
  - Masked `1,838` dynamic person blobs, `1,047` moving vehicle blobs, `203` unlabeled residual blobs (including baby stroller behind `6`), while preserving **`428` static bronze statue detections**.

### Phase A.3 — Strict Apples-to-Apples v1 vs. v2 Comparison (Same 250-Frame Split, GPU1 RTX 5090)

| Version | Config | Train Time | Peak VRAM | #GS | Render | Static `Masked_PSNR` | Static `Masked_SSIM` | Unmasked `SSIM` | Unmasked `LPIPS` | `.ply` Size |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **v1** (`dji_0492_gpu1_30k`) | 30k, unmasked, `grow_grad2d=0.0008` | 321.4 s | 1.48 GB | 943,224 | 1.84 ms (~542 FPS) | 25.256 dB | 0.7966 | 0.7744 | 0.2706 | 212.29 MiB |
| **v2** (`dji_0492_gpu1_v2_masked_40k`) | 40k, masked + `--depth_loss`, `grow_grad2d=0.00055`, `refine_stop=20k`, `reset=4k` | 725.8 s | 2.71 GB | **1,731,167** | 2.85 ms (~350 FPS) | **25.506 dB** (`+0.250`) | **0.8120** (`+0.0154`) | **0.7876** (`+0.0132`) | **0.2354** (`-13%`) | 389.63 MiB |

- **Visual Confirmation**: Side-by-side raw `.ply` comparison (`results/dji_0492_gpu1_v2_masked_40k/ply_check/v1_vs_v2_ply_compare.jpg`) confirms complete removal of the two prominent foreground walking pedestrians next to `GTC26`, sharper `MEMORY OF OSCAR S. STRAUS` granite engravings and fountain stonework, and full preservation of the background bronze statues.
- **Delivered**: Updated `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` (`389.63 MiB`, UID/GID `1000:1000`, verified SHA-256 match).

---

## Phase A v2.1 Upgrade: SAM 2.1 Video-Tracked Masking + Static 3D-Anchor Whitelist + Frozen-Gold A/B

### Architecture & Isolated Tooling
- Built an isolated `sam2` venv at `/mnt/models_fast/gsplat/tools/sam2/.venv` (leaving `/opt/venv` untouched) running `facebook/sam2.1-hiera-large` (`0.98 GiB` VRAM on RTX 5090, `torch 2.9.1+cu128` native SDPA).
- Ran 5 overlapping 55-frame bidirectional video propagation chunks (`90` tracks total, `186.2 s`) seeded by v2-residual-gated Mask R-CNN + unlabeled high-residual blobs, protected by a **COLMAP Static 3D-Anchor Whitelist** (`track_length >= 6`, eliminating `frame_0161` bronze-statue & fountain-rim false positives), plus adjacent cast-shadow and camera-operator shadow luminance-drop catch (`data/dji_0492_undistorted/masks_v21_sam2/`, visual audit in `mask_check_v21_sam2.jpg`).
- Froze the 32 held-out val masks into `data/dji_0492_undistorted/masks_gold_val/` for strict unbiased A/B scoring across all four `.ply` models.

### Strict Frozen-Gold-Mask A/B Table (All 4 Models Scored on Identical `masks_gold_val/`)

| Model | GPU / Config | Train Time | Peak VRAM | #GS | Render | Gold PSNR | Gold SSIM | Gold LPIPS | Raw LPIPS | `.ply` Size |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **v1** (`dji_0492_gpu1_30k`) | GPU1, 30k unmasked, `grow=8e-4` | 321.4 s | 1.48 GB | 943,224 | 1.84 ms (~542 FPS) | 24.272 dB | 0.7960 | 0.2243 | 0.2706 | 212.3 MiB |
| **v2** (`dji_0492_gpu1_v2_masked_40k`) | GPU1, 40k MRCNN, `grow=5.5e-4` | 725.8 s | 2.71 GB | 1,731,167 | 2.85 ms (~350 FPS) | 25.037 dB | 0.8125 | 0.1903 | 0.2354 | 389.6 MiB |
| **v2.1** (`dji_0492_gpu1_v21_sam2_40k`) | GPU1, 40k SAM 2.1, `grow=5.5e-4` | 730.1 s | 2.72 GB | 1,744,000 | 2.86 ms (~350 FPS) | **25.671 dB** | 0.8187 | 0.1836 | 0.2335 | 392.5 MiB |
| **v2.1-HD** (`dji_0492_gpu0_v21_sam2_hd_40k`) | GPU0, 40k SAM 2.1, `grow=4.0e-4` | 794.1 s | 4.22 GB | **2,753,879** | 4.48 ms (~223 FPS) | 25.592 dB | **0.8240** | **0.1675** | **0.2162** | 619.8 MiB |

- **4-Zone Zoomed Crop Evidence (`results/dji_0492_ab_audit/ab_4zone_crops.jpg`)**:
  - **Right of `6` (`val_0000`) & Fountain foreground (`val_0015`)**: Both faint residual ghosts from v2 vanished **100%** in v2.1 & v2.1-HD, revealing crisp fountain stonework and underwater pebbles.
  - **Granite text (`ORY OF OSC`) & Bronze statue**: `v2.1-HD` matches GT micro-sharpness on carved text and preserves the dark bronze sculptures cleanly.
- **Delivered Champion**: Copied `v2.1-HD` (`619.77 MiB`) to `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` (verified SHA-256 match, UID/GID `1000:1000`).

---

## Phase A.4 & A.5 Completion: Dense Masked SfM (374 Frames) + 100%-View 45k Showcase Bake + Floater Pruning

- **Phase A.5.1 — Dense Pre-Masked SfM (`527.7 s`, 32 CPU cores)**:
  - Extracted 3.0 fps lossless BT.709→sRGB PNGs across `0–166s` (`498` candidates → `374` sharpest frames), generated pre-SfM dynamic masks (`<image_name>.png`, `255=keep, 0=ignore`), and ran `pycolmap 4.2.1` with `ImageReaderOptions.mask_path` (`Mask: Yes`).
  - **Result**: **`374 / 374` registered (100%)**, **`260,450` pure-static 3D points** (+73% vs. 250-frame unmasked SfM), mean reprojection error tightened to **`0.5410 px`**, undistorted to `PINHOLE` `1893×1065` in `data/dji_0492_dense_undistorted/sparse/0/`.
- **Phase A.5.2 — Consensus-Gated SAM 2.1 Dense Masks**:
  - Generated 126 bidirectional SAM 2.1 tracks across 7 overlapping chunks, then consensus-gated against a 4k warm-up render (`rejected_sign=373` drifted sign masks, `rejected_static=109`), preserving 100% of `GTC26` and bronze statues while masking pedestrians, stroller, and operator shadow (`med keep=94.4%`, visual audit in `data/dji_0492_dense_undistorted/mask_check_dense_clean.jpg`).
- **Phase A.5.3 — 100%-View 45k HD Showcase Bake (`GPU1`, RTX 5090)**:
  - Trained on **all 374 views** (`--test_every 0 --eval_steps -1`) with `--antialiased --strategy.absgrad --strategy.revised_opacity --strategy.grow_grad2d 0.00040 --strategy.prune_opa 0.01 --strategy.refine_scale2d_stop_iter 4000 --strategy.refine_stop_iter 22000 --strategy.reset_every 4000 --strategy.pause_refine_after_reset 380 --depth_loss`.
  - **Stats**: `909.6 s` (~15m 10s), **`4.26 GB`** peak VRAM, `2,553,422` raw Gaussians (`575 MiB`).
- **Phase A.4 — Post-Export Floater & Wisp Pruning + Novel Orbit Audit**:
  - Pruned **`726,761` floaters/wisps** (`550,720` low-opacity `< 0.035`, `255,552` translucent needles, `15,704` near-lens ghosts, `1,173` mid-air giants, `27,248` far-space outliers) → **`point_cloud_44999_clean.ply` (`1,826,661` GS, `411.1 MiB`)** plus an optional turntable **`point_cloud_44999_hero_crop.ply` (`1,258,151` GS, `283.2 MiB`)**.
  - **Novel Free-Camera Orbit Diagnostic (`results/dji_0492_gpu1_showcase_45k/ply_check/novel_orbit_compare.jpg`)**:
    - Real views and elevated center views of the **GTC26** sign and Oscar Straus Fountain are crisp and ghost-free.
    - Outer-perimeter 35° elevated pullback views still exhibit unobserved-angle ground streaks and an off-orbit sky cloud — the exact physical limit of eye-level-only supervision, motivating **Phase B (`Difix3D+` Render→Repair→Retrain on elevated novel views)** and **Phase C (USGS DC LiDAR ground/roof geometric anchoring)** next.
  - **Delivered**: Copied `point_cloud_44999_clean.ply` (`411.1 MiB`) to `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` with verified SHA-256 match and UID/GID `1000:1000`.
