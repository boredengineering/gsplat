# Reconstruction Report: NVIDIA GTC DC 2026 Sign (`gsplat` 5-Stage Pipeline on GPU1)

- **Date (UTC)**: `2026-12-07`
- **Plan Reference**: [`Nvidia_GTC-DC-2026_plan.md`](../plans/Nvidia_GTC-DC-2026_plan.md)
- **Visualization Guide**: [`visualizing-3dgs.md`](../docs/visualizing-3dgs.md)
- **Hardware**: `GPU1` (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`) — **NVIDIA GeForce RTX 5090** (32 GB, `sm_120`), 32 CPU cores
- **Source Video**: `media_3dgs/DJI_20261203140438_0492_D.MP4` (DJI Osmo Pocket 3, 1920×1080 HEVC Main 10 `yuv420p10le`, `bt709`, 59.94 fps, 177.68 s / 10,650 frames)
- **Delivered Final `.ply` (Phase E.5 / Phase C+ — NVIDIA `fVDB` Hilbert-Ordered & Chronologically Cleaned Champion)**: `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` (`464 MiB`, `2,061,173` Gaussians, SHA-256 `dbdc31a5089f8ead01b51f81371aa2333269bdf84b16a259b6db9eb6645b998d`, **`28.035 dB`** pure-static PSNR / **`0.8971`** SSIM, **`56.01 cm`** held-out 10% LiDAR MAE `-2.75 cm`, **`594.4 FPS`** `fVDB` / `515.8 FPS` `gsplat` @ `1893×1065`, **`80.42 dB`** Metric ENU SH-rotation identity)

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

---

## Phase B Upgrade: `Difix3D+` Render → Repair → Retrain (Novel-View World-Model Distillation on GPU1)

### B.0 Isolated Blackwell `cu128` Inference Environment
- Cloned `nv-tlabs/Difix3D` to `/mnt/models_fast/gsplat/tools/Difix3D` and provisioned a fully standalone `cu128` venv (`/mnt/models_fast/gsplat/tools/Difix3D/.venv`) pinned to `torch==2.9.1+cu128`, `torchvision==0.24.1+cu128`, `diffusers==0.25.1`, `huggingface-hub==0.25.1`, `transformers==4.38.0`, `peft==0.9.0`, `accelerate==0.34.2`, `numpy==1.26.4` using native PyTorch 2.9 SDPA (no `xformers` build, leaving `/opt/venv` completely untouched).
- Loaded the cached local snapshot of `nvidia/difix_ref` (`bfloat16`) on GPU1 (RTX 5090): **`5.79 GiB` peak VRAM**, **`11.53 img/s`** at native `1024×576` (`num_inference_steps=1`, `timesteps=[199]`, `guidance_scale=0.0`, prompt `"remove degradation"`).

### B.1–B.3 Two-Round Iterative Distillation (`GPU1`, RTX 5090)
- **Novel-View Camera Rig**: Generated **96 targeted elevated & pullback novel views** at native `1024×576` (3 rings: 36 medium orbits, 36 35° bird's-eye views, 24 wide side/back pullbacks) with exact scaled intrinsics `K_novel` from `data/dji_0492_dense_undistorted/sparse/0/`, each paired with its nearest clean real training frame (`>= 90%` static mask keep).
- **Round 1 Repair & Distillation**:
  - Repaired all 96 Phase A renders in `45.7 s` (`5.79 GiB` VRAM); visual audit (`results/dji_0492_phase_b_difix/round1/difix_repair_audit.jpg`) confirmed clean granite-paver restoration over ragged outer-perimeter ground streaks with zero text hallucination on `GTC26` or `MEMORY OF OSCAR S. STRAUS`.
  - Distilled for **8,000 steps** inside this repo's `/opt/venv` `gsplat` (70% real masked `1893×1065` @ `1.0` + 30% Difix `1024×576` @ `0.30`, `densify_stop=5000`, `reset_every=100000`, `packed=False`) in **`155.4 s`**, **`3.04 GB`** peak VRAM (`real_loss 0.0516 → 0.0423`, `novel_loss 0.0297 → 0.0249`) → `results/dji_0492_phase_b_difix/round1/distilled_r1.ply` (`1,988,285` GS, `446.8 MiB`).
- **Round 2 Polish**:
  - Re-rendered all 96 novel views from Round 1, ran Round 2 `Difix3D+` repair (`46.0 s`), and fine-tuned for **6,000 steps** with frozen densification (75% real @ `1.0` + 25% Difix @ `0.25`) in **`107.3 s`**, **`2.44 GB`** peak VRAM (`real_loss 0.0434 → 0.0408`, `novel_loss 0.0183 → 0.0171`) → `results/dji_0492_phase_b_difix/round2/distilled_r2_raw.ply` (`1,985,289` GS, `446.8 MiB`).

### B.4 Post-Distillation Pruning, Metric Comparison & Visual Verification
- Pruned `85,736` residual low-opacity/outlier splats (`95.7%` retained) → `results/dji_0492_phase_b_difix/round2/distilled_r2_clean.ply` (`1,899,553` GS, `sh_degree=3`, all finite, **`427.53 MiB`**).

| Model | #GS | `.ply` Size | Real-32 Masked PSNR | Real-32 Masked SSIM | Visual Audit |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Phase A Clean** (`point_cloud_44999_clean.ply`) | 1,826,661 | 411.12 MiB | 25.640 dB | 0.8696 | Crisp sign & fountain; ragged outer-plaza streaks at 35° bird's-eye & wide pullback |
| **Phase B `Difix3D+`** (`distilled_r2_clean.ply`) | **1,899,553** | **427.53 MiB** | **27.899 dB** (`+2.259 dB`) | **0.8754** (`+0.0058`) | Smooth granite pavers at 35° bird's-eye & cleaner side pullback; zero `GTC26` / carved-text distortion |

- **Visual Audits Inspected**:
  - `results/dji_0492_phase_b_difix/phase_a_vs_b_orbit.jpg` — Dramatic cleanup of ragged black perimeter ground streaks into continuous granite pavers in 35° elevated bird's-eye and wide side-pullback views (one minor off-cone white sky-patch blob remains at the extreme far-right edge of the wide pullback, a candidate for Phase C LiDAR/bounding geometry).
  - `results/dji_0492_phase_b_difix/phase_a_vs_b_text_check.jpg` — 100% crisp `GTC26` green lettering and carved `MEMORY OF OSCAR S. STRAUS` inscription with zero diffusion text distortion and visibly cleaner granite step edges.
- **Delivered Final `.ply`**: Copied `distilled_r2_clean.ply` (`427.53 MiB`, `448,295,986` bytes) to `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply`, verified exact SHA-256 (`b1d7b0100b7c311dccea8595f580cf50f04f2e0bec8395cc67ef40a395e925d1`), UID/GID `1000:1000`, and clean `media_3dgs/` directory containing only the original `.LRF`, `.MP4`, and `Nvidia_GTC-DC-2026_sign_3dgs.ply`.

---

## Phase C Upgrade: Multi-Source GEOINT Fusion (`2024 QL1 LiDAR` + Shadow-Free/Car-Free `8 cm DC Ortho` + `MoGe v1` / `DA-V2-Metric` + Native `gsplat` `camera_model="ortho"`)

See the full visually validated plan and embedded audit gallery in [`Nvidia_GTC-DC-2026_phase_c_geoint_plan.md`](../plans/Nvidia_GTC-DC-2026_phase_c_geoint_plan.md).

### C.0–C.2 Data Co-Registration, Survey-Grade `Sim(3)+ICP`, & Dense 2026 Foundation Priors
- **Isolated Tooling**: Built CPU geospatial venv (`gsplat_3dgs/tools/geoint/.venv`: `laspy[lazrs]`, `pyproj`, `rasterio`, `shapely`, `open3d`) and GPU `cu128` `MoGe v1` + `DA-V2-Metric` venv (`gsplat_3dgs/tools/moge/.venv`); `/opt/venv` remained 100% untouched.
- **Full 360° 2024 QL1 LiDAR + Multi-Epoch Clean 8 cm Orthophoto**: Merged DC OCTO raw LAS tiles `2016.las` + `2015.las` (`645,916` pts in 120 m radius @ `14.28 pts/m²`, `1.00 cm` vertical agreement with 2015 USGS 3DEP LiDAR). Visual audit caught deep building shadows & curb construction in `Ortho_2025`, so we synthesized `straus_ortho_clean_8cm.tif` from shadow-free `Ortho_2023 + Ortho_2019` (plaza) and 3-epoch `2019/2021/2023` median on `Planimetrics_2023` roads (100% car-free 14th St NW).
- **Survey-Grade `Sim(3)+ICP` Lock (`C.1`)**: Landmark-locked via `GTC26` (west rim) → Ronald Reagan Building western entrance archway (`14.88 m` east) + balanced walls/fountain/ground multi-scale ICP: `scale = 8.71461 m/unit`, **`8.32 cm` Point-to-Plane RMSE (`3.48 cm` median)**, 3D DBSCAN isolated `GTC26` (`18,541` splats) cleanly separated from the two green Reagan Building archway banners, and stratified 90%/10% static LiDAR split (`225,809` train / `25,089` held-out eval).
- **Dense 2026 Priors (`C.2`, `49.9 s`, `4.34 GB` VRAM on GPU1)**: Generated `MoGe v1` point-map-derived camera normals (verified world-frame polarity `median dot = 0.8165`), LiDAR-calibrated `DA-V2-Metric` depth, and building-protected sky masks across all 374 frames.

### C.3A / C.3B Staged-Ablation Refinement (`GPU1`, RTX 5090, `rasterize_mode="antialiased"`)

| Stage | #GS | `.ply` Size | Real-32 Masked PSNR | Real-32 Masked SSIM | 10% Held-Out LiDAR MAE / RMSE | Key Gain |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Phase B (`Difix3D+`)** | 1,899,553 | 427.53 MiB | 27.858 dB | 0.8869 | 57.44 cm / 78.44 cm | Ground-only + Difix; black voids on 14th St NW & roof |
| **Stage C.3A (Hero GEOINT, 4k steps)** | 1,899,553 | 427.53 MiB | **28.175 dB** (`+0.317`) | **0.8895** | **57.08 cm / 77.73 cm** | `-23%` normal error (`0.331 → 0.255`), tighter hero surface geometry |
| **Stage C.3B (Aerial-Ground Fusion, 4k steps)** | **1,987,582** | **447.34 MiB** | **28.139 dB** (`+0.281`) | **0.8893** | 58.76 cm / 79.41 cm | Fuses `93,648` unobserved 2024 QL1 context splats + affine-matched 8 cm ortho via native `camera_model="ortho"` (`o_rgb -73%`, `o_dsm -45%` to `3.67 cm`) |

### C.4 / C.5 Verification, Delivery & Geospatial Standards Export
- **Dual-Rasterizer Check**: Classic EWA (`simple_viewer.py`) vs. 3DGUT (`with_ut=True, with_eval3d=True`) — all finite (`mean_abs_diff = 0.0102`).
- **Metric ENU `.ply` & Exact SH-Rotation Gate**: Exported `results/dji_0492_phase_c_geoint/export/straus_gtc26_metric_enu.ply` (`447.34 MiB`, exact meters, Z-up) with fp64 Condon-Shortley `l=1..3` SH band rotation (`ortho_err <= 1.08e-7`), passing the render identity gate at **`76.94 dB` PSNR** (`> 60 dB`).
- **Geospatial Standards & Dec 2026 GeoTIFFs**: Verified NOAA `GEOID18` undulation `N = -32.0842 m` (`H_NAVD88 = 3.4864 m` → `h_ellip = -28.5982 m`), exported `geoint_transform_full.json`, `tileset.json` (OGC 3D Tiles 1.1 `KHR_gaussian_splatting`), `openusd_nurec_spec.json` (Omniverse `py3dgsPlyToUsd.py`), and fresh `EPSG:26985` 8 cm December 2026 GeoTIFFs (`straus_dec2026_3dgs_ortho_8cm.tif` & `straus_dec2026_3dgs_dsm_8cm.tif`).
- **Delivered Final `.ply`**: Copied `c3b_aerial_geoint.ply` (`447.34 MiB`, `469,070,830` bytes) to `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply`, verified exact SHA-256 (`1a4acaacef4336f5169355467556ad3cb7a7be5a984bd7f383e41417f9767854`), UID/GID `1000:1000`, and clean `media_3dgs/` directory containing only `.LRF`, `.MP4`, and `Nvidia_GTC-DC-2026_sign_3dgs.ply`.

---

## Phase D: Full-Stack Validation (Stage 0), 10-Year Chronological Truth (Stage 1), 2DGS Surfel + TSDF Mesh (`D.1`) & `GaussianWrapping` Pack (`D.2`)

See the full execution results and embedded audit gallery in [`Nvidia_GTC-DC-2026_phase_d_validation_chronology_and_mesh_plan.md`](../plans/Nvidia_GTC-DC-2026_phase_d_validation_chronology_and_mesh_plan.md), and the synthesized empirical takeaways on chronological change-over-time ground truth and 3DGS vs. 2DGS trade-offs in [`chronological-geoint-and-3dgs-vs-2dgs-findings.md`](chronological-geoint-and-3dgs-vs-2dgs-findings.md).

- **Stage 0 (Full-Stack Validation — `PASS`)**: Renamed rejected ablation `c3b_final_champion.ply` → `c3b_sky_pruned_ablation_rejected.ply`; verified `V0.1–V0.5` (`245.1 FPS` @ `1893×1065`, `1.26 GB` VRAM, `28.139 dB` / `0.8893` SSIM, `tests/test_2dgs.py` `18/18` PASS, `tests/test_losses.py` 100% PASS, port-policy + `black` lint PASS). Logged deferred visual spots (`D1` sky plume, `D2` 14th St traffic streaks, `D3` behind-fountain paver smear) in `results/dji_0492_phase_c_geoint/stage0_defect_ledger.md` and `media/stage0_inspection_spot_audit.jpg`.
- **Stage 1 (10-Year Chronological Multi-Epoch Static Truth, `2015–2024`)**: Downloaded and fused 5 DC LiDAR epochs (`2015, 2018, 2020, 2022, 2024`, tiles `2015 + 2016`) into **`212,654` pure permanent architectural points** (`>= 4/5` epochs, `straus_permanent_static_10yr_enu.npz`). Phase C Dec 2026 3DGS achieved **`92.91%` completeness within `<= 50 cm` (`13.07 cm` median)** against 10-year static architecture (`media/stage1_chronological_diff_audit.jpg`).
- **Phase D.1 (2DGS Code Remediation, 30k Surfel Model & 2.5 cm Metric ENU TSDF Mesh)**:
  - Closed all 14 audited gaps (`G1–G11`, `V1–V3`) + 2 newly caught upstream `gsplat` bugs (`gsplat/cuda/_wrapper.py` `.contiguous()` in 2DGS projection backward; `normals_from_depth.detach()` zero-NaN fix) across `examples/simple_trainer_2dgs.py`, `examples/simple_viewer_2dgs.py`, `examples/gsplat_viewer_2dgs.py`, and `gsplat/cuda/_wrapper.py` (`lint/format-code.sh --check` PASS, `tests/test_2dgs.py` `18/18` PASS).
  - Trained 30k 2DGS on `data/dji_0492_dense_undistorted` (`test_every=8`, GPU1, `12m 58s`, `2.75 GB` VRAM, **`1,448,751` surfels**, held-out **`Masked_PSNR = 25.720 dB`, `Masked_SSIM = 0.8295`, `LPIPS = 0.262`**, `0.0057 s/img`) with razor-sharp surfel normals (`media/phase_d1_2dgs_normals_hero.jpg`) and verified 4-mode `simple_viewer_2dgs.py` rendering.
  - Extracted a **2.5 cm Metric ENU TSDF triangle mesh** (`1,159,305` vertices, **`2,103,032` triangles**, `86.5 MB` `.ply` + `.obj`) via `open3d 0.20.0` `o3d.t.geometry.VoxelBlockGrid` (`180` opaque `alpha >= 0.85` 2DGS median-depth views, `weight_threshold = 5.0`), achieving **`18.15 cm` median** (`11.66 cm` p25) mesh-to-10yr-permanent-truth in the 14 m hero plaza (**`9.94 cm` median** 10yr-truth-to-mesh, `67,256` vertices on `GTC26`; `media/phase_d1_2dgs_tsdf_audit.jpg`).
- **Phase D.2 (`GaussianWrapping` Blackwell `cu128` Host Sibling Container Pack)**: Authored `gsplat_3dgs/tools/GaussianWrapping/Dockerfile.blackwell_cu128` and executable `host_build_and_smoke.sh` for host-shell execution (since Docker daemon is outside this devcontainer).
- **Phase E Complete (SimReady OpenUSD `26.11` 3-Venv MVP for Robotics & HDR Relighting)**: Executed end-to-end per the 3/3-PASS audited v3 plan ([`Nvidia_GTC-DC-2026_phase_e_simready_openusd_plan.md`](../plans/Nvidia_GTC-DC-2026_phase_e_simready_openusd_plan.md)):
  - **E.0 OSINT**: Curated `26` ground/archival views (`19` RGB + `7` HABS `DC-860` B&W, `32` false positives purged), `15` DC GIS layers (`18` street lights, `10` UFA street trees, curbs/roads), and 5-epoch car-free `8 cm` DC ortho (`2015` rush-hour dropped).
  - **E.1A Voxels & Signed ESDF**: `180` full-res `1893×1065` `float32` ENU depths (`3.5 s`), hole-free `2.0 cm` Zone B+C (`4.98M` raw tris) + `1.0 cm` `GTC26` (`968k` tris) + `10 cm` upper Reagan shell (`Z=10–42.7 m`) + car-free roadway fill (**`99.7%` hero 14 m completeness within `25 cm`, `Perm→Mesh = 6.34 cm` median**), plus true signed `5 cm` 3D ESDF (`straus_esdf_5cm.npz`, `[-1.39, +8.95] m`) and `50k`-tri static PhysX proxy.
  - **E.1B Multi-View 3D Foundation Statues (`GPU0` 96 GB)**: `VGGT-1B` (`9.3 s`, `0.25–0.34 m` anchor accuracy) + shape-only cardinal `Hunyuan3D-2mv` (`12.7 s`/statue, `75k` watertight tris each for *Justice* & *Reason*) with `nvdiffrast` silhouette pose lock (`W13 IoU = 0.854`, `W15 = 0.896`, `W09 = 0.834`).
  - **E.2 Inverse PBR & 4-HDR Relighting**: `391,998` UV tris across 6 semantic materials (`padding=16`, `3×` carved-text boost, hemisphere AO), ungated `Marigold-IID`/`Normals` + `1,500`-step pure-CUDA `nvdiffrast` 3-cohort GGX/IBL optimization (`solved_dc_dec2026.exr` via `OpenEXR 3.5.5`, `4K`/`2K` textures, held-out `Masked_PSNR = 20.32 dB`, `SSIM = 0.538`, verified under Overcast / Midday Sun / Golden Hour / Night + Robot Headlight).
  - **E.3 Hybrid OpenUSD `26.11` & Visualization**: Assembled `results/dji_0492_phase_e_simready/usd/straus_memorial_simready.usdc` (**`0` core `pxr.UsdValidation` errors**, `0` warnings, `purpose="guide"` static PhysX colliders with zero `RigidBodyAPI`, `DomeLight_1` `poleAxis="Z"`, dual `UsdPreviewSurface` + raw `UsdShade` MaterialX `OpenPBR`, `ClassB_GTC26` & `LightingPreset` VariantSets, `400k` ESDF+`RaycastingScene`-culled far-field `ParticleField3DGaussianSplat` with linear-RGB night SH), exported **`17.41 MiB`** `viser` preview `.glb` + [`examples/simready_viewer.py`](../../../examples/simready_viewer.py), verified `gsplat` `3DGUT` fisheye (`RGB-Ed`), and authored host Isaac Sim runbook `gsplat_3dgs/tools/simready/host_launch_isaac_sim_audit.sh`.
- **Phase E Visual Post-Mortem (`E.2-v2` Parked) & Phase E.5 (Option B: Phase C+ Chronological 3DGS + NVIDIA `fVDB` + Zero-Error Hybrid OpenUSD `26.11`)**:
  - **Forensic Mesh Autopsy**: Live `viser` inspection exposed 5 root causes of the MVP PBR mesh visual regression (bumpy TSDF → `xatlas` confetti UVs, scratch-Adam noise + `0.50` unhit grey patches, missing `.glb` `TANGENT` attribute, and stock `viser` city HDR skybox), fully documented in [`phase-e-mesh-pbr-visual-postmortem.md`](phase-e-mesh-pbr-visual-postmortem.md) (`media/phase_e_forensic_uv_postmortem.jpg`); clean planar-UV + direct multi-view projection `E.2-v2` rebuild parked.
  - **NVIDIA `fVDB 0.5.1+pt211.cu128` on Blackwell (`sm_120`)**: Installed prebuilt CloudFront wheels into isolated `gsplat_3dgs/tools/fvdb/.venv` (`torch==2.11.0+cu128`, `/opt/venv` untouched). Benchmarked GPU NanoVDB **`1.5 cm` sparse TSDF** over all `180` full-res `1893×1065` frames in **`3.17 s`** (`136.2M` clean voxels, `93.8 MB` `.nvdb`, **`18.44M` GPU Marching Cubes tris in `0.13 s`**), `201 ms` 10-year static volumetric envelope queries, and `208.5 ms` GPU NanoVDB Hilbert curve ordering (`fvdb.GaussianSplat3d` `1893×1065` FPS **`555.5 → 594.4 FPS` / `1.68 ms`** on RTX 5090!).
  - **Phase C+ Chronological 3DGS Upgrade (`media/phase_c_plus_chronological_cleanup_audit.jpg`)**: Surgically pruned `27,454` (`1.38%`) transient/defect splats (strictly protecting `587,926` curved Reagan Building splats via `buildings_2023.geojson + 2.5 m` and locking `136,117` `Class B` `GTC26` splats): eliminated `D1` bird's-eye white sky plume (with position-locked distant sky-layer healing), `D2` 14th St NW parked black tour bus & car streaks (replaced by `97,725` crisp car-free 5-epoch `8 cm` DC ortho road disks via `camera_model="ortho"`), `D3` behind-fountain paver smears, and a stationary Frame 24 pedestrian at `(-4.75, -5.99)`. Improved held-out 10% LiDAR MAE **`58.76 → 56.01 cm` (`-2.75 cm`)**, maintained **`28.035 dB` pure-static PSNR / `0.8971` SSIM**, achieved **`80.42 dB`** Metric ENU SH-rotation identity, and promoted the Hilbert-ordered PLY to `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` (`464 MiB`, SHA-256 `dbdc31a5...`).
  - **Zero-Error Hybrid OpenUSD `26.11` & Clean `viser` Viewer**: Assembled `results/dji_0492_phase_c_plus/usd/straus_memorial_hybrid_3dgs_physx.usdc` pairing all `2,061,173` Hilbert-ordered `sh_degree=3` splats (with `ClassB_GTC26` VariantSet) + invisible Phase E.1A `50k`-tri static PhysX collider (`purpose="guide"`, zero `RigidBodyAPI`) → **`0` errors, `0` warnings, `0` total items** across all `30` `pxr.UsdValidation` validators; verified `gsplat` `3DGUT` fisheye `RGB+ED` (`depth_med = 10.94 m`, finite); upgraded [`examples/simready_viewer.py`](../../../examples/simready_viewer.py) to default to photorealistic Phase C+ 3DGS (`background=False`) + toggleable `5 cm` ESDF contours and static PhysX collider wireframe.
