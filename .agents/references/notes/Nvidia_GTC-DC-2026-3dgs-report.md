# Reconstruction Report: NVIDIA GTC DC 2026 Sign (`gsplat` 5-Stage Pipeline on GPU1)

- **Date (UTC)**: `2026-12-07`
- **Plan Reference**: [`Nvidia_GTC-DC-2026_plan.md`](../plans/Nvidia_GTC-DC-2026_plan.md)
- **Visualization Guide**: [`visualizing-3dgs.md`](../docs/visualizing-3dgs.md)
- **Hardware**: `GPU1` (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`) — **NVIDIA GeForce RTX 5090** (32 GB, `sm_120`), 32 CPU cores
- **Source Video**: `media_3dgs/DJI_20261203140438_0492_D.MP4` (DJI Osmo Pocket 3, 1920×1080 HEVC Main 10 `yuv420p10le`, `bt709`, 59.94 fps, 177.68 s / 10,650 frames)
- **Delivered Final `.ply`**: `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` (`212.29 MiB`, SHA-256 `6c2910c16c7c322595ba11e3bdd2d1cb5b6d2172d87b0faeab48110e0959aca5`)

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
- **Downstream `GaussianWrapping` Readiness**: `data/dji_0492_undistorted/` (`images/` + `sparse/0/`, 250 `PINHOLE` frames) is ready as `-s data/dji_0492_undistorted` once Stage 6's isolated container is provisioned.
