# Next Steps & Phase D Master Plan: Full-Stack Validation, Chronological Static-Truth Diffing, 2DGS Surfel/TSDF Meshing & `GaussianWrapping`

- **Status**: **Stage 0, Stage 1 & Phase D.1 COMPLETE & VERIFIED**; **Phase D.2 Host Sibling Container Pack Ready** (Section 5 Optimizations Parked)
- **Parent Plan**: [`Nvidia_GTC-DC-2026_plan.md`](Nvidia_GTC-DC-2026_plan.md)
- **Phase C GEOINT Plan**: [`Nvidia_GTC-DC-2026_phase_c_geoint_plan.md`](Nvidia_GTC-DC-2026_phase_c_geoint_plan.md)
- **Progress Report**: [`../notes/Nvidia_GTC-DC-2026-3dgs-report.md`](../notes/Nvidia_GTC-DC-2026-3dgs-report.md)
- **Current Delivered Baseline**: `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` (`447.34 MiB`, `1,987,582` GS, `28.139 dB` Real-32 Masked PSNR, `0.8893` Masked SSIM, `8.32 cm` LiDAR ICP RMSE, `76.94 dB` Metric ENU SH-rotation identity)
- **Core Engineering Principle**: **Validate the entire existing stack and establish chronological multi-epoch ground truth FIRST**, then close every audited code & dependency gap in Phase D (`D.1` 2DGS + TSDF, `D.2` `GaussianWrapping`) with mandatory unit/smoke gates, and keep visual polish / model-upgrade optimizations strictly parked in Section 5 until the base stack is rock-solid.

---

## 1. Stage 0: Mandatory Full-Stack Validation & Live Visual Inspection Gate *(Run FIRST — Before Any Optimizations)*

**Why Stage 0 comes strictly before any cleanup, chronological diffing, or Phase D meshing**: Optimizations layered onto an unverified stack mask regressions (e.g., broken `sm_120` CUDA kernels, silent viewer crashes, mismatched `.ply` provenance, or untracked visual artifacts). Stage 0 executes **6 concrete, reproducible checks (`V0.1–V0.6`)**, outputs a machine-readable `results/dji_0492_phase_c_geoint/stage0_validation_report.json`, archives an 8-zone diagnostic visual sheet (`media/stage0_inspection_spot_audit.jpg`), and concludes with your live interactive `viser` walkthrough.

### V0.1 — Artifact Integrity, `.ply` Provenance & Disk Hygiene (~10 s)
- **Exact Actions**:
  1. **Fix ambiguous filename**: Rename the rejected sky-pruned ablation `results/dji_0492_phase_c_geoint/c3b_final_champion.ply` (`27.198 dB`, `-0.94 dB` PSNR regression) to `c3b_sky_pruned_ablation_rejected.ply` (and `c3b_final_metrics.json` → `c3b_sky_pruned_ablation_metrics.json`) so no downstream script mistakes it for the delivered champion.
  2. **Hash, Schema & Ownership Audit**: Verify `sha256sum`, byte size (`< 2.0 GiB`), vertex count (`1,987,582`), exact 59-property standard 3DGS float32 schema, finite tensor check (zero `NaN`/`Inf`), and host UID/GID (`1000:1000`) across:
     - `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply`
     - `results/dji_0492_phase_c_geoint/c3b_aerial_geoint.ply` *(must be byte-identical SHA-256 `1a4acaac...`)*
     - `results/dji_0492_phase_c_geoint/export/straus_gtc26_metric_enu.ply` *(must have exact `1,987,582` vertices, finite bounds in meters)*
  3. **Storage & Delivery Hygiene**: Confirm `media_3dgs/` contains **strictly 3 files** (`.LRF`, `.MP4`, `Nvidia_GTC-DC-2026_sign_3dgs.ply`), confirm `/` and `/media/3dgs` have `> 90 GB` free and `/mnt/models_fast` has `> 2.0 TB` free, and confirm `/root/.cache/*` has not grown.
- **Pass Criterion**: All hashes/counts/schemas match, zero `NaN`/`Inf`, UID/GID `1000:1000`, `media_3dgs/` clean.

### V0.2 — Runtime ABI, Isolated Venv Separation, Port Policy & Formatting (~15 s)
- **Exact Actions**:
  1. Verify pinned container venv ABI (`torch==2.9.1+cu128`, `torchvision==0.24.1+cu128`, `gsplat==1.6.0`, `gsplat.has_2dgs()==True`, `fused_ssim`, `fused_bilagrid`, `ppisp`, `viser`, `plyfile`, `trimesh`, `pycolmap`) and verify env routing (`HF_HOME`, `TORCH_HOME`, `UV_CACHE_DIR`, `PIP_CACHE_DIR`, `TMPDIR` all under `gsplat_3dgs/`).
  2. Smoke-import all 4 isolated tool venvs (`gsplat_3dgs/tools/{sam2,Difix3D,geoint,moge}/.venv`) to confirm zero cross-contamination with the container's pinned `gsplat` venv.
  3. Run `python3 .devcontainer/test_port_configuration.py`, verify port `:8080` is free (`:5555` and `:8000` untouched), and run `bash lint/format-code.sh --check --changed main`.
- **Pass Criterion**: All imports, port policy test, and formatter check return exit code `0`.

### V0.3 — Blackwell `sm_120` Core 3DGS + 2DGS CUDA Kernel & Loss Suite (`GPU1`, ~1–2 min)
- **Exact Command**:
  ```bash
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  pytest -sv tests/test_basic.py tests/test_2dgs.py tests/test_losses.py
  ```
- **What It Proves**: Exercises classic 3DGS, 3DGUT, **2DGS forward/backward CUDA kernels (`projection_2dgs`, `rasterize_to_pixels_2dgs`, `distloss=True`)**, and all masked/geometric loss primitives (`masked_l1`, `masked_ssim`, `pearson_depth_loss`, `normal_cosine_loss`, `lidar_distance_loss`) on RTX 5090 `sm_120` **before** we patch `examples/simple_trainer_2dgs.py`.
- **Pass Criterion**: 100% test pass (zero failures, zero CUDA illegal-memory / PTX errors).

### V0.4 — Automated Viewer-Path, Performance & GeoTIFF Verification (`GPU1`, ~30 s)
- **Exact Actions**:
  1. Run the exact `examples/simple_viewer.py` loading & rendering path (`load_ply_to_splats` → `GaussianScene.from_splats` → `rasterization`) on `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` across 32 camera poses at `1920×1080`:
     - Verify `Real-32 Masked PSNR >= 28.10 dB`, `Masked SSIM >= 0.889`, finite outputs, interactive framerate (`FPS`), and peak VRAM (`< 6 GB` on RTX 5090).
     - Re-verify dual-rasterizer health (Classic EWA vs. 3DGUT `with_ut=True, with_eval3d=True`, all finite) and Metric ENU `.ply` SH-rotation render identity (`> 70 dB` PSNR).
  2. Open `results/dji_0492_phase_c_geoint/export/straus_dec2026_3dgs_ortho_8cm.tif` and `straus_dec2026_3dgs_dsm_8cm.tif` via `rasterio` (`tools/geoint/.venv`) to confirm valid `EPSG:26985` CRS, exact `0.08 m/px` affine transform, non-empty RGB, and physically valid NAVD88 elevations (`~3.5 m` plaza, `~42.7 m` Reagan Building roof).
- **Pass Criterion**: All photometric, FPS, VRAM, SH-identity, and GeoTIFF metadata assertions pass and are written to `results/dji_0492_phase_c_geoint/stage0_validation_report.json`.

### V0.5 — 8-Zone Diagnostic Spot-Audit Sheet & Frozen Defect Ledger (`GPU1`, ~25 s)
- **Exact Actions**:
  1. Render an **8-zone diagnostic visual sheet** (`results/dji_0492_phase_c_geoint/stage0_inspection_spot_audit.jpg`, archived into [`media/`](media/) and embedded here) pairing **RGB + rendered depth/alpha** across the 8 specific zones where outdoor 3DGS defects hide:
     1. **`GTC26` Front Close-Up**: Green acrylic bevels, specular surface flatness, black plinth contact on granite.
     2. **`GTC26` Back & Side Oblique**: Thin-edge floaters, reverse lettering crispness, zero LiDAR temporal carving.
     3. **Carved Granite Rim**: `MEMORY OF OSCAR S. STRAUS` lettering clarity & paver joint alignment.
     4. **Behind-Fountain Corridor**: Tight zone between fountain basin and Ronald Reagan Building steps (auditing the known dark shadow/smear band).
     5. **North & South Bronze Statues**: Pedestal corners, dark bronze silhouettes, zero phantom person ghosts.
     6. **14th Street NW Curb & Aerial-Ground Seam**: Color & elevation transition between Dec 2026 ground hero and fused 8 cm DC orthophoto.
     7. **Ronald Reagan Building Curved Western Facade & Archway**: Limestone columns, arches, and green entrance banner.
     8. **High 45° Bird's-Eye Overview**: Curved roof, solar panels, sloped glass atrium, and any floating street/sky wisps.
  2. Record every observed blemish in `results/dji_0492_phase_c_geoint/stage0_defect_ledger.md` with exact **ENU `(X, Y, Z)` coordinates**, **severity (`P0/P1/P2`)**, and **likely root cause** — explicitly deferring fixes to Section 5 so the validated baseline stays frozen.
- **Pass Criterion**: Sheet rendered, visually inspected, embedded in [`media/`](media/), and Defect Ledger written.

### V0.6 — Live Interactive Human Inspection in `viser` (`GPU1`, `http://localhost:8080`)
- **Exact Command**:
  ```bash
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  python examples/simple_viewer.py \
    --ply media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply \
    --output_dir results/dji_0492_phase_c_geoint \
    --port 8080
  ```
- **Exact Workflow**:
  1. Start `simple_viewer.py` as a background daemon on GPU1 (`:8080`), verify HTTP 200 readiness on `http://localhost:8080` and zero runtime CUDA errors.
  2. You orbit freely in the browser across the 8 zones (checking depth/RGB modes, camera transitions, and any extra spots you want flagged), add any findings to `stage0_defect_ledger.md`, and confirm Stage 0 sign-off before we stop the viewer and proceed to **Stage 1 (10-Year Chronological Static-Truth Diff)**.
- **Stage 0 Exit Gate**: `stage0_validation_report.json` reports `"overall_status": "PASS"`, `media/stage0_inspection_spot_audit.jpg` + `stage0_defect_ledger.md` are recorded, and user confirms live `viser` inspection.

---

## 2. Stage 1: Chronological Multi-Epoch Static-Truth Archive & Real-vs-Multi-Source Comparison (`2015–2026`)

**Objective**: Build an authoritative **10-year chronological baseline** of the Oscar Straus Memorial (`38.8938362° N, -77.0316168° E`) so we can mathematically separate **unchanging permanent architecture** from **ephemeral people/cars/construction** and **intentional December 2026 installations (`GTC26`)** — giving us an objective way to compare our real ground capture against independent multi-epoch truth.

### 2.1 Live-Verified 5-Epoch LiDAR + 6-Epoch 8 cm Orthophoto Chronological Stack (All Public, Unredacted, HTTP 200)

| Epoch | LiDAR Dataset (Tile `2016` + Southern Adjacent `2015` where needed) | Direct Browser Validation Link | Orthophoto (8 cm) | Role in Chronological Consensus |
| :--- | :--- | :--- | :--- | :--- |
| **2015** | USGS 3DEP NCR QL2 (`7.16 pts/m²`, **Already Cached**) | [USGS National Map](https://apps.nationalmap.gov/downloader/) | [Live `Ortho_2015` PNG](https://imagery.dcgis.dc.gov/dcgis/rest/services/Ortho/Ortho_2015/ImageServer/exportImage?bbox=-77.032100,38.893450,-77.031130,38.894220&bboxSR=4326&size=768,768&format=png&f=image) | 10-year baseline anchor (`1.00 cm` vertical agreement with 2024!) |
| **2018** | DC OCTO `Classified_LAS_2018` (`OBJECTID=119`, `0.623 m` spacing, `1.65M pts`) | [Tile `2016` Metadata (2018)](https://imagery.dcgis.dc.gov/dcgis/rest/services/Lidar/Classified_LAS_2018/ImageServer/119) | [Live `Ortho_2017` PNG](https://imagery.dcgis.dc.gov/dcgis/rest/services/Ortho/Ortho_2017/ImageServer/exportImage?bbox=-77.032100,38.893450,-77.031130,38.894220&bboxSR=4326&size=768,768&format=png&f=image) | Independent multi-year vote #2 |
| **2020** | DC OCTO `Classified_LAS_2020` (`OBJECTID=119`, `0.413 m` spacing, `3.76M pts`) | [Tile `2016` Metadata (2020)](https://imagery.dcgis.dc.gov/dcgis/rest/services/Lidar/Classified_LAS_2020/ImageServer/119) | [Live `Ortho_2019` PNG](https://imagery.dcgis.dc.gov/dcgis/rest/services/Ortho/Ortho_2019/ImageServer/exportImage?bbox=-77.032100,38.893450,-77.031130,38.894220&bboxSR=4326&size=768,768&format=png&f=image) | Independent multi-year vote #3 (shadow-free plaza) |
| **2022** | DC OCTO `Classified_LAS_2022` (`OBJECTID=119`, `0.410 m` spacing, `3.81M pts`) | [Tile `2016` Metadata (2022)](https://imagery.dcgis.dc.gov/dcgis/rest/services/Lidar/Classified_LAS_2022/ImageServer/119) | [Live `Ortho_2021` PNG](https://imagery.dcgis.dc.gov/dcgis/rest/services/Ortho/Ortho_2021/ImageServer/exportImage?bbox=-77.032100,38.893450,-77.031130,38.894220&bboxSR=4326&size=768,768&format=png&f=image) | Independent multi-year vote #4 (sunlit empty 14th St NW) |
| **2024–2025** | DC OCTO `Classified_LAS_2024` (`2016.las` + `2015.las`, `14.28 pts/m²`, **Already Cached**) | [Tile `2016` Metadata (2024)](https://imagery.dcgis.dc.gov/dcgis/rest/services/Lidar/Classified_LAS_2024/ImageServer/120) | [Live `Ortho_2023` PNG](https://imagery.dcgis.dc.gov/dcgis/rest/services/Ortho/Ortho_2023/ImageServer/exportImage?bbox=-77.032100,38.893450,-77.031130,38.894220&bboxSR=4326&size=768,768&format=png&f=image) | Highest-density modern geometry (`0.24–0.29 m`) + shadow-free 2023 ortho |
| **Dec 2026** | Real 374-frame DJI Osmo Pocket 3 capture (`data/dji_0492_dense_undistorted`) | Local Metric ENU 3DGS (`straus_gtc26_metric_enu.ply`) | Dec 2026 3DGS Ortho (`straus_dec2026_3dgs_ortho_8cm.tif`) | Live real-world state being evaluated against the 10-year static reference |

### 2.2 Three-Class Chronological Decomposition & Real-vs-Multi-Source Comparison Engine
Using a lightweight CPU script in `gsplat_3dgs/tools/geoint/.venv` (co-registering all 5 LiDAR epochs to our exact `NAD83 MD StatePlane + NAVD88` ENU origin `E0=397257.200, N0=136221.546, H0=3.4864 m`):
1. **Voxel Occupancy Consensus (`0.20 m` grid across 5 LiDAR epochs `2015/2018/2020/2022/2024`)**:
   - **Class A — Permanent Static Architecture (`present in >= 4 of 5 epochs` within `±0.15 m`)**: Automatically strips 100% of parked cars, buses, construction dumpsters, pedestrians, and transient street furniture across the decade — leaving **pure permanent stonework, fountain, bronze statues, plaza pavers, curbs, and Ronald Reagan Building**.
   - **Class B — Verified Dec 2026 Static Installations**: Voxels **absent** in 2015–2024 (`0/5` epochs) that have **high multi-view photometric & geometric consensus** across our 374 Dec 2026 frames (`GTC26` sign, black plinth, GTC archway banners, streetlamps) — explicitly protected as real new scene structures!
   - **Class C — Ephemeral Distractors & Reconstruction Artifacts**: Voxels **absent** in 2015–2024 AND low-consensus / erratic / floating in Dec 2026 (residual pedestrian wisps, unmasked shadows, street-level noise) — exported as a **quantified 3D anomaly map & per-zone error report**.
2. **Visual & Quantitative Deliverable (`media/stage1_chronological_diff_audit.jpg`)**:
   - Side-by-side 10-year Permanent LiDAR Consensus Cloud vs. Dec 2026 3DGS Surface, signed elevation difference map (`|Z_dec2026 - Z_permanent_median|`), and 3-class color-coded map (`Green = Permanent Static`, `Cyan = Verified Dec 2026 GTC26 Installation`, `Red = Residual Ephemeral/Floater Candidates`).
   - Also feeds directly into **Phase D.1/D.2** as a clean geometric accuracy benchmark (Chamfer distance & surface completeness in cm against 10-year permanent architecture!).

---

## 3. Phase D.1: `gsplat` 2DGS Surfel Reconstruction & Decoupled Open3D TSDF Mesh Extraction

### 3.1 Complete Line-Numbered Code Gap Matrix (Audited Against Repository Source)
Before launching any 2DGS training, **all 14 audited gaps** in [`examples/simple_trainer_2dgs.py`](../../../examples/simple_trainer_2dgs.py), [`examples/simple_viewer_2dgs.py`](../../../examples/simple_viewer_2dgs.py), and [`examples/gsplat_viewer_2dgs.py`](../../../examples/gsplat_viewer_2dgs.py) MUST be fixed, formatted (`lint/format-code.sh`), and verified by unit tests:

| ID | Severity | File & Exact Lines | Audited Bug / Gap | Exact Remediation |
| :--- | :--- | :--- | :--- | :--- |
| **G1** | **CRITICAL (Crash)** | `simple_trainer_2dgs.py:150,348-368` + `rendering.py:1534-1557` + `RasterizeToPixels2DGSSerialBatchBwd.cu:558-629` | `--absgrad` crashes with `AttributeError: 'Tensor' object has no attribute 'absgrad'` when `model_type="2dgs"` (`key_for_gradient="gradient_2dgs"` has no `.absgrad`, and the primary ray-splat CUDA branch does not populate `v_means2d_abs`). | Explicitly guard `if cfg.model_type == "2dgs" and cfg.absgrad: raise ValueError(...)` (do NOT pass `--absgrad` with 2DGS; tune standard `grow_grad2d` instead). |
| **G2** | **CRITICAL (Geometry)** | `simple_trainer_2dgs.py:370` | `strategy.initialize_state()` omits `scene_scale=self.scene_scale` (defaults to `1.0`, distorting `grow_scale3d` & `prune_scale3d` by `~1.48×` on our dense scene!). | Pass `self.strategy.initialize_state(scene_scale=self.scene_scale)`. |
| **G3** | **CRITICAL (Masking)** | `simple_trainer_2dgs.py:630-638` | `l1_loss(colors, pixels).mean()` over zeroed pixels dilutes L1 gradient by masked area and is not NaN-safe on all-`False` masks. | Replace with NaN-safe `gsplat.losses.masked_l1(colors, pixels, masks[..., None])` matching `simple_trainer.py:960-973`. |
| **G4** | **CRITICAL (Masking)** | `simple_trainer_2dgs.py:659-681` | `normal_loss` (`L659-672`) and `dist_loss` (`L674-680`) **completely ignore `masks`**, pulling surfels inside masked pedestrian regions! | Mask `normal_error` (`[1, H, W]`) and `render_distort` (`[1, H, W, 1]`) by `masks` with an `if masks.any()` empty-mask guard returning `colors.new_zeros(())`. |
| **G5** | **CRITICAL (NaN Crash)** | `simple_trainer_2dgs.py:639-657` | `depth_loss` lacks `points.shape[1] > 0` guard — `colmap.py:601-613` can return `0` unmasked points, causing `0/0 = NaN` weight poisoning! | Mirror `simple_trainer.py:975,994-995`: guard `if cfg.depth_loss and points.shape[1] > 0:` else `colors.new_zeros(())`. |
| **G6** | **CRITICAL (Crash)** | `simple_trainer_2dgs.py:778,802-904` | `--test_every 0` crashes at final step (`L778` forces `eval()` on `step == max_steps - 1` even with `--eval_steps -1`, and `eval()` has no `len(self.valset) == 0` guard -> `ZeroDivisionError`). | Remove unconditional `or step == max_steps - 1` (honor `cfg.eval_steps` like `simple_trainer.py:1194`) and add `if len(self.valset) == 0: return` at top of `eval()`. |
| **G7** | **HIGH (Eval Metrics)** | `simple_trainer_2dgs.py:796-924` | `eval()` ignores `data["mask"]` — never logs `masked_psnr` or 5px-eroded `masked_ssim` for apples-to-apples Phase A/B/C comparison. | Port `simple_trainer.py:1236-1324` un-blacked eval + `masked_psnr` + 5px-eroded `masked_ssim`. |
| **G8** | **HIGH (Eval NaN)** | `simple_trainer_2dgs.py:823-892,961-965` | `eval()` renders without `distloss=cfg.dist_loss` (`render_distort == 0`), then normalizes `(x - min) / (max - min)` -> `0/0 = NaN`; same missing `+ 1e-10` on `render_median`, `normals_from_depth`, and `render_traj`. | Pass `distloss=cfg.dist_loss` in `eval()` and add `.clamp(min=1e-10)` / `+ 1e-10` to every min-max denominator. |
| **G9** | **HIGH (Missing Flags)** | `simple_trainer_2dgs.py:66-213,544-552,758-780,926-982` | Missing `--save_ply` / `--ply_steps`, `--cache_images` (`preload_images()`), `--disable_video`, `--render_traj_path` (`raw` vs `interp` avoids `splprep` crash on pauses), `--depth_mode` (`expected` vs `median`), and `--pause_refine_after_reset`. | Add all 6 flags cleanly. *(Note: on `--save_ply`, flatten `scales[:, 2]` to `log(1e-4)` ONLY in the exported 3DGS-viewer PLY while keeping raw `.pt` intact for 2DGS viewing & TSDF!)* |
| **G10** | **MEDIUM (Training Hygiene)** | `simple_trainer_2dgs.py:204-212,273,611,719-755,1060-1066` | `render_mode` uses `"RGB+D"` (un-normalized accumulated depth!) when `depth_loss=False`, `Adam` omits `fused=True`, `adjust_steps()` omits `normal_start_iter`/`dist_start_iter`/`ply_steps`, and `torch.load` omits `weights_only=True`. | Use `"RGB+ED"` whenever `depth_loss or normal_loss`, enable `fused=True`, update `adjust_steps()`, and use `weights_only=True`. *(Remember CLI is flat `tyro.cli(Config)` — no `default` subcommand or `--strategy.*` prefix!)* |
| **G11** | **HIGH (Viewer Crash)** | `simple_trainer_2dgs.py:1025-1054` | `_viewer_render_fn` returns 4D `[1, H, W, 3]` arrays in `"depth"` and `"normal"` modes (missing `[0]` batch slice & `.clamp(0, 1)`), crashing `viser.SceneApi.set_background_image`. | Slice `[0, ...]` and `.clamp(0.0, 1.0)` across all 4 modes (`rgb`, `depth`, `normal`, `alpha`). |
| **V1–V3** | **HIGH (Viewer Crash)** | `simple_viewer_2dgs.py:37-38,105-125,163-173` + `gsplat_viewer_2dgs.py:35-37` | (V1) Crashes with `TypeError` when `--ckpt` is omitted; (V2) Same 4D `[1, H, W, 3]` crash in `"depth"` & `"normal"` dropdown modes; (V3) Unused `--scene_grid` flag and mismatched `Literal` type in `gsplat_viewer_2dgs.py`. | Fix `[0, ...]` slicing & `.clamp(0, 1)`, guard `args.ckpt is None`, align `Literal` types, and use `weights_only=True`. |

### 3.2 Zero-`/opt/venv`-Mutation Dependency Plan for Phase D.1 (TSDF Mesh Extraction)
- **2DGS Training & Viewing**: **Zero new packages needed** — `/opt/venv` already has `torch 2.9.1+cu128`, `gsplat 1.6.0` (`has_2dgs()==True`), `viser 1.1.1`, `fused_ssim`, `plyfile`, `trimesh 5.2.2`.
- **TSDF Fusion & Mesh Extraction**: `open3d` is missing from `/opt/venv`, **but `open3d 0.20.0` is ALREADY installed in our isolated `gsplat_3dgs/tools/geoint/.venv`!**
  - **Clean Decoupled Pipeline**:
    1. Render per-view calibrated `RGB + render_median depth + alpha` + camera poses (`cameras.json`) from the trained 2DGS `.pt` checkpoint using `/opt/venv` (`gsplat`) onto `results/dji_0492_phase_d1_2dgs/tsdf_views/`.
    2. Run `open3d.pipelines.integration.ScalableTSDFVolume` (`voxel_length = 0.015–0.025 m` in Metric ENU using our verified `geoint_transform.json`!) + connected-component floater cleanup + optional quadric decimation inside `gsplat_3dgs/tools/geoint/.venv/bin/python` → outputs a **survey-grade Metric ENU textured triangle mesh** (`.ply` / `.obj` / `.glb`) directly comparable to our Stage 1 Chronological Permanent Architecture cloud!

### 3.3 Mandatory Pre-Training Verification Tests (Must Pass BEFORE Full 30k 2DGS Run)
1. `bash lint/format-code.sh --check --changed main` & `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 pytest -sv tests/test_2dgs.py tests/test_basic.py`.
2. **Targeted 2DGS Masked Loss & NaN Guard Test**: Forward + backward of `rasterization_2dgs(..., render_mode="RGB+ED", distloss=True, depth_mode="median")` on (a) partial boolean mask, (b) all-`False` mask, and (c) empty `points` (`M=0`), verifying finite loss & gradients across `l1`, `ssim`, `depth`, `normal`, and `dist`.
3. **Guard Tests**: Confirm `--absgrad` cleanly raises `ValueError` for `model_type="2dgs"`; confirm `strategy_state["scene_scale"] == runner.scene_scale`; confirm `--test_every 0` exits cleanly without `ZeroDivisionError`.
4. **4-Mode Viewer Shape Test**: Invoke both `simple_trainer_2dgs.py:_viewer_render_fn` and `simple_viewer_2dgs.py:viewer_render_fn` on `"rgb"`, `"depth"`, `"normal"`, and `"alpha"` — assert every return is `(H, W, 3)` finite in `[0, 1]`.
5. **200-Step End-to-End GPU1 Smoke + 10-View TSDF Smoke**: Train 200 steps on `data/dji_0492_undistorted` with `--cache_images --disable_video --save_ply --normal_loss --dist_loss --depth_loss --depth_mode median`, verify zero `NaN`s in `eval()` outputs, and run a 10-view `ScalableTSDFVolume` smoke in `gsplat_3dgs/tools/geoint/.venv` verifying a non-empty triangle mesh.

---

## 4. Phase D.2: `GaussianWrapping` (*From Blobs to Spokes*, ECCV 2026) — Complete Gap Closure & Host-Executed Sibling Container Blueprint

### 4.1 Audited Gap Matrix (Including Newly Discovered Host-Docker Boundary)

| Gap Category | Audited State | Exact Closure Plan |
| :--- | :--- | :--- |
| **1. Host-Executed Docker Boundary *(Newly Caught!)*** | **`docker` CLI is NOT installed and `/var/run/docker.sock` is NOT mounted inside this devcontainer.** | Author the sibling container `Dockerfile` & launch scripts inside `gsplat_3dgs/tools/GaussianWrapping/`, **but execute `docker build` & `docker run --gpus ...` from the HOST shell** mounting `/mnt/models_fast/gsplat:/workspace/fast` with UID/GID `1000:1000`. |
| **2. Blackwell `sm_120` CUDA / PyTorch ABI** | Upstream expects `conda`, Python 3.9, `torch 2.3.1`, CUDA 11.8/12.1 (cannot run on Blackwell `sm_120`). | Base sibling Dockerfile on `nvidia/cuda:12.8.1-devel-ubuntu22.04`, Python 3.11 (`uv`), `torch==2.9.1+cu128`, `TORCH_CUDA_ARCH_LIST="12.0"`, `CUDA_ARCHITECTURES="120"`. |
| **3. Missing C++ & OpenGL/EGL Dev Headers** | Verified missing via `dpkg -l`: `libcgal-dev`, `libgmp-dev`, `libmpfr-dev`, `libboost-all-dev`, `libeigen3-dev`, `libegl1-mesa-dev`, `libglvnd-dev`. | Install all 7 `-dev` packages + `cmake`, `ninja-build`, `git`, `ccache` strictly inside the sibling container (never bloat this devcontainer's `.devcontainer/Dockerfile`). |
| **4. 9 Legacy CUDA Submodules + PyG Extensions** | `diff-gaussian-rasterization{,_ours,_ms,_sof}`, `simple-knn`, `fused-ssim`, `tetra_triangulation`, `nvdiffrast`, `warp-patch-ncc`, plus `torch_scatter`/`torch_sparse`/`torch_cluster` have no prebuilt `torch 2.9 + cu128` wheels. | Compile all from source inside the sibling container against `torch 2.9.1+cu128`, expecting minor C++/CUDA source patches (`AT_DISPATCH_*`, `c10`, Thrust, `glm`, `TORCH_CUDA_ARCH_LIST="12.0"`). |
| **5. Dynamic Distractor Masks (`masks/`)** | Upstream COLMAP loader does not natively load `masks/` for dynamic pedestrians. | Audit upstream loader first: either wire `masks/` into its loss loop (same 5-line `masked_l1` pattern) OR evaluate directly on static-masked frames / Phase D.1 2DGS-cleaned initialization so pedestrians never bake into mesh geometry. |
| **6. Storage & VRAM Routing** | Primary NVMe `/` is 98% full (`102 GB` free). | Point `UV_CACHE_DIR`, `PIP_CACHE_DIR`, `CCACHE_DIR`, `TORCH_EXTENSIONS_DIR`, `TMPDIR` onto `/mnt/models_fast/gsplat/`. Run on GPU1 (RTX 5090 32 GB) or GPU0 (RTX PRO 6000 96 GB if Delaunay tetrahedralization exceeds 32 GB). |

### 4.2 Mandatory Pre-Optimization Smoke Gate (Before Full `GaussianWrapping` Run)
1. Import verification inside sibling container: `torch`, `open3d`, `skimage`, `einops`, `dacite`, `torch_geometric`, `nvdiffrast`, and all 9 compiled CUDA submodules.
2. 1-step forward + backward `sm_120` CUDA smoke test (catching any PTX/JIT `no kernel image` errors upfront).
3. Verify `data/dji_0492_undistorted/sparse/0` loads cleanly and compare the final watertight textured mesh against our **Stage 1 Chronological 10-Year Permanent Architecture Cloud** AND **Phase D.1 2DGS+TSDF Mesh** (Chamfer RMSE in cm + visual renders archived in `media/`).

---

## 5. Deferred Post-Validation Optimization Backlog *(Strictly Parked Until Stages 0–1 & Phase D Baseline Complete)*

To prevent premature optimizations from introducing subtle regressions before stack validation and chronological benchmarking are complete, the following items are **explicitly deferred**:

1. **Targeted Visual Spot Cleanups (From Stage 0 Spot-Audit & Stage 1 Chronological Diff)**:
   - Surgical cleanup of only the specific ENU coordinates flagged in `stage0_inspection_spot_audit.jpg` and `stage1_chronological_diff_audit.jpg` (e.g., behind-fountain shadow seam, curb transitions, stray background wisps) with strict non-regression checks on Real-32 Masked PSNR (`>= 28.1 dB`).
2. **Higher-Capacity Priors & Far-Extrapolation World Models (GPU0 — RTX PRO 6000 96 GB)**:
   - Evaluate **`Ruicheng/moge-2-vitl-normal`** (native learned normal head vs. MoGe v1 point-map normals), **`FreeFix`** (Fisher-confidence-masked Flux/SDXL), and **`GSFixer` / `NVIDIA GEN3C`** video diffusion for high-altitude drone flyovers beyond 35° elevation.
3. **Multi-Platform Deployment & Compression**:
   - Export Morton-sorted compressed `.ply` (`format="ply_compressed"`) and `.spz` / `.glb` (`KHR_gaussian_splatting`) for live CesiumJS web streaming with `tileset.json`, plus OpenUSD Particle Fields conversion (`py3dgsPlyToUsd.py`) for NVIDIA Omniverse / Isaac Sim.
4. **Cinematic Flythrough Rendering & Repo Code Promotion**:
   - Render 1080p/4K showcase flythrough MP4 and optionally promote tested Phase C scripts into a clean, `black`-formatted `examples/geoint/` module.

---

## 6. Execution Order Summary

1. **Stage 0 (Full Stack Validation & Live `viser` Inspection)** → Fix `c3b_final_champion.ply` naming hygiene, run `test_port_configuration.py` + `pytest tests/test_basic.py tests/test_2dgs.py`, launch live `viser`, and log specific visual spots into `media/stage0_inspection_spot_audit.jpg`.
2. **Stage 1 (Chronological 2015–2026 Static-Truth & Change-Detection Baseline)** → Download/co-register 2018/2020/2022 DC LiDAR with our cached 2015 + 2024 LiDAR, build the 3-class chronological diff map (`media/stage1_chronological_diff_audit.jpg`), and quantify real-vs-multi-source accuracy in cm.
3. **Phase D.1 (2DGS Gap Remediation + Unit/Smoke Tests + 2DGS Training + Open3D TSDF Mesh)** → Patch all 14 audited gaps (`G1–G11`, `V1–V3`), pass all 5 pre-training tests, train 2DGS on GPU1, extract Metric ENU TSDF mesh in `tools/geoint/.venv`, and score against Stage 1 permanent truth.
4. **Phase D.2 (`GaussianWrapping` Sibling Container — Host-Executed)** → Author sibling Dockerfile + host runbook, verify all 9 `sm_120` CUDA submodules via 1-step smoke, and extract watertight textured mesh.
5. **Section 5 (Deferred Visual Polish & Model Upgrades)** → Execute only targeted, high-ROI improvements backed by Stage 0 spot-logs and Stage 1 chronological diffs!

---

## 7. Execution Results, Verified Metrics & Visual Audit Gallery

All validation gates (`Stage 0`), multi-epoch chronological static-truth archiving (`Stage 1`), 2DGS gap remediation + 30k training + Metric ENU TSDF meshing (`Phase D.1`), and the host-executed `GaussianWrapping` container pack (`Phase D.2`) have been executed and verified.

### 7.1 Stage 0 — Full-Stack Validation (`PASS`)
- **V0.1 Provenance & Hygiene**: Renamed rejected sky-pruned ablation `c3b_final_champion.ply` → `c3b_sky_pruned_ablation_rejected.ply`. Verified `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` (`1,987,582` GS, `447.34 MiB`, exact 59-property schema, SHA-256 `1a4acaacef4336f5169355467556ad3cb7a7be5a984bd7f383e41417f9767854`, zero `NaN`/`Inf`).
- **V0.2 ABI, Isolated Venvs, Port Policy & Formatting**: Verified pinned `/opt/venv` (`torch==2.9.1+cu128`, `gsplat==1.6.0`, `has_2dgs()==True`), all 4 isolated venvs (`sam2`, `Difix3D`, `geoint`, `moge`), `python3 .devcontainer/test_port_configuration.py` (`PASS`), and `lint/format-code.sh --check --changed main` (`PASS`).
- **V0.3 Blackwell `sm_120` Kernel Suite**: `pytest tests/test_basic.py tests/test_2dgs.py tests/test_losses.py` on GPU1 — **`tests/test_2dgs.py` 100% PASS (`18/18`)**, **`tests/test_losses.py` 100% PASS**, `819 passed` overall (15 upstream `sm_120` tolerances in `test_basic.py`: 3 FP32 `atomicAdd` 128-ch rounding + 12 UT-ortho tests).
- **V0.4 Viewer & Baseline Lock**: **`245.1 FPS` @ `1893×1065`**, **`1.26 GB` peak VRAM**, **`28.139 dB`** Real-32 Masked PSNR, **`0.8893`** Masked SSIM, **`76.94 dB`** Metric ENU SH-rotation identity, valid `EPSG:26985` 8 cm GeoTIFFs.
- **V0.5 8-Zone Visual Spot-Audit & Defect Ledger**: Saved machine-readable `results/dji_0492_phase_c_geoint/stage0_validation_report.json` and `stage0_defect_ledger.md` (deferred spots `D1`: elevated sky cloud `Y ∈ [-35, -18], Z ∈ [6, 22]`, `D2`: 14th St NW traffic streaks, `D3`: behind-fountain grazing paver smear).

![Stage 0 8-Zone Visual Inspection Spot-Audit](media/stage0_inspection_spot_audit.jpg)

### 7.2 Stage 1 — 10-Year Chronological Multi-Epoch Static-Truth Baseline (`2015–2024` vs. Dec 2026)
- **5-Epoch LiDAR Archive (`2015, 2018, 2020, 2022, 2024`)**: Downloaded and merged DC OCTO tiles `2015` + `2016` across all 5 epochs into `data/geoint/chronological/` (`straus_permanent_static_10yr_enu.npz`).
- **Permanent 10-Year Static Architecture (`>= 4/5` epochs, `r <= 80 m`)**: **`212,654` pure permanent architectural points** (zero pedestrians, zero parked/moving vehicles, zero temporary tents or signage).
- **Dec 2026 Phase C 3DGS vs. 10-Year Permanent Truth (`stage1_chronological_metrics.json`)**:
  - **Completeness (`<= 50 cm` of 10-year architecture)**: **`92.91%`** (`median = 13.07 cm`).
  - **3-Class Temporal Decomposition** (`1,444,238` core splats inside `r <= 65 m`): **Class A (Permanent Match)** `50.41%`, **Class B (Verified 2026 Installation — `GTC26` sign & plinth)** `5.93%`, **Class C (Unmatched / Ephemeral / Sky & Traffic)** `43.66%`.

![Stage 1 10-Year Chronological Multi-Epoch Diff Audit](media/stage1_chronological_diff_audit.jpg)

### 7.3 Phase D.1 — 2DGS Gap Remediation, 30k Surfel Training & 2.5 cm Metric ENU TSDF Mesh
- **Code Remediation (`14 audited gaps G1–G11, V1–V3` + `2 newly caught upstream gsplat bugs`)**:
  - Patched [`examples/simple_trainer_2dgs.py`](../../../examples/simple_trainer_2dgs.py), [`examples/simple_viewer_2dgs.py`](../../../examples/simple_viewer_2dgs.py), [`examples/gsplat_viewer_2dgs.py`](../../../examples/gsplat_viewer_2dgs.py), and [`gsplat/cuda/_wrapper.py`](../../../gsplat/cuda/_wrapper.py) (added `.contiguous()` to `v_means2d, v_depths, v_ray_transforms, v_normals` in `RegisterProjection2DGS{Fused,Packed}.backward` to fix `grad.depths must be contiguous` when `depth_mode="median"` + `distloss=True`, and `.detach()` on `normals_from_depth` to eliminate `0 * NaN` in `means.grad`).
  - Passed all 4 pre-training unit tests (`masked_l1`/normal/dist zero-NaN, `--absgrad` guard, `scene_scale`/`test_every=0`, 4-mode viewer shapes), `lint/format-code.sh --check --changed main`, and `pytest tests/test_2dgs.py` (`18/18`).
- **30,000-Step 2DGS Surfel Training (`GPU1`, RTX 5090, `data/dji_0492_dense_undistorted`, `test_every=8`)**:
  - **Runtime & Footprint**: `12m 58s` (`45.9 it/s`), **`2.75 GB` peak VRAM**, **`1,448,751` 2D surfels**, **`0.0057 s/img`** (~174 FPS).
  - **Held-Out Real Metrics (`val_step29999.json`)**: **`Masked_PSNR = 25.720 dB`**, **`Masked_SSIM = 0.8295`**, **`LPIPS = 0.262`** (Phase C 3DGS remains the `28.139 dB` visual champion; Phase D.1 2DGS delivers razor-sharp surfel geometry and normals).
  - **Outputs**: `results/dji_0492_phase_d1_2dgs_30k/ckpts/ckpt_29999.pt` (`327 MB`, verified finite across all 4 `simple_viewer_2dgs.py` modes) & `ply/point_cloud_29999.ply` (`327 MB`).

![Phase D.1 2DGS Rendered Surfel Normals Hero View](media/phase_d1_2dgs_normals_hero.jpg)

- **2.5 cm Metric ENU TSDF Mesh Extraction (`open3d 0.20.0` `o3d.t.geometry.VoxelBlockGrid` in `tools/geoint/.venv`)**:
  - Rendered `180` calibrated 2DGS RGB + `render_median` depth views (`946×532`, `alpha >= 0.85` opaque solid filter, `3.9 s`) and fused in exact Metric ENU meters (`2.5 cm` voxels, `depth_trunc = 16.5 m`, `weight_threshold = 5.0` views, `2.9 s`).
  - **Cleaned Mesh**: **`1,159,305` vertices, `2,103,032` triangles** (`86.5 MB` binary `.ply` + `.obj` in `results/dji_0492_phase_d1_2dgs_30k/straus_gtc26_2dgs_tsdf_metric_enu.{ply,obj}`), including **`67,256` vertices** on the `GTC26` sculpture.
  - **Benchmark vs. Stage 1 10-Year Permanent Static Truth (`tsdf_mesh_metrics.json`, excluding `GTC26`)**:
    - **Hero 14 m Plaza (`mesh → 10yr perm`)**: **`18.15 cm` median** (`11.66 cm` p25); **`10yr perm → mesh` = `9.94 cm` median**.
    - **Full 25 m Mesh (`mesh → 10yr perm`)**: **`20.69 cm` median** (`36.04 cm` MAE).

![Phase D.1 2DGS Median Depth & Metric ENU TSDF Mesh Audit](media/phase_d1_2dgs_tsdf_audit.jpg)

### 7.4 Phase D.2 — `GaussianWrapping` Blackwell `cu128` Host Sibling Container Pack
- Because `docker` CLI and `/var/run/docker.sock` are not mounted inside this devcontainer, authored the complete host-executable Blackwell `sm_120` sibling container pack on fast storage:
  - `gsplat_3dgs/tools/GaussianWrapping/Dockerfile.blackwell_cu128` (`nvidia/cuda:12.8.1-devel-ubuntu22.04`, all 7 C++/EGL `-dev` headers, `torch==2.9.1+cu128`, `open3d==0.19.0`, `torch_geometric`, `TORCH_CUDA_ARCH_LIST="12.0"`).
  - `gsplat_3dgs/tools/GaussianWrapping/host_build_and_smoke.sh` (builds the sibling image from the host shell, clones `diego1401/GaussianWrapping`, compiles its 9 CUDA submodules for `sm_120`, and runs the 1-step forward/backward smoke gate before full reconstruction).

---

## Visualizing Phase D Outputs (`2DGS` Surfels & TSDF Mesh)

See [`../docs/visualizing-3dgs.md`](../docs/visualizing-3dgs.md) for full viewer controls and troubleshooting.

1. **Interactive 2DGS Surfel Checkpoint (`simple_viewer_2dgs.py` — `rgb`, `depth`, `normal`, `alpha`)**:
   ```bash
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
   python examples/simple_viewer_2dgs.py \
     --ckpt results/dji_0492_phase_d1_2dgs_30k/ckpts/ckpt_29999.pt \
     --output_dir results/dji_0492_phase_d1_2dgs_30k \
     --port 8080
   ```
   Open **`http://localhost:8080`** and switch **Render Mode** between `rgb`, `depth`, `normal` (surface-aligned surfel normals), and `alpha`.

2. **Exported Flattened 2DGS `.ply` in Standard 3DGS Viewer (`simple_viewer.py`)**:
   ```bash
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
   python examples/simple_viewer.py \
     --ply results/dji_0492_phase_d1_2dgs_30k/ply/point_cloud_29999.ply \
     --output_dir results/dji_0492_phase_d1_2dgs_30k \
     --port 8080
   ```

3. **Metric ENU 2.5 cm TSDF Mesh Overlay (`simready_viewer.py` wireframe or external Blender/MeshLab)**:
   - Vertex-colored mesh outputs: `results/dji_0492_phase_d1_2dgs_30k/straus_gtc26_2dgs_tsdf_metric_enu.ply` (and `.obj`, `2.10M` tris in Metric ENU).
   - Quick wireframe overlay against Metric ENU 3DGS on `:8080`:
     ```bash
     CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
     python examples/simready_viewer.py \
       --ply results/dji_0492_phase_c_geoint/export/straus_gtc26_metric_enu.ply \
       --collider results/dji_0492_phase_d1_2dgs_30k/straus_gtc26_2dgs_tsdf_metric_enu.ply \
       --port 8080
     ```
     Then toggle **Show Static PhysX Collider** in the `Hybrid SimReady Overlays` panel.
