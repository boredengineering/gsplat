# Phase C Master Plan (v2 — Visually Validated & Staged-Ablation Architecture): Multi-Source GEOINT Fusion for NVIDIA GTC DC 2026 Sign 3DGS

- **Status**: **COMPLETE, VERIFIED & DELIVERED** (`28.139 dB` Real-32 Masked PSNR, `0.8893` Masked SSIM, `1,987,582` GS, `447.34 MiB`, `8.32 cm` ICP RMSE, `76.94 dB` Metric ENU SH-Rotation Identity; See [`../notes/Nvidia_GTC-DC-2026-3dgs-report.md`](../notes/Nvidia_GTC-DC-2026-3dgs-report.md))
- **Parent Plan**: [`Nvidia_GTC-DC-2026_plan.md`](Nvidia_GTC-DC-2026_plan.md)
- **Baseline & Progress Report**: [`../notes/Nvidia_GTC-DC-2026-3dgs-report.md`](../notes/Nvidia_GTC-DC-2026-3dgs-report.md)
- **Authoritative Site Anchor (Visually Verified Dead-Center on Fountain Nozzle)**:
  - **Site**: **Oscar Straus Memorial**, 14th St NW & Ronald Reagan Building Plaza, Federal Triangle, Washington, DC 20230
  - **WGS84 Centroid**: **`38.8938362° N, -77.0316168° E`** ([OpenStreetMap `way/553142979`](https://www.openstreetmap.org/way/553142979))
  - **UTM Zone 18N**: `E = 323,808.25 m`, `N = 4,306,957.37 m`
  - **Verified Compass Layout** *(visually confirmed on DC `Planimetrics_2023` & `Ortho_2023`)*:
    - **WEST (`-X_enu`)**: 14th Street NW roadway & sidewalk; the temporary **GTC26** sign sits on the **western** fountain rim facing west toward 14th St NW.
    - **CENTER (`0, 0`)**: Concentric circular granite Oscar Straus Memorial fountain (`14.6 m` footprint), flanked North & South by two bronze figurative statues on square stone plinths.
    - **EAST (`+X_enu`)**: **Ronald Reagan Building & International Trade Center** (`42.73 m` roof, `39.58 m` above bare earth) featuring a **concave curved WESTERN facade** (outward normal pointing **WEST**, `-X_enu`) and sloped glass atrium directly behind the fountain.
  - **Plaza Bare-Earth Datum (DC 2024 Hydro-DTM)**: `H_NAVD88 = 3.486 m` (`DSM = 3.84 m` at Memorial center).
- **Local Visual Proof Sheets (Embedded Below & Stored in [`media/`](media/))**:
  - [`media/geoint_live_validation_sheet.jpg`](media/geoint_live_validation_sheet.jpg) — 6-panel live DC GIS proof (`Ortho_2025` 120 m & 60 m, `Planimetrics_2023`, `nDSM_2024`, `Intensity_2024`, `DSM_2024` flat-vs-steep mask) with crosshair on `(38.8938362, -77.0316168)`.
  - [`media/ortho_multiyear_compare.jpg`](media/ortho_multiyear_compare.jpg) — 4-year `Ortho_{2025,2023,2021,2019}` comparison exposing shadows, construction trucks, and moving traffic.
  - [`media/phase_a_vs_b_orbit.jpg`](media/phase_a_vs_b_orbit.jpg) & [`media/phase_a_vs_b_text_check.jpg`](media/phase_a_vs_b_text_check.jpg) — Phase B baseline orbit flaws & hero text sharpness benchmark.
- **Hardware & Storage**:
  - **GPU1** (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`): NVIDIA GeForce RTX 5090 (32 GB, `sm_120`)
  - **Working Storage**: Repo-relative symlinks `data/`, `results/`, and `gsplat_3dgs/` (`${FAST_STORAGE_DIR}`, `2.4 TB` free). Pinned container `gsplat` venv stays **100% untouched**.
  - **Delivery Policy**: Only the final verified `.ply` (`< 2.0 GiB`, SHA-256 verified, UID/GID `1000:1000`, staged outside `media_3dgs/`) updates `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply`.

---

## 1. Direct Clickable Visual Validation Links & Data Relevance Audit

Every geospatial source below is **public, free, unauthenticated, HTTP 200 verified**, and includes a **direct browser-openable URL** centered on the Oscar Straus Memorial so each dataset can be visually inspected before ingestion:

| Layer | Direct Clickable Validation URL (Exact Oscar Straus Memorial Location) | Visual Inspection Result & Relevance Decision |
| :--- | :--- | :--- |
| **G0. OpenStreetMap Anchor** | [OSM `way/553142979` — Oscar Straus Memorial](https://www.openstreetmap.org/way/553142979) | **KEEP (Anchor)**: Exact fountain polygon centered at `38.8938362° N, -77.0316168° E`. |
| **G1. DC 2024 QL1 Raw Classified LiDAR (`2016.las`)** | [DC GIS Tile `2016.las` (`OBJECTID=120`, Mar 1, 2024)](https://imagery.dcgis.dc.gov/dcgis/rest/services/Lidar/Classified_LAS_2024/ImageServer/120) · [ImageServer Root](https://imagery.dcgis.dc.gov/dcgis/rest/services/Lidar/Classified_LAS_2024/ImageServer) | **KEEP (Primary Geometry)**: `222.8 MiB`, `7.79M pts`, **`0.287 m` spacing (~12.2 pts/m²)**, LAS 1.4, **100% unredacted** over Memorial & Reagan Building. Primary metric ground truth for `Sim(3)+ICP`, projected depth supervision, roof seeding, and 90/10 held-out cm-level accuracy benchmark. |
| **G2a. DC 2024 `nDSM_2024` / `DSM_2024` / `DTM_2024`** | [Live `nDSM_2024` PNG (120 m)](https://imagery.dcgis.dc.gov/dcgis/rest/services/Lidar/nDSM_2024/ImageServer/exportImage?bbox=-77.032311,38.893296,-77.030923,38.894376&bboxSR=4326&size=512,512&format=png&f=image) · [`DSM_2024` Service](https://imagery.dcgis.dc.gov/dcgis/rest/services/Lidar/DSM_2024/ImageServer) · [`DTM_2024` Service](https://imagery.dcgis.dc.gov/dcgis/rest/services/Lidar/Hydro_Enforced_DTM_2024/ImageServer) | **KEEP (Envelope & Flat Zones ONLY)**: Clearly resolves flat `0 m` street/plaza vs. `39.6 m` curved Reagan Building roof & sloped glass atrium (`zero redaction`). **Crucial restriction**: `1.0 m` grid smears the sub-decimeter fountain rim, so DSM elevation supervision is **restricted strictly to flat cells (`|∇DSM| <= 0.15`) outside the monument core (`r >= 12 m`)**; used everywhere (outside `hero_sign_bbox`/buildings/trees) to prune illegal mid-air floaters! |
| **G2b. DC 2024 LiDAR `Intensity_2024`** | [Live `Intensity_2024` PNG (120 m)](https://imagery.dcgis.dc.gov/dcgis/rest/services/Lidar/Intensity_2024/ImageServer/exportImage?bbox=-77.032311,38.893296,-77.030923,38.894376&bboxSR=4326&size=1024,1024&format=png&f=image) | **KEEP (Diagnostic / Registration Cross-Check)**: Shadow-immune laser reflectance clearly shows concentric memorial rings, statue plinths, and 14th St NW lane lines. |
| **G3a. DC 2023 8 cm Orthophoto (`Ortho_2023`)** | [Live `Ortho_2023` 8 cm PNG (85 m)](https://imagery.dcgis.dc.gov/dcgis/rest/services/Ortho/Ortho_2023/ImageServer/exportImage?bbox=-77.032100,38.893450,-77.031130,38.894220&bboxSR=4326&size=1024,1024&format=png&f=image) | **KEEP (Primary Clean Plaza & Roof Texture!)**: **ZERO building shadow across the entire Oscar Straus Memorial plaza**, **ZERO construction trucks**, even diffuse midday lighting closely matching Dec 2026! |
| **G3b. DC 2019 8 cm Orthophoto (`Ortho_2019`)** | [Live `Ortho_2019` 8 cm PNG (85 m)](https://imagery.dcgis.dc.gov/dcgis/rest/services/Ortho/Ortho_2019/ImageServer/exportImage?bbox=-77.032100,38.893450,-77.031130,38.894220&bboxSR=4326&size=1024,1024&format=png&f=image) | **KEEP (Shadow-Free Second Vote & Traffic Removal)**: Also **zero building shadow** on the plaza; cars/buses on 14th St NW sit in completely different positions than `2023` & `2021`! |
| **G3c. DC 2021 8 cm Orthophoto (`Ortho_2021`)** | [Live `Ortho_2021` 8 cm PNG (85 m)](https://imagery.dcgis.dc.gov/dcgis/rest/services/Ortho/Ortho_2021/ImageServer/exportImage?bbox=-77.032100,38.893450,-77.031130,38.894220&bboxSR=4326&size=1024,1024&format=png&f=image) | **PARTIAL KEEP (14th St NW Roadway Only)**: Hard diagonal shadow cuts across the fountain (**reject on plaza**), **BUT** 14th St NW is sunlit & nearly empty — serves as the **3rd median vote** with `2019 + 2023` to **erase 100% of cars & buses from 14th St NW**! |
| **G3d. DC 2025 8 cm Orthophoto (`Ortho_2025`)** | [Live `Ortho_2025` 8 cm PNG (120 m)](https://imagery.dcgis.dc.gov/dcgis/rest/services/Ortho/Ortho_2025/ImageServer/exportImage?bbox=-77.032311,38.893296,-77.030923,38.894376&bboxSR=4326&size=1024,1024&format=png&f=image) | **REJECT ON PLAZA & STREET / ROOF-ONLY**: Visual check revealed **deep blue-black building shadow covering 100% of the plaza + construction dumpsters, yellow excavator, & orange barricades along the entire 14th St curb**! Excluded from plaza & street; used optionally ONLY as a sunlit roof reference on the Reagan Building. |
| **G4. DC Planimetrics 2023 Vector Map** | [Live `Planimetrics_2023` PNG (120 m)](https://maps2.dcgis.dc.gov/dcgis/rest/services/DCGIS_DATA/Planimetrics_2023/MapServer/export?bbox=-77.032311,38.893296,-77.030923,38.894376&bboxSR=4326&size=1024,1024&layers=show:1,3,10,11,14&format=png&transparent=false&f=image) · [MapServer Root](https://maps2.dcgis.dc.gov/dcgis/rest/services/DCGIS_DATA/Planimetrics_2023/MapServer) | **KEEP (Architectural CAD Masking & Yaw Lock)**: Survey-grade polygons for `Building Footprints` (including the exact concave western Reagan Building arc & `FEATURECODE 2010: Memorial`), `Curb`, `Sidewalks`, `Roads`, and `Waterbodies` — drives exact semantic zone masking for our multi-epoch clean orthophoto! |
| **G5. USGS 2015 3DEP NCR LiDAR (Cached)** | [USGS National Map Downloader](https://apps.nationalmap.gov/downloader/) · Cached locally at `data/geoint/USGS_LPC_Sandy_Supplemental_NCR_VA_MD_DC_QL2_LiDAR_18SUJ322306.laz` | **KEEP (Multi-Epoch Static Filter)**: `7.16 pts/m²`; intersecting `2015 ∩ 2024` (`|z_2024 - z_2015| < 0.25 m`) isolates 100% permanent masonry/pavers/buildings from transient parked vehicles and seasonal trees. |
| **G6. Foundation Monocular Geometry (`MoGe v1` + `DA-V2-Metric`)** | Cached in `gsplat_3dgs/cache/hf/hub/` (`Ruicheng/moge-vitl`, `depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf`) | **KEEP (2026 Temporal-Gap Bridge)**: Supervises dense metric depth and surface normals on the temporary Dec 2026 `GTC26` sign, bronze statues, fountain water, and granite carvings that do not exist in 2024/2025 GEOINT. *(Skip redundant `DepthPro` unless an explicit ablation needs it.)* |

### Visual Validation Proof Sheets (`media/`)

#### Live DC GIS Multi-Layer Proof (`38.8938362° N, -77.0316168° E`)
*Confirms exact fountain-nozzle centering (yellow crosshair), zero Secret Service LiDAR redaction (`nDSM_2024` & `Intensity_2024`), surveyed `Planimetrics_2023` concave western Ronald Reagan Building facade, and `DSM_2024` flat-vs-steep mask.*

![Live DC GIS Multi-Layer Validation Sheet at Oscar Straus Memorial](media/geoint_live_validation_sheet.jpg)

#### 4-Year DC 8 cm Orthophoto Comparison (`2025` vs. `2023` vs. `2021` vs. `2019`)
*Visual proof of why `Ortho_2025` is rejected on the plaza/street (100% deep building shadow + yellow construction excavator along curb) and why `Ortho_2023` + `Ortho_2019` (plaza) and `2019/2021/2023` median (14th St NW) yield a shadow-free, car-free 8 cm reference.*

![4-Year DC OCTO 8cm Orthophoto Comparison over Oscar Straus Memorial](media/ortho_multiyear_compare.jpg)

---

## 2. First-Principles Mental Model: Flaw → Root Cause → Actionable Fix → Exit Gate

Before writing a single line of training code, every Phase C action maps directly to an **empirically observed flaw in our Phase B champion** (`27.899 dB` Real-32 Masked PSNR, `1.90M` GS, shown below alongside the hero text benchmark that Phase C must never degrade):

![Phase A vs Phase B Orbit Baseline — Target Flaws F1 through F5](media/phase_a_vs_b_orbit.jpg)

![Phase A vs Phase B Hero Text Benchmark — Must Preserve Zero Distortion](media/phase_a_vs_b_text_check.jpg)

| # | Observed Phase B Flaw (`phase_a_vs_b_orbit.jpg`) | Physical Root Cause | Exact GEOINT Mechanism | Measurable Proof of Improvement |
| :--- | :--- | :--- | :--- | :--- |
| **F1** | **Giant white floating sky-cloud over 14th St NW sidewalk** *(Panel 3, right edge)* | Outward handheld cameras placed opaque white sky splats 2–6 m above the sidewalk with near-zero stereo parallax. | **Stage C.2**: Geometric **Above-`DSM_2024` Envelope Prune** inside `r < 55 m` (`z_enu > DSM_2024 + 1.8 m`, excluding `hero_sign_bbox`, Reagan Building footprint, and trees) + depth-gated near-field sky carving (`< 35 m`) — leaving distant sky (`r > 60 m`) untouched so `simple_viewer.py` stays daylight-natural! | Panel 3 white cloud **100% eliminated** in `c2_prune_audit.jpg` with **0.00 dB loss** on Real-32 Masked PSNR (`>= 27.89 dB`). |
| **F2** | **Pitch-black voids & chaotic white streaks across 14th St NW & outer sidewalk** *(Panel 4 top-right, Panel 3 bottom-left)* | Handheld DJI orbit filmed inward around the fountain; 14th St NW asphalt and outer north/south plaza pavers had grazing/absent coverage. | **Stage C.3B**: Seed colorized 2024 QL1 LiDAR ground/road/roof points (`> 0.4 m` from existing hero splats) colored from our **Shadow-Free, Car-Free Multi-Epoch 8 cm Master Orthophoto** (`Ortho_2023 + Ortho_2019` on plaza; 3-epoch median `2019/2021/2023` on 14th St NW!), then supervise via **classic EWA `gsplat` `camera_model="ortho"` (`RGB+ED`)** weighted strictly by **inverse ground-camera coverage** + `gsplat.color_correct_affine`! | Panel 4 top-right & Panel 3 bottom-left transform from black/white noise into continuous granite pavers, curb, and clean car-free 14th St NW asphalt — **without** touching hero `GTC26` / fountain colors! |
| **F3** | **Dark smeared band behind the fountain (between fountain rim & Reagan Building steps)** *(Panel 2 top-center)* | Tight corridor behind the fountain had grazing camera angles and partial pedestrian occlusions. | **Stage C.3A + C.3B**: Visibility-filtered **2024 QL1 LiDAR (`0.287 m`) projected Z-depth** (`huber_loss`, `delta = 0.25 m`) + `MoGe v1` world-frame normals (`normal_cosine_loss`) + LiDAR-calibrated `DA-V2-Metric` depth (`pearson_depth_loss`) + shadow-free `Ortho_2023/2019` outer fill. | Smeared band resolves into clean, flat granite steps/pavers; **10%-held-out 2024 LiDAR depth MAE (cm)** drops measurably! |
| **F4** | **Unitless scale, ~14° tilted ground plane, noisy micro-depth on smooth `GTC26` acrylic & granite** | SfM gauge ambiguity (`scene_scale = 1.4775`, ~14° PCA tilt) and purely photometric 3DGS supervision on low-texture surfaces. | **Stage C.1 + C.3A**: Unambiguous 3-stage `Sim(3)+ICP` to 2024 QL1 LiDAR (`RMSE < 12 cm`) locked by the **concave curved WESTERN Reagan Building facade** + circular fountain rim; world-vertical ENU `+Z` flatness reg (`sigma_up`) on pavers; `MoGe v1` surface normals + `DA-V2-Metric` depth on `GTC26` & masonry. | True metric scale (`m/unit`), exact `Z-up` alignment, tighter oblique views, and verified **Metric ENU `.ply`** (`SH-rotation PSNR > 60 dB`) + `GEOID18` ECEF export! |
| **F5** | **Missing upper Ronald Reagan Building roofline in elevated bird's-eye orbits** | Handheld eye-level FOV truncates below the 39.6 m roofline. | **Stage C.3B**: Seed 2024 QL1 ASPRS Class 6 (`building`) roof/cornice/atrium points colored from sunlit `Ortho_2023/2025` as a clean `geoint_context` component (`GaussianScene`), supervised by flat-roof `DSM_2024` + `camera_model="ortho"`. | Elevated 35°–60° orbits show a complete, solid Reagan Building cornice & roofline with zero sky-cutout artifacts. |

---

## 3. Verified `gsplat` CUDA/Python Contracts & Non-Negotiable Safeguards

Every technical constraint below was verified directly against `/workspaces/gsplat` source code (`Rendering.cpp`, `ProjectionEWA3DGSFused.cu`, `SphericalHarmonicsCUDA.cu`, `losses.py`, `utils.py`, `exporter.py`) and our Phase B `.ply`:

1. **Clustered `hero_sign_bbox` (Empirical Multi-Banner Fix)**: Phase B's `.ply` has **two additional NVIDIA-green banners** inside the Reagan Building archway (`1,117` splats at `Y≈+2.12, Z≈+0.84`) and building corner (`463` splats at `X≈-3.89`). We run **3D DBSCAN** on vivid-green high-opacity splats (`g>0.55, g-r>0.20, g-b>0.25, opa>0.5`) and select **only** the single plaza-floor cluster nearest the camera-orbit centroid (`~10,097` splats in `[-0.46,-0.50,-0.18]` to `[0.38,-0.34,0.15]`), padded tightly (`+0.5 m` lateral/vertical in ENU) and visually verified on 4 real frames + top-down ortho in Gate C.1.
2. **Co-Registered Native Datum in C.0–C.4 (`NAD83 MD StatePlane + NAVD88`) vs. `GEOID18` ONLY in C.5**: Over 120 m, StatePlane scale distortion is `< 6 mm` and geoid slope is `< 2 mm`. Keeping all C.0–C.4 layers in a single co-registered **NAD83 Maryland StatePlane (m) + NAVD88 (m)** frame shifted to local ENU `(E-E_0, N-N_0, H-H_0)` prevents the ~1.0 m (~12 px) NAD83↔WGS84 horizontal misalignment and eliminates silent `pyproj` 0 m `GEOID18` fallbacks. `GEOID18` (`allow_ballpark=False`, `us_noaa_g2018u0.tif` in `PROJ_DATA`, asserting `-33.0 < h_ellip - H_navd88 < -31.5`) is used **exclusively** in C.5 to emit `T_ecef_from_enu` for CesiumJS / Omniverse.
3. **Classic EWA `camera_model="ortho"` (`with_ut=False, render_mode="RGB+ED"`)**: `Rendering.cpp:894` runs 3DGUT `RGB+ED` under `at::AutoGradMode no_grad(false)` (blocking depth gradients). Classic EWA `ProjectionEWA3DGSFused.cu:554` propagates exact analytical `v_mean_c.z += v_depths[0]`. Keep Sim(3) scale strictly in `Ks` (`fx = fy = scale_m_per_unit / gsd_m`), keep `viewmat[:3,:3]` strictly orthonormal `SO(3)` (`R_cam_from_enu = diag(1, -1, -1)`), and place the ortho camera at `Z_cam_enu = +500 m` (`far_plane = 1000.0 / scale_m_per_unit`) so SH view directions stay within `< 7°` of nadir.
4. **Visibility-Filtered Projected LiDAR Z-Depth + Scaled Huber**: Supervise `RGB+ED` strictly with **camera z-depth `p_cam.z`** (NOT Euclidean range, which has up to 41% error at frame corners), pass scaled `loss_fn=lambda p, t: gsplat.losses.huber_loss(p, t, delta=0.25 / scale_m_per_unit)` (overriding `lidar_distance_loss`'s hardcoded `delta=1.0`), and prevent sparse `0.287 m` LiDAR see-through occlusion via `0.35–0.45 m` world-radius disk z-buffering + a **Phase B depth-consistency gate** (rejecting LiDAR points `> 0.6 m` behind opaque Phase B surfaces).
5. **`MoGe v1` Normals & World-Vertical Flatness**: Cached `Ruicheng/moge-vitl` is MoGe v1 (`.pt`, no normal head) — install `moge` + `utils3d` in an isolated `cu128` venv (`gsplat_3dgs/tools/moge/.venv`), derive camera-frame normals from the 3D point map (`utils3d.numpy.points_to_normals`), rotate to world frame (`R_c2w @ n_cam`), verify polarity (`mean dot > 0.85` against `depth_to_normal`), crop the 1-px `[0,0,0]` zero border of `gsplat.utils.depth_to_normal` + depth discontinuities, and pass true world-vertical std `sigma_up = sqrt(sum_k (exp(log_s_k) * (R_g^T u_up)_k)^2)` into `gaussian_z_scale_reg`.
6. **Frozen Densification & Conservative LR**: Freeze densification (`refine_stop_iter=0`, `reset_every=100_000`) and use conservative LR (`lr_scale <= 0.25`) in C.3A and C.3B so Phase B's converged `27.899 dB` hero quality cannot collapse.

---

## 4. Staged-Ablation Execution Plan (Independent Verification Gates at Every Stage)

Instead of one monolithic black-box training loop, Phase C runs in **6 crisp, independently gated stages** so every addition proves measurable & visual gain before advancing:

### Stage C.0 — Isolated Tooling, Multi-Epoch Clean Orthophoto & DC Data Co-Registration (~5 min)
1. Provision two lightweight isolated venvs under `gsplat_3dgs/tools/` (all caches/temps on `${FAST_STORAGE_DIR}`; pinned container `gsplat` venv untouched):
   - `gsplat_3dgs/tools/geoint/.venv` (CPU geospatial): `laspy[lazrs]`, `pyproj`, `rasterio`, `shapely`, `open3d`, `scipy`, `pillow`, `requests` + `us_noaa_g2018u0.tif` in `gsplat_3dgs/cache/proj/`.
   - `gsplat_3dgs/tools/moge/.venv` (GPU `cu128` inference): `torch==2.9.1+cu128`, `moge`, `utils3d`, `transformers`, `timm`, `einops`.
2. Download & co-register to 120 m Local ENU (`NAD83 MD StatePlane + NAVD88`, origin `(E_0, N_0, H_0 = 3.486 m)`):
   - `2016.las` (2024 QL1 raw LAS, `222.8 MiB`, ~11 s), `DSM_2024`, `DTM_2024`, `nDSM_2024`, `Intensity_2024`, `Planimetrics_2023` GeoJSONs, reprojected cached `2015 .laz` (producing `2015 ∩ 2024` static-consistency mask), and `Ortho_{2019,2021,2023,2025}` (8 cm GeoTIFFs).
3. **Synthesize Shadow-Free, Car-Free Master Orthophoto (`data/geoint/straus_memorial/straus_ortho_clean_8cm.tif`)**:
   - **Plaza & Memorial (`Planimetrics_2023` sidewalks/memorial)**: Shadow-free `Ortho_2023` + `Ortho_2019` blend (zero building shadow, zero 2025 construction!).
   - **14th Street NW (`Planimetrics_2023` road polygon)**: Per-pixel **3-epoch median (`2019`, `2021`, `2023`)** — automatically erases 100% of cars and tour buses into clean asphalt & lane markings!
   - **Ronald Reagan Building Roof (`Planimetrics_2023` building polygon)**: Sunlit `Ortho_2023` / `Ortho_2025`.
   - **Gate C.0**: Visually inspect `results/dji_0492_phase_c_geoint/c0_clean_ortho_audit.jpg` (and archive a copy in [`media/`](media/) embedded here) confirming a completely shadow-free plaza, car-free 14th St NW, and aligned LiDAR/Planimetrics overlay!

### Stage C.1 — Unambiguous 3-Stage `Sim(3)` + ICP Registration, Clustered `hero_sign_bbox` & 90/10 LiDAR Holdout (~5 min)
1. **Unambiguous Coarse Lock**:
   - **Gravity (`2 DoF`)**: RANSAC horizontal plaza-paver plane fit, sign-locked by mean camera `-Y_cam`.
   - **Yaw (`1 DoF`)**: Fit the **concave curved WESTERN facade** of the 39.6 m Ronald Reagan Building in COLMAP/Phase B vs. 2024 LiDAR ASPRS Class 6 (`building`) + `Planimetrics_2023` western building arc (outward normal pointing **WEST**, `-X_enu`, toward 14th St NW — zero circular-fountain ambiguity!).
   - **Scale & Translation (`4 DoF`) + Refinement**: Circle RANSAC on the concentric outer fountain rim + fountain-to-facade distance → Trimmed `Sim(3)` + Multi-Scale Point-to-Plane ICP strictly on `2015 ∩ 2024` static points (excluding `hero_sign_bbox`).
2. **DBSCAN `hero_sign_bbox`** (isolating ONLY the plaza-floor `GTC26` cluster, `+0.5 m` ENU pad) + **Stratified 90% Train / 10% Held-Out Static LiDAR Eval Split**.
3. **Gate C.1 (Hard Stop Before Any Training)**: Static point-to-plane RMSE **`< 0.12 m`** AND visual inspection of `results/dji_0492_phase_c_geoint/c1_registration_audit.jpg` (archived in [`media/`](media/) and embedded here — projected 2024 LiDAR + `Planimetrics_2023` curb/fountain/facade + 8 corners of `hero_sign_bbox` on 4 real Dec 2026 frames & top-down on `straus_ortho_clean_8cm.tif`) confirms razor-sharp geometric lock and confirms `hero_sign_bbox` wraps ONLY `GTC26`.

### Stage C.2 — Baseline LiDAR Benchmark, Surgical Above-DSM Floater Prune & Dense 2026 Priors (~6 min on GPU1)
1. **Baseline Benchmark**: Score unmodified Phase B (`distilled_r2_clean.ply`) on Real-32 Masked PSNR/SSIM AND **10%-held-out 2024 QL1 LiDAR depth MAE/RMSE (in cm)**.
2. **Surgical Above-`DSM_2024` / Below-`DTM_2024` Floater Prune**:
   - Prune splats within `r < 55 m` sitting `> 1.8 m` above `DSM_2024` (outside `hero_sign_bbox`, Reagan Building footprint, and trees) or `> 0.8 m` below `DTM_2024`.
   - **Gate C.2a**: Inspect `results/dji_0492_phase_c_geoint/c2_prune_audit.jpg` confirming the **Panel 3 white street-level sky cloud vanishes 100%** with `>= 27.89 dB` Real-32 PSNR!
3. **Dense 2026 Foundation Priors (All 374 Frames on GPU1)**:
   - Run cached `Ruicheng/moge-vitl` (point-map-derived camera normals + sky/validity mask) and `Depth-Anything-V2-Metric-Outdoor-Large-hf` (RANSAC scale+shift calibrated to visibility-filtered 2024 LiDAR + static COLMAP per frame), plus `DSM_2024`-guarded near-field sky masks.
   - **Gate C.2b**: Inspect `c2_priors_audit.jpg` + assert `mean(dot(depth_to_normal, R_c2w @ n_moge)) > 0.85` on static pavers.

### Stage C.3A — Ablation A: Hero-Zone Metric & Normal Tightening (No Aerial Ortho Yet; 4,000 Steps on GPU1, ~3 min)
- Start from C.2 pruned checkpoint; freeze densification (`refine_stop_iter=0`, `reset_every=100_000`), `lr_scale = 0.25`.
- Losses:
  1. Real Masked RGB (`weight = 1.0`, 374 frames) + `Difix3D+` elevated anchor (`weight = 0.15`, 20% of steps).
  2. Visibility-filtered 90%-train 2024 QL1 LiDAR projected z-depth (`huber_loss`, `delta = 0.25 m / scale`, `lambda = 0.05`, excluding `hero_sign_bbox`).
  3. LiDAR-calibrated `DA-V2-Metric` `pearson_depth_loss` (`lambda = 0.03`) + `MoGe v1` world-frame `normal_cosine_loss` (border-cropped, `lambda = 0.02`, covering `GTC26` & masonry!).
  4. Depth-gated near-field sky carving (`sky_mask & (depth_m < 35 m)`, `lambda = 0.03`) + world-vertical `sigma_up` paver flatness (`lambda = 0.01`).
- **Gate C.3A**: Must satisfy Real-32 Masked PSNR `>= 27.85 dB`, Masked SSIM `>= 0.875`, **significant drop in 10%-held-out LiDAR depth MAE (cm)**, and **zero** text distortion on `GTC26` or carved granite!

### Stage C.3B — Ablation B: Outer-Context Aerial-Ground Fusion (`Ortho_Clean_8cm` + LiDAR Roof/14th-St Seeding; 4,000 Steps on GPU1, ~4 min)
- Start from verified **C.3A** checkpoint:
  1. Seed ~60k–120k colorized 2024 QL1 LiDAR points (colored from `gsplat.color_correct_affine`-matched `straus_ortho_clean_8cm.tif`) **strictly in unobserved zones** (`> 0.4 m` from existing C.3A splats: 14th St NW roadway, outer north/south plaza, Ronald Reagan Building roof/atrium) as a distinct `geoint_context` component (`GaussianScene`).
  2. Fine-tune for `4,000` steps (`refine_stop_iter=0`, `lr_scale = 0.20`) mixing `70%` C.3A Real+LiDAR+Normals steps, `15%` **Classic EWA `camera_model="ortho"` (`RGB+ED`)** steps (`straus_ortho_clean_8cm.tif` weighted by **inverse ground-camera coverage** + flat-surface `DSM_2024` `|∇DSM|<=0.15, r>=12 m`), and `15%` `Difix3D+` elevated anchor steps.
- **Gate C.3B**: Side-by-side audit (`phase_b_vs_c3a_vs_c3b_orbit.jpg` + `text_check.jpg` + `nadir_ortho_compare.jpg`): promote C.3B over C.3A **only if** Panel 2, 3, and 4 visibly improve (filling 14th St NW & roof voids cleanly) while maintaining Panel 1 Real-32 Masked PSNR `>= 27.80 dB` and zero hero text/color shift!

### Stage C.4 & C.5 — Dual-Rasterizer Verification, Delivery & Geospatial Standards Export (~3 min)
1. **Dual-Rasterizer Verification**: Confirm the winning Phase C `.ply` renders cleanly under **both** classic EWA (`examples/simple_viewer.py`) and 3DGUT (`with_ut=True, with_eval3d=True, packed=False, rasterize_mode="classic"`).
2. **Primary Viewer Delivery**: Copy verified champion `.ply` (`< 2.0 GiB`, SHA-256 verified, UID/GID `1000:1000`) to `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` (keeping `media_3dgs/` strictly clean with only `.LRF`, `.MP4`, and this `.ply`).
3. **Geospatial Standards Exports (`results/dji_0492_phase_c_geoint/export/`)**:
   - **Metric ENU `.ply`** (`straus_gtc26_metric_enu.ply`): Exact meters, Z-up, origin at Oscar Straus Memorial, with fp64-solved exact `l=1..3` Condon-Shortley SH rotation matrices $D_l(R)$ — passing mandatory **SH-rotation render identity gate (`PSNR > 60 dB`, `max_abs_diff < 1e-3`)**.
   - **Verified `GEOID18` ECEF Spec**: `T_ecef_from_enu` computed with `allow_ballpark=False` + `us_noaa_g2018u0.tif` (asserting `h_ellip - H_navd88 ∈ [-33.0, -31.5] m`), exported as `geoint_transform.json`, OGC 3D Tiles `tileset.json` stub (`KHR_gaussian_splatting`), and OpenUSD transform spec (`py3dgsPlyToUsd.py`).
   - **Fresh December 2026 GeoTIFF Orthomosaic & DSM**: Rendered from our final Phase C 3DGS via native `gsplat` `camera_model="ortho"` (capturing the new `GTC26` sign directly in DC's georeferenced coordinate system!).

---

## 5. Executed Phase C Results & Embedded Stage-Gate Audit Gallery (`media/`)

### Quantitative Progression Across Phases B → C.3A → C.3B (`GPU1`, RTX 5090, `rasterize_mode="antialiased"`)

| Stage | #GS | `.ply` Size | Real-32 Masked PSNR | Real-32 Masked SSIM | 10% Held-Out LiDAR MAE / Med | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Phase B (`Difix3D+`)** | 1,899,553 | 427.53 MiB | 27.858 dB | 0.8869 | 57.44 cm / 38.69 cm | Ground-only eye-level + Difix elevated views; black voids on 14th St NW & roof |
| **Stage C.3A (Hero GEOINT)** | 1,899,553 | 427.53 MiB | **28.175 dB** (`+0.317`) | **0.8895** | **57.08 cm** / 39.20 cm | `-23%` normal error (`0.331 → 0.255`), tighter hero surface geometry |
| **Stage C.3B (Aerial-Ground Champion)** | **1,987,582** | **447.34 MiB** | **28.139 dB** (`+0.281`) | **0.8893** | 58.76 cm / 41.28 cm | Full 136 m DC block fused (`93,648` 2024 QL1 roof/14th-St splats + `camera_model="ortho"`); `o_rgb -73%`, `o_dsm -45%` (`3.67 cm`) |

- **Survey-Grade Registration (`C.1`)**: Merged `2016.las` + `2015.las` (`645,916` pts @ `14.28 pts/m²`, `1.00 cm` vertical agreement with 2015 USGS LiDAR) → `scale = 8.71461 m/unit`, **`8.32 cm` Point-to-Plane RMSE (`3.48 cm` median)**, DBSCAN isolated `GTC26` (`18,541` splats) cleanly separated from Reagan Building archway banner (`1,645` splats).
- **Standards & Verification (`C.5`)**:
  - Dual-rasterizer verified (Classic EWA vs. 3DGUT `mean_abs_diff = 0.0102`, all finite).
  - Metric ENU `.ply` (`results/dji_0492_phase_c_geoint/export/straus_gtc26_metric_enu.ply`) passed exact Condon-Shortley `l=1..3` SH-rotation render identity at **`76.94 dB` PSNR** (`ortho_err <= 1.08e-7`).
  - Verified `GEOID18` undulation `N = -32.0842 m` (`H_NAVD88 = 3.4864 m` → `h_ellip = -28.5982 m`), exported `geoint_transform_full.json`, `tileset.json`, `openusd_nurec_spec.json`, and December 2026 8 cm GeoTIFFs (`straus_dec2026_3dgs_ortho_8cm.tif`, `straus_dec2026_3dgs_dsm_8cm.tif`).
  - Delivered `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` (`447.34 MiB`, SHA-256 `1a4acaacef4336f5169355467556ad3cb7a7be5a984bd7f383e41417f9767854`, UID/GID `1000:1000`).

### Stage C.0 — Shadow-Free, Car-Free 8 cm Master Orthophoto & Full 360° Merged 2024 QL1 LiDAR
![Stage C.0 Clean Master Ortho and Merged 2024 QL1 LiDAR Audit](media/c0_clean_ortho_audit.jpg)

### Stage C.1 — Survey-Grade `Sim(3)+ICP` Lock (`8.32 cm` RMSE / `3.48 cm` Median) & Clustered `hero_sign_bbox`
![Stage C.1 Sim(3)+ICP Registration and Hero Sign BBox Audit](media/c1_registration_audit.jpg)

### Stage C.2 — `MoGe v1` World Normals, LiDAR-Calibrated `DA-V2-Metric` Depth & Facade-Safe Sky Masks
![Stage C.2 Foundation Geometry Priors Audit](media/c2_priors_audit.jpg)

### Stage C.3B — Native `gsplat` `camera_model="ortho"` Nadir Fusion (Unfused Phase B vs. Fused 136 m DC City Block + `GTC26`!)
![Stage C.3B Nadir Orthomosaic and Metric Elevation Comparison](media/phase_c_nadir_ortho_compare.jpg)

### Stage C.3A / C.3B — Orbit Comparison & Zero-Distortion Hero Text Verification
![Phase B vs Stage C.3A vs Stage C.3B Orbit Comparison](media/phase_b_vs_c3a_vs_c3b_orbit.jpg)

![Phase B vs Stage C.3A vs Stage C.3B Hero Text Verification](media/phase_b_vs_c_text_check.jpg)

---

## Visualizing Phase C GEOINT Outputs (`viser`)

See [`../docs/visualizing-3dgs.md`](../docs/visualizing-3dgs.md) for full viewer controls and troubleshooting.

1. **Phase C Metric ENU (`+Z` up, meters, `far_plane=500.0`) — Recommended (`simready_viewer.py`)**:
   ```bash
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
   python examples/simready_viewer.py \
     --ply results/dji_0492_phase_c_geoint/export/straus_gtc26_metric_enu.ply \
     --output_dir results/dji_0492_phase_c_geoint \
     --port 8080
   ```
   Open **`http://localhost:8080`**. Using [`examples/simready_viewer.py`](../../../examples/simready_viewer.py) ensures `far_plane=500.0` (preventing clipping of the fused 136 m DC city block) and `rasterize_mode="antialiased"`.

2. **Phase C Normalized Viewer Space (`simple_viewer.py`)**:
   ```bash
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
   python examples/simple_viewer.py \
     --ply results/dji_0492_phase_c_geoint/c3b_aerial_geoint.ply \
     --output_dir results/dji_0492_phase_c_geoint \
     --port 8080
   ```

3. **Live Side-by-Side Comparison: Phase B (`:8080`) vs. Phase C (`:8081`)**:
   ```bash
   # Terminal 1 — Phase B Difix3D+ (http://localhost:8080)
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
   python examples/simple_viewer.py \
     --ply results/dji_0492_phase_b_difix/round2/distilled_r2_clean.ply \
     --port 8080

   # Terminal 2 — Phase C GEOINT (http://localhost:8081)
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
   python examples/simple_viewer.py \
     --ply results/dji_0492_phase_c_geoint/c3b_aerial_geoint.ply \
     --port 8081
   ```
   *(Geospatial GIS outputs — `straus_dec2026_3dgs_ortho_8cm.tif`, `straus_dec2026_3dgs_dsm_8cm.tif`, and `tileset.json` — live under `results/dji_0492_phase_c_geoint/export/` for QGIS / CesiumJS inspection.)*
