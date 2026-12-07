# Phase C Master Plan: Multi-Source GEOINT Fusion for NVIDIA GTC DC 2026 Sign 3DGS (Oscar Straus Memorial, Washington, DC)

- **Status**: Multi-Agent Audited (`Domain/API Reviewer` + `Adversarial Critic`) & Ready for Execution (Post-Phase B Champion: `27.899 dB` Real-32 Masked PSNR, `1.90M` GS, `427.53 MiB`)
- **Parent Plan**: [`Nvidia_GTC-DC-2026_plan.md`](Nvidia_GTC-DC-2026_plan.md)
- **Baseline & Progress Report**: [`../notes/Nvidia_GTC-DC-2026-3dgs-report.md`](../notes/Nvidia_GTC-DC-2026-3dgs-report.md)
- **Authoritative Site Anchor**: **Oscar Straus Memorial** (14th St NW / Ronald Reagan Building Plaza, Federal Triangle, Washington, DC 20230)
  - WGS84 Centroid (Local ENU Origin): **`38.8938362° N, -77.0316168° E`** (OSM `way/553142979`)
  - UTM Zone 18N: `E = 323,808.25 m`, `N = 4,306,957.37 m`
  - Verified Plaza Bare-Earth Datum (DC 2024 Hydro-DTM): `H_NAVD88 = 3.486 m` (`DSM = 3.84 m` at Memorial, `42.73 m` on Ronald Reagan Building roof)
- **Hardware & Storage**:
  - **GPU1** (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`): NVIDIA GeForce RTX 5090 (32 GB, `sm_120`) — primary training & `MoGe` / `Depth-Anything-V2` inference
  - **GPU0** (`CUDA_VISIBLE_DEVICES=0`): NVIDIA RTX PRO 6000 Blackwell (98 GB, `sm_120`) — optional parallel ablations / high-res normal+depth batching
  - **Working Storage**: Repo-relative symlinks `data/`, `results/`, and `gsplat_3dgs/` (`${FAST_STORAGE_DIR}`, `2.4 TB` free) for all GEOINT data, isolated venvs (`gsplat_3dgs/tools/`), caches (`HF_HOME`, `TORCH_HOME`, `UV_CACHE_DIR`, `PIP_CACHE_DIR`, `PROJ_DATA`, `TMPDIR`), and outputs (`results/dji_0492_phase_c_geoint/`). The container's pinned `gsplat` virtual environment remains **100% untouched**.
  - **Delivery Policy**: Only the final visually & metrically verified `.ply` (`< 2.0 GiB`, SHA-256 verified, UID/GID `1000:1000`, staged outside `media_3dgs/`) updates `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply`; georeferenced ENU/ECEF metadata, OpenUSD / OGC 3D Tiles specs, and derived GeoTIFFs stay under `results/dji_0492_phase_c_geoint/export/`.

---

## 1. Research Synthesis: NVIDIA + Nerfstudio (`gsplat`) & SOTA GEOINT 3DGS

### 1.1 Capabilities Already Landed in This `gsplat` Checkout (NVIDIA + Nerfstudio `[NV]` Commits)
Auditing [`gsplat/rendering.py`](../../../gsplat/rendering.py), [`gsplat/losses.py`](../../../gsplat/losses.py), [`gsplat/sensors/`](../../../gsplat/sensors/), [`gsplat/scene/`](../../../gsplat/scene/), [`examples/av_trainer.py`](../../../examples/av_trainer.py), and recent `git log` commits (`#1003`–`#1062`) confirms that core NVIDIA-contributed multi-sensor primitives are **already compiled and available on our Blackwell `sm_120` runtime**:

| Built-In `gsplat` Capability | Source Location & Commit | Direct Phase C GEOINT Use |
| :--- | :--- | :--- |
| **Native Orthographic Camera (`camera_model="ortho"`)** | [`gsplat/rendering.py`](../../../gsplat/rendering.py) (`#1023`, `OrthographicCameraModel` in both classic EWA & 3DGUT) | Supervise our 3DGS directly with the **2025 DC 8 cm Aerial Orthophoto** (`RGB`) + **2024 QL1 LiDAR DSM** (`ED`) via **classic EWA `camera_model="ortho", with_ut=False, render_mode="RGB+ED"`** (full analytical `v_mean_c.z` depth gradients in `ProjectionEWA3DGSFused.cu:554`)! |
| **3DGUT (`with_ut=True, with_eval3d=True`) & Arbitrary Per-Pixel World Rays (`rays=[..., C, H, W, 6]`)** | [`gsplat/rendering.py`](../../../gsplat/rendering.py) (`#1019`, `#1050`) | Enables non-spinning airborne LiDAR ray casting (`render_mode="Ed"` / `"RGB-Ed"`, `packed=False, rasterize_mode="classic"`) and custom pushbroom/RPC/oblique aerial geometry. *(Note: in 3DGUT, `RGB+ED` runs under `no_grad` at `Rendering.cpp:894`, so depth training uses classic EWA `RGB+ED` or 3DGUT along-ray `RGB-Ed`.)* |
| **Built-In Color Alignment (`gsplat.color_correct_affine`) & Normals (`gsplat.utils.depth_to_normal`)** | [`gsplat/__init__.py`](../../../gsplat/__init__.py), [`gsplat/utils.py`](../../../gsplat/utils.py) | Built-in affine RGB color matching for Stream 3 (`Ortho_2025` → Dec 2026 lighting) and world-frame depth-gradient normals (`camtoworlds`, 1-px zero border masked out) for `normal_cosine_loss`. |
| **Built-In LiDAR, Depth, Normal & Geometry Losses** | [`gsplat/losses.py`](../../../gsplat/losses.py) | `lidar_distance_loss`, `huber_loss`, `lidar_intensity_loss`, `lidar_background_loss`, `pearson_depth_loss`, `depth_l1_loss`, `normal_cosine_loss`, `reduce_mean`, `gaussian_z_scale_reg`, `out_of_bound_loss`, `masked_l1`, `masked_ssim`. |
| **Extra Signals (`extra_signals`) & Multi-Component `GaussianScene`** | [`gsplat/rendering.py`](../../../gsplat/rendering.py), [`gsplat/scene/components/gaussian_scene.py`](../../../gsplat/scene/components/gaussian_scene.py) | Partition splats into explicit `["ground_hero", "geoint_context"]` components (before optimizer creation) and optionally supervise 4-band NIR / LiDAR intensity without polluting RGB `.ply` channels. |
| **64-Bit Intersections (`#1054`), Sparse Rasterizer (`#1025`), PPISP (`#1003`)** | [`gsplat/cuda/_wrapper.py`](../../../gsplat/cuda/_wrapper.py), [`examples/simple_trainer.py`](../../../examples/simple_trainer.py) | Scales cleanly to multi-million-Gaussian urban blocks, supports sparse LiDAR pixel supervision (`rasterize_to_pixels_sparse`), and aligns cross-sensor exposure if needed. |

**Broader NVIDIA Geospatial & Physical AI Interoperability Target**:
- **OpenUSD Particle Fields / Omniverse NuRec** (`py3dgsPlyToUsd.py`): Consumes metric-scale standard `.ply` splats for RTX path-traced shadows, reflections, and Isaac Sim robotics simulation.
- **Cesium / OGC 3D Tiles (`KHR_gaussian_splatting` / `.spz`) & NVIDIA GeoNeMo (`cuGeo` + Overture Maps)**: Consumes ECEF/ENU-georeferenced metric splats with verified `GEOID18` vertical anchoring.

### 1.2 SOTA Literature & Open-Source Codebases Informing Our Architecture (2024–2026)

| Paper / Codebase | Core Mechanism | How We Adopt It in Phase C |
| :--- | :--- | :--- |
| **Horizon-GS** (CVPR 2025, `InternRobotics/HorizonGS`) & **UC-GS** (BMVC 2025, `SainingZhang/UC-GS`) | Cross-view **aerial-to-ground** 3DGS fusion with cross-view uncertainty weighting so downward aerial imagery fills roofs/perimeters without corrupting ground-level facades or lighting. | Weight our `camera_model="ortho"` (`Ortho_2025`) loss by **inverse ground-observation confidence** + `gsplat.color_correct_affine` color alignment, so ground-observed pavers keep 100% Dec 2026 lighting while outer-plaza/roof gaps get crisp 8 cm aerial texture. |
| **LI-GS** (2025), **LiDGS** (JAG 2025), **SplatAD** (CVPR 2025), **Gaussian-LIC2** (IJRR 2025), **GSFusion** (2025) | Metric **LiDAR-guided initialization, surface-plane anchoring, ray-carving, and empty-space opacity suppression** to prevent outdoor floaters and ground drift. | Register Phase B 3DGS to March 2024 QL1 LiDAR (`Sim(3)` + multi-scale ICP), enforce **visibility-filtered LiDAR depth + flat-surface DSM elevation**, flatten ground splats along world ENU `+Z`, and geometrically prune above-DSM street-level sky clouds. |
| **MoGe** (CVPR Oral, `microsoft/MoGe`) & **DN-Splatter** (`maturk/dn-splatter`) & **Depth Anything V2** | Dense monocular **metric depth + surface normal priors** on every ground view. | Bridges the **2024/2025 GEOINT → Dec 2026 temporal gap**: supervises the temporary `GTC26` sign, bronze statues, water basin, and carved granite using cached `Ruicheng/moge-vitl` (point-map-derived normals) + `Depth-Anything-V2-Metric-Outdoor-Large-hf` depth (`pearson_depth_loss` + `normal_cosine_loss`). |
| **EOGS / EOGS++** (`gardiens/EOGS2`) | Earth-observation orthographic/affine photogrammetry inside 3DGS with shadow/illumination awareness. | Formalizes our nadir `camera_model="ortho"` camera matrix (`K_ortho`, orthonormal `SO(3)` `viewmat`) directly from GeoTIFF affine transforms (`rasterio` bounds + CRS). |

---

## 2. Live-Verified Multi-Source GEOINT Data Stack (Oscar Straus Memorial)

All 7 data sources below were **live-probed and verified public, unauthenticated, and unredacted** over **`38.8938362° N, -77.0316168° E`** (zero Secret Service LiDAR redaction at either the Oscar Straus Memorial or Ronald Reagan Building):

| Layer | Authoritative Source & Live-Verified Endpoint / Path | Native Specs & Resolution | Status | Primary Supervision Target |
| :--- | :--- | :--- | :--- | :--- |
| **G1. 2024 QL1 Classified LiDAR (Raw LAS 1.4)** | DC OCTO `https://imagery.dcgis.dc.gov/dcgis/rest/services/Lidar/Classified_LAS_2024/ImageServer` — **Tile `2016.las`** (`OBJECTID=120`, `222.8 MiB`, `7,787,464` pts, flown Mar 1, 2024) | `0.287 m` spacing (**~12.2 pts/m²**), `NAD83(HARN) MD StatePlane (EPSG:2804)` + `NAVD88 Geoid18 (EPSG:5703)` | **HTTP 200 Verified** (`~20 MB/s`, ~11 s download) | Metric `Sim(3)+ICP` ground truth (90% train / 10% held-out eval split), static plaza/fountain/facade depth, roof seed splats |
| **G2. 2024 QL1 DSM / Hydro-DTM / nDSM / Intensity** | DC OCTO `Lidar/{DSM_2024,Hydro_Enforced_DTM_2024,nDSM_2024,Intensity_2024}/ImageServer/exportImage` | `1.0 m` Float32 GeoTIFF (`Straus DSM=3.84 m, DTM=3.486 m`; `Reagan Roof DSM=42.73 m, nDSM=39.584 m`) | **HTTP 200 Verified** | Flat-surface nadir orthographic elevation (`ED`, slope-masked `|∇DSM|<=0.15`, `r>=12 m`), above-DSM sky-cloud & sub-DTM floater pruning envelope |
| **G3. 2025 3-Inch Aerial Orthophoto (4-Band RGB+NIR)** | DC OCTO `Ortho/Ortho_2025/ImageServer/exportImage` (flown **March 27, 2025**) | **`0.08 m` (8 cm / 3-inch)** 4-band RGB+NIR (`EPSG:26985`) | **HTTP 200 Verified** | Native classic EWA `camera_model="ortho"` nadir supervision on outer plaza & roofs + RGB colorization of LiDAR roof/perimeter points + NIR vegetation/water mask |
| **G4. 2015 USGS 3DEP NCR LiDAR (Cross-Check)** | Cached at `data/geoint/USGS_LPC_Sandy_Supplemental_NCR_VA_MD_DC_QL2_LiDAR_18SUJ322306.laz` (`68 MB`, `16.1M` pts) | `7.16 pts/m²`, UTM 18N (`X∈[322500,324000]`, `Y∈[4306500,4308000]`, verified contains Straus Memorial) | **Already Cached** | Multi-epoch (2015∩2024) static-structure stability mask (`|z_2024 - z_2015| < 0.25 m`) for registration & independent depth validation |
| **G5. DC Planimetrics 2023 + OSM `way/553142979`** | DC GIS `maps2.dcgis.dc.gov/.../DCGIS_DATA/Planimetrics_2023/MapServer` (Layers `1` Buildings incl. `FEATURECODE 2010: Memorial`, `3` Curbs, `4` Geodetic Control Points, `10` Roads, `11` Sidewalks, `14` Waterbodies) | Survey-grade vector polygons | **Live Verified** | Unambiguous Reagan Building eastern-wall azimuth for yaw lock, semantic zoning (`memorial`, `plaza`, `reagan_building`, `street`), clean bounding clip |
| **G6. Foundation Monocular Geometry (`MoGe v1` + `DA-V2-Metric` + `DepthPro`)** | Cached in `gsplat_3dgs/cache/hf/hub/` (`Ruicheng/moge-vitl` [MoGe v1 `.pt`, 3D point map + validity/sky mask], `depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf` [HF `transformers`], `apple/DepthPro`) | Full `1893×1065` per-frame depth, sky/validity mask, and point-map-derived **surface normals** (or optional `Ruicheng/moge-2-vitl-normal`) on all 374 Dec 2026 frames | **Already Cached** | Bridges **2024/2025 → Dec 2026 temporal gap**: supervises temporary `GTC26` sign, bronze statues, granite carvings, and fountain surface normals |
| **G7. Depth-Gated Near-Field Sky Mask (Per-Frame Dec 2026)** | Derived from `MoGe` validity/sky mask + `DA-V2` far-plane, gated against `DSM_2024` building silhouettes | `1893×1065` binary sky mask paired with `< 35 m` near-field depth gate | Computed in C.2 | Surgically carves near-field floating white sky cards (`r < 35 m`) without blacking out distant daylight sky in `simple_viewer.py` or hurting Real-32 Masked PSNR |

---

## 3. Audited GEOINT Traps & Engineered Safeguards (All Reviewer Findings Resolved)

| Trap (Audited) | Failure Mode if Ignored | Engineered Safeguard in Phase C |
| :--- | :--- | :--- |
| **1. Multiple NVIDIA-Green Banners (`hero_sign_bbox` Trap)** | Probing Phase B `.ply` revealed **two additional bright green banners** inside the Ronald Reagan Building entrance archway (`1,117` splats at `Y≈+2.12, Z≈+0.84`) and corner (`463` splats at `X≈-3.89`). A naive green bbox + `1.5 m` pad swallows the entire fountain and archway! | Run **3D DBSCAN / connected-component clustering** on vivid-green high-opacity splats and select **only** the single dense cluster nearest the plaza floor & camera-orbit centroid (`~10,097` splats in `|X|<1, Y<0.5`). Apply a tight metric pad (`+0.5 m` lateral/vertical) and verify by projecting its 8 corners onto 4 real frames + `Ortho_2025` in Gate C.1! |
| **2. Black-Sky Viewer & PSNR-Crash Trap (`sky_opacity_loss`)** | `examples/gsplat_viewer.py:38` uses black background `(0,0,0)`, real eval masks keep `~6.1%` bright sky pixels, and the residual white blob in Phase B Panel 3 is a **near-field street-level floating sky card (~2–6 m height over 14th St NW)**, not distant sky. Global `alpha -> 0` on sky turns the sky pitch-black and crashes Real-32 PSNR by `4–8+ dB`! | **Kill the street-level blob geometrically first**: prune splats within `r < 55 m` that sit `> 1.5–2.0 m` above `DSM_2024` (outside `hero_sign_bbox` & building/tree footprints). During training, restrict any sky opacity penalty strictly to **near-field depth-gated illegal sky cards** (`sky_mask & (rendered_depth_m < 35.0)`), leaving distant sky (`r > 60 m`) intact! |
| **3. `GEOID18` Silent Ballpark Fallback & ~1.0 m NAD83↔WGS84 Shift** | PyPI `pyproj` omits `us_noaa_g2018u0.tif` (`PROJ_NETWORK=OFF`) and silently returns a `0.0 m` vertical shift; mixing NAD83 StatePlane and WGS84 across layers introduces a ~1.0 m (~12 px) horizontal offset between `2016.las` and `Ortho_2025`! | **Decouple C.0–C.4 local ENU from WGS84 completely**: keep ALL C.0–C.4 layers (`2016.las`, `DSM/DTM`, `Ortho_2025`, `Planimetrics_2023`, and explicitly reprojected 2015 `.laz`) in a single co-registered **NAD83 Maryland StatePlane (m) + NAVD88 (m)** frame → local metric ENU `(E-E_0, N-N_0, H-H_0)` (over 120 m, scale distortion `< 6 mm`, geoid slope `< 2 mm`). Restrict `GEOID18` (`allow_ballpark=False`, `us_noaa_g2018u0.tif` in `PROJ_DATA`, asserting `-33.0 < h_ellip - H_navd88 < -31.5`) strictly to **C.5 ECEF / 3D Tiles export**! |
| **4. Circular Fountain 360°/180° Yaw Ambiguity** | The Oscar Straus fountain is radially symmetric (concentric circular basins) with symmetric flanking statues — naive ICP can lock 90°/180° rotated! | Deterministic **3-stage coarse alignment** before ICP: (1) Gravity `+Z` via plaza-paver plane RANSAC + mean camera `-Y_cam`; (2) **Unambiguous yaw** via the 39.6 m-tall **Ronald Reagan Building eastern wall plane** (normal pointing into open plaza/14th St NW) aligned to `Planimetrics_2023` building edge azimuth (`< 5°` error); (3) Scale & `(t_x, t_y)` via outer fountain rim circle RANSAC + fountain-to-wall distance → Trimmed `Sim(3)` + Multi-Scale Point-to-Plane ICP on `2015∩2024` static points. |
| **5. Sparse LiDAR See-Through Occlusion + Z-Depth vs. Range + Huber `delta=1.0`** | At `0.287 m` spacing (~70 px gaps at 5 m), 1-px z-buffering lets background LiDAR pierce foreground stonework; `RGB+ED` is camera z-depth (`p_cam.z`), NOT Euclidean range (up to 41% error at corners); `lidar_distance_loss("huber")` hardcodes `delta=1.0` (~11 m in norm units)! | Project LiDAR with **surface-aware visibility filtering** (world-radius `0.35–0.45 m` disk splatting / coarse Open3D occlusion mesh + **Phase B depth-consistency gate** rejecting LiDAR points `> 0.6 m` behind opaque Phase B surfaces); supervise `RGB+ED` with **camera z-depth `p_cam.z`** in norm units; pass scaled callable `loss_fn=lambda p, t: gsplat.losses.huber_loss(p, t, delta=0.25 / scale_m_per_unit)`. |
| **6. `1.0 m` DSM Aliasing + 3DGUT `no_grad` + `DefaultStrategy` Instability** | `1.0 m` `DSM_2024` smears sub-decimeter fountain rims/statues; 3DGUT `RGB+ED` runs under `no_grad` (`Rendering.cpp:894`); feeding `2048×2048` ortho steps into `DefaultStrategy` or running `reset_every` breaks Phase B's `27.899 dB` convergence! | Mask out ALL high-slope DSM cells (`|∇DSM_2024| > 0.15 m/m`) AND the dense monument core (`r < 12 m`) so `DSM_2024` supervises flat outer plaza/roofs only. Run Stream 3 ortho in **classic EWA** (`with_ut=False, with_eval3d=False, render_mode="RGB+ED"`, full `v_mean_c.z` gradients) **after** upfront above-DSM floater pruning. **Freeze densification** (`refine_stop_iter=0`, `reset_every=100_000`) with conservative LR (`<= 0.25–0.30×`) and keep all training in normalized COLMAP space (`scene_scale = 1.4775`). |
| **7. `MoGe` Frame/Border Mismatch & Local vs. World Z-Scale** | Cached `Ruicheng/moge-vitl` is MoGe v1 (`.pt`, needs `moge` pip pkg, no normal head); `depth_to_normal` outputs world-frame normals with a 1-px `[0,0,0]` border; `gaussian_z_scale_reg` penalizes local axis `2`, not ENU `+Z`! | Install `moge` + `utils3d` in isolated venv (deriving normals from MoGe v1's 3D point map), rotate `MoGe` camera normals into world frame (`R_c2w @ n_cam`), assert outward sign polarity, mask out `[1:-1, 1:-1]` + depth discontinuities, and pass world-vertical std `sigma_up = sqrt(sum_k (exp(log_s_k) * (R_g^T u_up)_k)^2)` into `gaussian_z_scale_reg`. |

---

## 4. Phased Execution Plan (Steps C.0 – C.5)

### Step C.0 — Isolated Geospatial Tooling & Authoritative DC Data Acquisition (~5 min)
1. **Isolated Tooling (Zero `/opt/venv` Mutation; All Caches on `${FAST_STORAGE_DIR}`)**:
   - Export `TMPDIR`, `UV_CACHE_DIR`, `PIP_CACHE_DIR`, `HF_HOME`, `TORCH_HOME`, and `PROJ_DATA` onto `gsplat_3dgs/{tmp,cache/...}` before installing anything.
   - **Pure-CPU Geospatial Venv (`gsplat_3dgs/tools/geoint/.venv`)**: Install `laspy[lazrs]`, `pyproj`, `rasterio`, `shapely`, `open3d`, `scipy`, `pillow`, `requests` (and fetch `us_noaa_g2018u0.tif` into `gsplat_3dgs/cache/proj/` for C.5 ECEF export).
   - **GPU Foundation Depth/Normal Inference**: Add `moge` (`git+https://github.com/microsoft/MoGe.git`), `utils3d`, `transformers`, `timm`, `einops` into a dedicated `cu128` venv (`gsplat_3dgs/tools/moge/.venv`, pinned `torch==2.9.1+cu128 --index-url https://download.pytorch.org/whl/cu128` so PyPI never pulls incompatible CUDA wheels).
2. **Download & Co-Register DC GEOINT Layers to 120 m Radius Around Oscar Straus Memorial (`data/geoint/straus_memorial/`)**:
   - All C.0–C.4 layers share the exact **NAD83 Maryland StatePlane (m) + NAVD88 (m)** datum shifted to Local Metric ENU origin `(E_0, N_0, H_0 = 3.486 m)`:
   - **G1**: Download DC OCTO 2024 QL1 raw LAS tile `2016.las` (`222.8 MiB`, ~11 s) → clip to 120 m radius → filter ASPRS classes (`2=ground, 6=building, 1=unclassified monument/fountain`, drop noise `7/18`) → save `straus_lidar_2024_enu.ply` & `.npz`.
   - **G2**: Export 120 m × 120 m Float32 GeoTIFFs for `DSM_2024`, `Hydro_Enforced_DTM_2024`, `nDSM_2024`, and `Intensity_2024` (plus precompute `|∇DSM_2024|` slope mask).
   - **G3**: Export 120 m × 120 m (`1536×1536` or `2048×2048` @ `~0.06–0.08 m/px`) 4-band RGB+NIR GeoTIFF from `Ortho/Ortho_2025` (`straus_ortho_2025.tif`).
   - **G4**: Clip cached 2015 USGS 3DEP `.laz` (`data/geoint/USGS_LPC_Sandy_Supplemental_NCR_VA_MD_DC_QL2_LiDAR_18SUJ322306.laz`, reading `las.header.parse_crs()`) and reproject into the same NAD83 StatePlane + NAVD88 ENU frame (`straus_lidar_2015_enu.ply`) to flag multi-epoch static-consistent surfaces (`|z_2024 - z_2015| < 0.25 m`).
   - **G5**: Export GeoJSON footprints from `Planimetrics_2023` (`Building Footprints` incl. `FEATURECODE 2010: Memorial`, `Curb`, `Sidewalks`, `Roads`, `Waterbodies`).
   - **Exit Gate C.0**: Inspect top-down diagnostic plot (`results/dji_0492_phase_c_geoint/geoint_data_audit.jpg`: 2025 8 cm Ortho | 2024 LiDAR elevation heatmap | 2015∩2024 static diff | Planimetrics memorial/building overlay) confirming crisp co-registration and zero redaction holes.

### Step C.1 — Unambiguous `Sim(3)` + Multi-Scale ICP Registration & 90/10 LiDAR Holdout Split (~5 min)
1. **3-Stage Unambiguous Coarse Alignment (Phase B / COLMAP → 2024 ENU LiDAR)**:
   - **Stage 1 (Gravity `2 DoF`)**: RANSAC horizontal plaza-paver plane fit on static COLMAP/Phase B points, sign-disambiguated by mean camera `-Y_cam` (`[-0.050, -0.156, 0.968]`).
   - **Stage 2 (Unambiguous Yaw `1 DoF`)**: Fit the dominant vertical wall plane of the **39.6 m Ronald Reagan Building eastern facade** in BOTH COLMAP/Phase B and 2024 LiDAR ASPRS class 6 (`building`), orienting its outward normal toward the open fountain/14th St NW side and aligning to the `Planimetrics_2023` eastern facade azimuth (`< 5°` yaw error, zero circular-fountain ambiguity!).
   - **Stage 3 (Scale & Translation `4 DoF` + Trimmed Sim(3) / Multi-Scale Point-to-Plane ICP)**: Initialize `scale_m_per_unit` (~10–14 m/unit) & `(t_x, t_y)` from outer circular fountain rim RANSAC + fountain-to-facade distance, then refine via multi-scale point-to-plane ICP restricted to `2015∩2024` static-consistent LiDAR points (strictly excluding `hero_sign_bbox`).
2. **Clustered Hero Sign Exclusion Volume (`hero_sign_bbox`)**:
   - Run 3D DBSCAN on vivid-green high-opacity Phase B splats (`g>0.55, g-r>0.20, g-b>0.25, opa>0.5`), select **only** the single plaza-floor cluster nearest the camera-orbit centroid (explicitly excluding the Ronald Reagan Building entrance-archway green banner!), and pad tightly (`+0.5 m` lateral/vertical in ENU).
3. **Stratified 90% Train / 10% Held-Out Static LiDAR Eval Split**:
   - Split static 2024 QL1 LiDAR points (excluding `hero_sign_bbox`) into **90% supervision (`lidar_train_norm.npz`)** and **10% held-out geometric benchmark (`lidar_eval_norm.npz`)** so Step C.4 reports strictly unbiased centimeter-level depth MAE/RMSE!
4. **Save Exact Registration Metadata (`results/dji_0492_phase_c_geoint/geoint_transform.json`)**:
   - `scale_m_per_unit`, `R_enu_from_norm`, `t_enu_from_norm`, `hero_sign_bbox_norm`, `hero_sign_bbox_enu`, ICP RMSE, and per-zone residuals.
   - **Exit Gate C.1 (Hard Stop if Failed)**: Static point-to-plane RMSE **`< 0.12 m` (12 cm)**; visual audit (`registration_audit.jpg` — LiDAR points + `hero_sign_bbox` 8 corners projected onto 4 real Dec 2026 camera frames + top-down overlay on `Ortho_2025`) confirms razor-sharp overlap on fountain rim, stairs, and Reagan Building arches, and confirms `hero_sign_bbox` wraps **only** the `GTC26` sign and its black plinth!

### Step C.2 — Dense Foundation Priors on All 374 Dec 2026 Frames (`MoGe v1` Normals + `DA-V2-Metric` Depth + Near-Field Sky Masks) (~5 min on GPU1)
1. Run cached **`Ruicheng/moge-vitl`** (via `moge.model.v1.MoGeModel`) and **`depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf`** (offline `AutoImageProcessor` + `AutoModelForDepthEstimation`) on GPU1 RTX 5090 (`bfloat16`) across all 374 frames (`data/dji_0492_dense_undistorted/images/`):
   - **Surface Normals (`normals_moge/`)**: Derive camera-frame unit normals from MoGe v1's predicted 3D point map (`utils3d.numpy.points_to_normals`), gated by MoGe's validity mask + depth-discontinuity mask (`|∇log(depth)| < 0.08`), asserting camera-facing polarity `dot(n_cam, [0, 0, -1]) > 0`.
   - **Globally Calibrated Metric Depth (`depth_dav2/`)**: Align each frame's `DA-V2-Metric` depth via robust RANSAC scale+shift against the visibility-filtered 2024 LiDAR + static COLMAP sparse points so monocular depth is metric-consistent across all 374 views.
   - **Facade-Safe Sky Masks (`masks_sky/`)**: Combine MoGe's sky/invalid mask + `DA-V2` far-plane (`> 60 m`), explicitly rejecting any pixel whose projected ray hits `DSM_2024` building silhouettes so the Ronald Reagan Building limestone facade is **never** falsely marked as sky.
   - **Exit Gate C.2**: Inspect `results/dji_0492_phase_c_geoint/priors_audit.jpg` (RGB | World-Rotated `MoGe` Normals | Metric-Aligned Depth | Visibility-Filtered LiDAR Depth | Sky Mask on 6 frames) + run a 1-frame polarity assertion verifying `mean(dot(depth_to_normal, R_c2w @ n_moge)) > 0.85` on static plaza pavers!

### Step C.3 — GEOINT-Anchored 3DGS Refinement & Aerial-Ground Fusion on GPU1 (`RTX 5090`, ~10–15 min)
Start from the verified **Phase B champion (`results/dji_0492_phase_b_difix/round2/distilled_r2_clean.ply`, `1.90M` GS)** inside a dedicated refinement script (`gsplat_3dgs/tmp/geoint_fusion_refine.py` running in the untouched container `gsplat` venv):

0. **Upfront Geometric Pre-Clean & Optional Roof/Perimeter Context Seeding (Before Optimizer Init)**:
   - **Upfront Above-DSM & Below-DTM Pre-Prune**: Surgically remove floating street-level sky clouds inside `r < 55 m` sitting `> 1.5–2.0 m` above `DSM_2024` (outside `hero_sign_bbox` and outside real building/tree footprints) and sub-ground artifacts `> 0.8 m` below `Hydro_Enforced_DTM_2024` — ensuring mid-air floaters never occlude Stream 3's nadir ortho camera!
   - **Optional Multi-Component Context Seeding (`GaussianScene`, `["ground_hero", "geoint_context"]`)**: Inject ~50k–120k colorized (from affine-matched `Ortho_2025`) 2024 QL1 LiDAR points strictly for **unobserved upper roofs & outer plaza** (`> 0.5 m` from any existing Phase B splat, outside `hero_sign_bbox`).
   - **Frozen Densification & Conservative LR**: Freeze densification (`refine_stop_iter=0`, `reset_every=100_000`) and use conservative LR (`lr_scale <= 0.25`) for `6,000–8,000` steps to preserve Phase B's `27.899 dB` convergence while locking metric geometry.

1. **Stream 1 — Real Dec 2026 Masked RGB + `MoGe` Normals + Metric-Aligned Depth (Primary, `70%` of steps)**:
   - Masked L1 + `fused_ssim` on all 374 real `1893×1065` frames (`weight = 1.0`, existing consensus SAM 2.1 masks).
   - **`gsplat.losses.pearson_depth_loss`** on classic EWA `RGB+ED` rendered depth vs. LiDAR-calibrated `DA-V2-Metric` depth (strict equal-shape `(H, W)` tensors excluding dynamic masks & sky; `lambda_depth = 0.03`).
   - **World-Frame Normal Consistency (`gsplat.losses.normal_cosine_loss`)**: Compute `n_pred = gsplat.utils.depth_to_normal(depth, camtoworlds, Ks, z_depth=True)` (cropping the 1-px zero border `[..., 1:-1, 1:-1, :]`) vs. `n_gt = normalize(R_c2w @ n_moge_cam)`, reduced with `gsplat.losses.reduce_mean(loss_map, bool_valid_mask)` excluding depth discontinuities, sky, and dynamic masks (`lambda_normal = 0.02` — directly sharpens `GTC26` faces, bronze statues, granite carvings, and pavers).
   - **Depth-Gated Near-Field Sky Carving**: Apply `lambda_sky * (render_alphas * (sky_mask & (depth_m < 35.0))).mean()` (`lambda_sky = 0.03`) so ONLY illegal near-field floating sky cards are driven transparent while distant daylight sky (`r > 60 m`) stays clean in `simple_viewer.py` and Real-32 Masked PSNR is unharmed!

2. **Stream 2 — Visibility-Filtered 2024 QL1 LiDAR Projected Z-Depth Supervision (Every Real Step)**:
   - Pre-filter the 90% train 2024 QL1 LiDAR points per camera using **surface-aware visibility** (`0.35–0.45 m` world-radius disk z-buffer / coarse Open3D occlusion mesh + **Phase B depth-consistency gate** rejecting points `> 0.6 m` behind opaque Phase B surfaces, strictly excluding `hero_sign_bbox` and dynamic masks).
   - Supervise classic EWA `RGB+ED` camera z-depth against projected normalized **`p_cam.z`** using `gsplat.losses.lidar_distance_loss(..., loss_fn=lambda p, t: gsplat.losses.huber_loss(p, t, delta=0.25 / scale_m_per_unit))` (`lambda_lidar = 0.05`, strict equal-shape tensors).

3. **Stream 3 — Native Classic EWA `camera_model="ortho"` Nadir Aerial Supervision (`Ortho_2025` + Flat-Surface `DSM_2024`, `15%` of steps)**:
   - Exact top-down orthographic camera matrix from `straus_ortho_2025.tif` + `T_enu_from_norm`:
     - **Orthonormal `viewmat` (`SO(3)`)**: `R_cam_from_enu = diag(1, -1, -1)` (`+X_cam=East, +Y_cam=South, +Z_cam=Down`), `R_cam_from_norm = R_cam_from_enu @ R_enu_from_norm`; camera altitude `Z_cam_enu = +500 m` (`far_plane = 1000.0 / scale_m_per_unit`) so `mean_c.z > near_plane > 0` and SH view direction stays within `< 7°` of true nadir.
     - **Scale strictly in `Ks`**: `fx = fy = scale_m_per_unit / gsd_m`, `cx, cy` from GeoTIFF affine origin (matching `(j+0.5, i+0.5)` pixel centers).
     - Render via **classic EWA** (`gsplat.rasterization(..., camera_model="ortho", with_ut=False, with_eval3d=False, render_mode="RGB+ED")`) for full analytical `v_mean_c.z` gradients!
   - **Flat-Surface Elevation (`ED`) Loss**: Scaled Huber loss against `(Z_cam_enu - DSM_enu_m) / scale_m_per_unit`, **strictly masked** to flat non-hero surfaces (`|∇DSM_2024| <= 0.15 m/m`, `r >= 12 m` outside monument core, outside `hero_sign_bbox` & trees) — locks outer plaza pavers, sidewalks, street, and flat Reagan Building roof without smearing the fountain!
   - **Color-Aligned Aerial RGB Loss**: Align `Ortho_2025` RGB to Dec 2026 plaza colors via built-in **`gsplat.color_correct_affine`**, weighted by **inverse ground-camera coverage** (`lambda_ortho_rgb = 0.12`).

4. **Stream 4 — Phase B `Difix3D+` Elevated Novel-View Anchor (`15%` of steps)**:
   - Retain the 96 Round-2 `Difix3D+` elevated/pullback views (`weight = 0.15`, masked against sky/outside-bounds) to preserve Phase B's clean elevated plaza appearance.

5. **Stream 5 — World-Vertical Flatness Regularization & Final Envelope Clean**:
   - Compute world-vertical std along ENU `+Z` (`u_up = R_enu_from_norm.T @ [0, 0, 1]`, `sigma_up = sqrt(sum_k (exp(log_s_k) * (R_g^T u_up)_k)^2)`) for ground-plane splats (`|z_enu - DTM_2024| < 0.35 m`, outside `hero_sign_bbox`) and apply `gsplat.losses.gaussian_z_scale_reg(sigma_up, threshold=0.04 / scale_m_per_unit).mean()` (`lambda_flat = 0.01`).
   - Final light prune of residual low-opacity wisps (`< 0.025`) and any stray above-DSM / below-DTM outliers.

### Step C.4 — Rigorous Quantitative, Geometric & Visual Audit (Phase A vs. Phase B vs. Phase C)
Evaluate all three champions side-by-side before touching `media_3dgs/`:
1. **Photometric Fidelity**: Real-32 Masked PSNR & Masked SSIM (must satisfy **`>= 27.8 dB` PSNR** and **`>= 0.875` SSIM** — matching or exceeding Phase B!).
2. **Unbiased Geometric Accuracy (NEW Metric)**: Depth RMSE & Median Absolute Error (in **cm**) against the **10% held-out 2024 QL1 LiDAR split** (`lidar_eval_norm.npz`) + cross-epoch check on `2015∩2024` static points.
3. **Visual Orbit, Nadir & Hero Text Audit**:
   - `results/dji_0492_phase_c_geoint/phase_b_vs_c_orbit.jpg`: Identical 4-viewpoint orbit comparison verifying the street-level white sky cloud on the right of Panel 3 is **100% gone** and the distant sky stays natural daylight.
   - `results/dji_0492_phase_c_geoint/phase_b_vs_c_text_check.jpg`: Zoomed crops on `GTC26`, carved `MEMORY OF OSCAR S. STRAUS`, and both bronze statues confirming **zero** erosion from 2024/2025 temporal mismatch.
   - `results/dji_0492_phase_c_geoint/phase_c_nadir_ortho_compare.jpg`: Rendered nadir `camera_model="ortho"` RGB & elevation vs. live `Ortho_2025` & `DSM_2024`.
   - **Dual-Rasterizer Check**: Verify the exported `.ply` renders artifact-free under both classic EWA (`examples/simple_viewer.py`) and 3DGUT (`with_ut=True, with_eval3d=True, packed=False, rasterize_mode="classic"`).

### Step C.5 — Dual-Format Geospatial Delivery & Standards Export
1. **Primary Viewer `.ply` (`media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply`)**:
   - Only if all C.4 gates pass, copy the verified Phase C champion `.ply` (`< 2.0 GiB`, SHA-256 verified, UID/GID `1000:1000`) cleanly to `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` (keeping `media_3dgs/` strictly limited to `.LRF`, `.MP4`, and this `.ply`).
2. **Geospatial Twins on `results/dji_0492_phase_c_geoint/export/`**:
   - **Metric ENU `.ply`** (`straus_gtc26_metric_enu.ply`): Exact meters, Z-up, origin at Oscar Straus Memorial (`38.8938362° N, -77.0316168° E, H_NAVD88=3.486 m`) using `gsplat.exporter.load_ply_to_splats` / `export_splats` exact Sim(3) equations:
     - `means_enu = s * (means @ R.T) + t`
     - `scales_enu = scales + math.log(s)` *(log-space)*
     - `quats_enu = quat_mul_wxyz(q_R, normalize(quats))` *(`wxyz` left-multiply)*
     - Exact `l=1..3` SH band rotation matrices $D_l(R)$ solved directly from `gsplat`'s Condon-Shortley real SH basis on an $M \ge 64$ Fibonacci sphere in fp64 (asserting $D_l D_l^T = I$).
     - **Mandatory SH-Rotation Render Identity Gate**: Render the same physical camera from the normalized `.ply` and from `straus_gtc26_metric_enu.ply` (`viewmat_enu = viewmat_norm @ inv(T_sim3)`) and assert **`PSNR > 60 dB` (`max_abs_diff < 1e-3`)**!
   - **Verified `GEOID18` ECEF Transform & Standards Export**: Compute `T_ecef_from_enu` with `pyproj` `allow_ballpark=False` + `us_noaa_g2018u0.tif` in `PROJ_DATA` (asserting `-33.0 < (h_ellip_0 - H_navd88_0) < -31.5`), writing `geoint_transform.json`, an OGC 3D Tiles `tileset.json` ECEF stub (`KHR_gaussian_splatting` / CesiumJS), and an OpenUSD transform spec (`py3dgsPlyToUsd.py` / Omniverse NuRec).
   - **Derived December 2026 GeoTIFF Orthomosaic & DSM**: Export a fresh **December 2026 3DGS-rendered GeoTIFF orthomosaic** (capturing the new `GTC26` sign on the DC grid!) via `gsplat`'s native `camera_model="ortho"`.

---

## 5. Verification Checklist & Exit Gates Summary

| Gate | Pass Criterion |
| :--- | :--- |
| **C.0 Data Integrity** | `2016.las` (`12.2 pts/m²`), `Ortho_2025` (`8 cm`), `DSM_2024`/`DTM_2024`, `2015 .laz`, and `Planimetrics_2023` co-registered in NAD83 MD StatePlane + NAVD88 ENU (`geoint_data_audit.jpg`), zero redaction gaps. |
| **C.1 Registration & Holdout** | Static point-to-plane RMSE `< 0.12 m`; LiDAR + clustered `hero_sign_bbox` projected onto 4 real frames + `Ortho_2025` (`registration_audit.jpg`) locked cleanly without swallowing the fountain or Reagan Building archway banner; 90/10 static LiDAR split saved. |
| **C.2 Dense Priors** | `MoGe v1` point-map normals (world-frame polarity `> 0.85` verified) + LiDAR-aligned `DA-V2-Metric` depth + facade-safe sky masks generated for all 374 frames (`priors_audit.jpg`). |
| **C.3/C.4 Quality** | Real-32 Masked PSNR `>= 27.8 dB`, Masked SSIM `>= 0.875`, unbiased 10%-held-out LiDAR depth MAE measurably improved, street-level right-edge sky blob **100% removed** while distant sky remains natural daylight, zero distortion on `GTC26` or carved granite text, `.ply < 2.0 GiB`, classic EWA + 3DGUT renders verified. |
| **C.5 Geospatial Export & Hygiene** | Metric ENU `.ply` SH-rotation render identity `PSNR > 60 dB` (`max_abs_diff < 1e-3`); `GEOID18` offset verified in `[-33.0, -31.5] m`; pinned container venv untouched; all working data on `gsplat_3dgs/`; `media_3dgs/` contains ONLY `.LRF`, `.MP4`, and SHA-256-verified `Nvidia_GTC-DC-2026_sign_3dgs.ply` (`1000:1000`). |
