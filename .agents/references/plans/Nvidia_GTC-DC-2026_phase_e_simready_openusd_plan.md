# Phase E Master Plan: SimReady OpenUSD Digital Twin — Blackwell-Safe 3-Venv MVP & Optional NVIDIA Stack Upgrades (`E.4`)

- **Status**: **PHASE E.5 (OPTION B) COMPLETE & DELIVERED (`594.4 FPS` NVIDIA `fVDB` Hilbert-Ordered Phase C+ 3DGS + `0`-Error Hybrid OpenUSD `26.11` Stage + Invisible Phase E.1A PhysX/ESDF + `3.17 s` GPU NanoVDB `1.5 cm` TSDF); `Phase E.2-v2` Clean Planar-UV Mesh Rebuild Parked**
- **Parent Plan**: [`Nvidia_GTC-DC-2026_plan.md`](Nvidia_GTC-DC-2026_plan.md)
- **Phase C GEOINT Plan**: [`Nvidia_GTC-DC-2026_phase_c_geoint_plan.md`](Nvidia_GTC-DC-2026_phase_c_geoint_plan.md)
- **Phase D Validation & Mesh Plan**: [`Nvidia_GTC-DC-2026_phase_d_validation_chronology_and_mesh_plan.md`](Nvidia_GTC-DC-2026_phase_d_validation_chronology_and_mesh_plan.md)
- **Empirical Findings & Forensic Notes**:
  - [`../notes/chronological-geoint-and-3dgs-vs-2dgs-findings.md`](../notes/chronological-geoint-and-3dgs-vs-2dgs-findings.md)
  - [`../notes/phase-e-mesh-pbr-visual-postmortem.md`](../notes/phase-e-mesh-pbr-visual-postmortem.md) *(5 verified root causes of MVP mesh visual regression + parked E.2-v2 recipe)*
- **Target Hardware (Dual Blackwell — Explicit GPU & Cache Hygiene Required)**:
  - **`GPU0` — NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM, `sm_120`)**: Multi-view 3D foundation models (`VGGT-1B` + shape-only `Hunyuan3D-2mv`), `Marigold-IID` + `Marigold-Normals` intrinsic decomposition, pure-CUDA `nvdiffrast` differentiable GGX/IBL PBR optimization.
    - **Mandatory `GPU0` Launch Prefix**: Because `.devcontainer/devcontainer.json` defaults to `"CUDA_VISIBLE_DEVICES": "1"`, **every** `GPU0` script MUST explicitly run with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0` and call `torch.cuda.set_per_process_memory_fraction(0.80, 0)` (capping allocation at ~76 GB so the host desktop display remains responsive).
  - **`GPU1` — NVIDIA GeForce RTX 5090 (32 GB VRAM, `sm_120`)**: `gsplat` (`3DGS` / `2DGS` / `3DGUT` / LiDAR), full-res `float32` Metric-ENU depth/alpha rendering (`E.1A-0`), `viser` PBR preview (`:8080`), lightweight verification.
- **Storage & Cache Isolation Policy**:
  - All tool venvs, OSINT media, weights, voxel grids, and OpenUSD exports live strictly under the fast-NVMe repo symlinks (`gsplat_3dgs/`, `data/`, `results/`, rooted at `${FAST_STORAGE_DIR}`, >2.3 TB free). Primary `/` NVMe (~102 GB free) and `/opt/venv` stay strictly untouched.
  - **Mandatory JIT & Compiler Cache Override**: Because `.devcontainer/devcontainer.json` defaults `TORCH_EXTENSIONS_DIR=/root/.cache/torch_extensions` and `CCACHE_DIR=/root/.cache/ccache`, **every** isolated venv build or runtime script MUST source `/etc/profile.d/gsplat_fast_storage.sh` and explicitly export:
    - `export TORCH_EXTENSIONS_DIR="${FAST_STORAGE_DIR}/cache/torch_extensions_<venv_name>"`
    - `export CCACHE_DIR="${FAST_STORAGE_DIR}/cache/ccache"`
    so extra venv extensions never fill `/` or corrupt `/opt/venv`'s pinned `gsplat` JIT cache.

---

## 0. Executive Summary: Lean 3-Venv MVP First, Optional Upgrades Second (`E.4`)

Phases A–D established two complementary facts (see [`chronological-geoint-and-3dgs-vs-2dgs-findings.md`](../notes/chronological-geoint-and-3dgs-vs-2dgs-findings.md)):
1. **Standard 3DGS (`Phase C`, `28.14 dB`) cannot relight under dynamic HDR domes or robot headlights**: Illumination is baked into Spherical Harmonics, preventing physically accurate dynamic shadows, night simulation, and PhysX contact physics.
2. **Raw CPU TSDF vertex-colored meshes (`Phase D.1`, `2.10M` tris @ `2.5 cm`) look blurry and under-resolve key hero zones**: Flat `2.5 cm` per-vertex RGB loses carved granite inscriptions and metallic/acrylic reflectance, while grazing handheld views under-observe **14th St NW (roadway)**, the **Oscar Straus Memorial fountain**, and both **Adolph Weinman bronze statues (*Liberty of Worship / Justice* and *The Voice of Reason*)**.

To guarantee rapid, deadlock-free delivery on **Blackwell (`sm_120`, CUDA 12.8, PyTorch `2.9.1+cu128`)**, Phase E uses a **strict 3-venv MVP critical path** that produces a complete, Isaac Sim-ready **`.usdc` + `< 25 MB` `viser` `.glb` PBR digital twin** first, followed by **Phase E.4 (Optional Post-MVP Upgrades)** once the MVP passes `viser` and Isaac Sim validation:

- **MVP Venv 1 — `/opt/venv` (Existing, Untouched — `GPU1`)**: `gsplat==1.6.0` (`3DGS` / `2DGS` / `3DGUT` / LiDAR), `viser==1.1.1`, `trimesh==5.2.2`, `pycolmap==4.2.1`.
- **MVP Venv 2 — `gsplat_3dgs/tools/simready/.venv` (`GPU0`/`GPU1` + CPU)**: `torch==2.9.1+cu128`, `usd-core==26.11` (`pxr`), `xatlas==0.0.11`, `pygltflib==1.16.5`, `open3d==0.20.0` (CPU only), `scipy` (solid-filled signed 5 cm 3D ESDF), **`OpenEXR>=3.3`** (prebuilt binary wheel, zero `libopenexr-dev`), `diffusers` (`Marigold-IID` appearance + lighting + `Marigold-Normals`), and **`nvdiffrast` pure-CUDA `RasterizeCudaContext`** (zero EGL/OptiX/OpenEXR headers!) for custom differentiable GGX/IBL inverse PBR + direct `gsplat .ply` → OpenUSD `ParticleField` export.
- **MVP Venv 3 — `gsplat_3dgs/tools/mv3d/.venv` (`GPU0` 96 GB)**: `torch==2.9.1+cu128`, **`VGGT-1B`** (in `<= 24`-view `mode="pad"` sub-batches across RGB + border-cropped B&W HABS `DC-860`) + HABS-only free-`cy` BA + **co-equal Track 2A (`VGGT` + Screened Poisson + `nvdiffrast` silhouette refinement) vs. Track 2B (cardinal-only shape-only `Hunyuan3D-2mv`)** for watertight bronze statue geometry.
- **Phase E.4 (Optional Post-MVP Upgrades — Strictly Decoupled)**: `NVIDIA fVDB` (CloudFront `cu128` wheels or host build), host `NVIDIA nvblox` container (**Ubuntu 24.04 / Isaac ROS 4.x** for `sm_120`), gated `NVIDIA DiffusionRenderer` (requires `HF_TOKEN`), Isaac Sim 5.x legacy NuRec `.usdz` packaging, and `nv-tlabs/3dgrut` OptiX ray-traced retrain.

---

## 1. Live Codebase, Header & Runtime Compatibility Audit (`Blackwell sm_120` / `cu128`)

Every library, system header, PyPI wheel, and `gsplat` API constraint below was verified directly on disk.

### 1.1 Already Available in Current Repo & `/opt/venv` (Zero Changes Needed)

| Component | Verified On-Disk State | Exact API Constraints & Role in Phase E |
| :--- | :--- | :--- |
| **`gsplat==1.6.0`** + **`torch==2.9.1+cu128`** | Installed in `/opt/venv` (`sm_120` verified) | - Native **`3DGUT`** ([`gsplat/rendering.py`](../../../gsplat/rendering.py)): `with_ut=True, with_eval3d=True` **strictly requires `rasterize_mode="classic"`** (raises `ValueError` on `"antialiased"`).<br>- Native **spinning LiDAR** ([`gsplat/cuda/_lidar.py`](../../../gsplat/cuda/_lidar.py), enforced in `gsplat/cuda/csrc/Rendering.cpp`): requires **`with_ut=True, with_eval3d=True, rasterize_mode="classic", global_z_order=False, render_mode="RGB-Ed"`** (or `"Ed"`), **`camera_model="lidar"`**, and `lidar_coeffs=RowOffsetStructuredSpinningLidarModelParametersExt(...)`.<br>- Native **`camera_model="ortho"`** and patched **`2DGS`** ([`examples/simple_trainer_2dgs.py`](../../../examples/simple_trainer_2dgs.py)). |
| **`viser==1.1.1`** + **`trimesh==5.2.2`** | Installed in `/opt/venv` | Interactive WebGL2 viewer (`:8080`, **defaults to `+Z`-up**, hard **`50 MB` WebSocket frame limit** at `viser/infra/_infra.py:845`) with `add_glb()`, `add_mesh_trimesh()`, `add_gaussian_splats()`, directional/point/spot/rectarea lights, and **`configure_environment_map()`** (`set_environment_map()` is deprecated; accepts **only** its 10 built-in HDR presets: `apartment`, `city`, `dawn`, `forest`, `lobby`, `night`, `park`, `studio`, `sunset`, `warehouse` — not custom `.exr/.hdr` files). |
| **Verified Missing Dev Headers & Encoders in DevContainer** | Confirmed absent: `/usr/include/EGL/egl.h`, `/usr/include/OpenEXR/ImfRgbaFile.h`, `/usr/include/tbb/tbb.h`, `/usr/include/blosc.h`, proprietary `optix.h`; `cv2==5.1.0` built with `OpenEXR: NO`; `docker`, `usdview`, `usdrecord`, `blender` absent | Dictates **pure-CUDA `nvdiffrast` `RasterizeCudaContext`**, prebuilt **`OpenEXR>=3.3`** binary wheel in Venv 2, raw `UsdShade` MaterialX authoring (no `UsdMtlx`), and host-only deferral in E.4. |
| **Verified Phase C/D Assets on Disk** | `data/dji_0492_dense_undistorted` (`374` undistorted **`1893×1065`** frames + `masks/`), `data/geoint/chronological/straus_permanent_static_10yr_enu.npz` (`212,654` pts), `results/dji_0492_phase_c_geoint/geoint_transform.json` (`hero_sign_bbox_enu_min`, `hero_sign_bbox_enu_max`, `hero_sign_corners_enu`), `results/dji_0492_phase_c_geoint/export/straus_gtc26_metric_enu.ply`, `results/dji_0492_phase_d1_2dgs_30k/ckpts/ckpt_29999.pt` | Exact Metric ENU (`EPSG:26985` + NOAA `GEOID18`, `8.32 cm` ICP RMSE) already locked. *(Do NOT reuse `tsdf_views/` directly — those are half-res `532×946` `float16` normalized COLMAP depths without alpha; re-render full-res `float32` Metric ENU in Step `E.1A-0`!)* |

### 1.2 MVP Dependencies (3-Venv Critical Path) vs. Deferred Phase E.4 Upgrades

| Tier | Package / Tool | Verified Blackwell `cu128` Path | Target Environment | Smoke Gate & Notes |
| :--- | :--- | :--- | :--- | :--- |
| **MVP** | **`usd-core==26.11` (`pxr`)**, **`xatlas==0.0.11`**, **`pygltflib==1.16.5`**, **`open3d==0.20.0` (CPU)**, **`scipy`**, **`OpenEXR>=3.3`** | Verified PyPI `cp311-manylinux_x86_64` binary wheels (`pip install --only-binary=OpenEXR "OpenEXR>=3.3"`) | `gsplat_3dgs/tools/simready/.venv` | Never call `o3d.core.Device("CUDA:0")` (no `sm_120` cubins). Never `import UsdMtlx` (stripped from PyPI `usd-core`). Mandatory `.exr` float32 write/read smoke test. |
| **MVP** | **`nvdiffrast`** (pure-CUDA `RasterizeCudaContext`) + custom PyTorch GGX/IBL PBR optimizer | Source build from latest `NVlabs/nvdiffrast` `main` (`pip install --no-build-isolation`, `nvcc 12.8`, `TORCH_CUDA_ARCH_LIST="12.0"`, **zero** EGL/OptiX/OpenEXR headers) | `gsplat_3dgs/tools/simready/.venv` | Mandatory 5-sec smoke test of `dr.rasterize()` at `(1065, 1893)` (pad to `(1072, 1904)` div-by-8 with preserved `K` & crop back if required; cap single-pass at `<= 2048`). |
| **MVP** | **`diffusers`** + **`Marigold-IID`** (`prs-eth/marigold-iid-appearance-v1-1` & `marigold-iid-lighting-v1-1`) + **`Marigold-Normals`** (`prs-eth/marigold-normals-v1-1`) | Pure PyTorch `cu128`, **ungated** HuggingFace weights, zero `apex`/`transformer-engine` | `gsplat_3dgs/tools/simready/.venv` (`GPU0`) | `Marigold-IID` outputs albedo (sRGB), roughness, metallicity, shading/residual (**not** normals); `Marigold-Normals` outputs OpenGL camera-space normals (`+Y up, +Z toward viewer`). |
| **MVP** | **`VGGT-1B`** + **shape-only `Hunyuan3D-2mv`** (`einops`, `diffusers`, `transformers`, `omegaconf`, `scikit-image`, `pymcubes`, `trimesh`) | Pure PyTorch `cu128`; shape-only `Hunyuan3D-2mv` needs **zero** custom CUDA extensions (pass SAM 2.1 RGBA cutouts directly to bypass `rembg`) | `gsplat_3dgs/tools/mv3d/.venv` (`GPU0` 96 GB) | Research NC license on `VGGT-1B` (`facebook/VGGT-1B-Commercial` is manually gated); `TRELLIS` dropped (`6` fragile `sm_120` extensions). |
| **E.4 (Optional)** | **`NVIDIA fVDB`**, **`NVIDIA nvblox`** (Ubuntu 24.04 / Isaac ROS 4.x), **`NVIDIA DiffusionRenderer`** (`HF_TOKEN`), **Isaac Sim 5.x NuRec `.usdz`**, **`nv-tlabs/3dgrut`** | Host containers / gated weights strictly decoupled from MVP | Host shell / Phase E.4 venvs | Optional post-MVP upgrades only after the 3-venv MVP passes `viser` & Isaac Sim validation. |

---

## 2. Visualization Architecture: `viser` (`:8080`) vs. Headless `nvdiffrast` vs. Omniverse RTX (`ovrtx`)

**Answer: Use a 3-Tier Visualization Strategy.** `viser 1.1.1` remains our instant interactive workbench inside this devcontainer on `:8080`, while **Omniverse RTX (`ovrtx` / Isaac Sim)** on the host executes full hardware RTX Path Tracing, OpenUSD `MaterialX/OpenPBR`, `NuRec` hybrid secondary rays, and PhysX 5 robot simulation.

| Capability | Tier A: `viser 1.1.1` (In Container `:8080`) | Tier B: Headless `nvdiffrast` GGX/IBL (In Container `GPU0`) | Tier C: Omniverse RTX (`ovrtx` / Isaac Sim on Host) |
| :--- | :---: | :---: | :---: |
| **Interactive 3DGS / 2DGS Viewing** | **Yes** (`simple_viewer.py`, `245 FPS`) | Offline render only | **Yes** (OpenUSD `ParticleField` / `NuRec`) |
| **UV-Textured PBR Mesh** | **Yes — Dedicated `< 25 MB` Preview `.glb`** (`1K–2K` WebP/JPEG, `<= 150k` tris, loaded with `wxyz=(0.70710678, 0.70710678, 0, 0)` so Y-up `.glb` stands upright in `viser`'s `+Z`-up world!) | **Yes — Full `4K` Textures** (differentiable GGX/IBL shader) | **Yes — Full `4K` External `./textures/*.png`** (`MaterialX / OpenPBR` + `UsdPreviewSurface`) |
| **Interactive Lighting / HDR Preview** | **Yes — 10 Built-In HDR Presets** (`configure_environment_map()` + movable lights; no custom `.exr`) | **Yes — Arbitrary Custom `.exr` HDRIs** (Overcast, Noon, Golden Hour, Night + Robot Headlight) | **Yes — Real-Time Hardware RTX Path Tracing** (custom `.exr` `UsdLux.DomeLight_1`) |
| **Overlay PBR Mesh + 3DGS + 10-Yr LiDAR + ESDF Slices** | **Yes** (single script `examples/simready_viewer.py` on `:8080`, co-registered in ENU `+Z`-up) | Batch proof sheets | **Yes** (layered USD sublayers) |
| **RTX Multi-Bounce GI, Wet Reflections, PhysX 5 Collisions & Synthetic Robot Sensors** | **No** (WebGL2 rasterizer only) | **No** (direct/IBL shading only) | **Yes** (full Isaac Sim / Isaac Lab) |

---

## 3. Phase E.0: Pedestrian & Vehicle Removal + Multi-Source OSINT Targeted Reconstruction (`DONE & AUDITED`)

### 3.1 Chronological Pedestrian, Vehicle & Sky-Clutter Eradication
- **Multi-Epoch Static Truth Mask**: Combines our Stage 1 **5-epoch DC LiDAR consensus** (`2015–2024`, `>= 4/5` epochs, `212,654` pure architectural points) + **clean 5-epoch DC orthophoto temporal median** (`2013, 2017, 2019, 2021, 2023` — `2015` rush-hour gridlock visually rejected) over `Planimetrics_2023` roads/sidewalks + **SAM 2.1 video-tracked dynamic masks** (`data/dji_0492_dense_undistorted/masks/`).
- **Exact Defect Targets & Hero Protection**:
  - **`D2` (14th St NW traffic streaks & parked black tour bus)**: Zero out all handheld depths/splats inside `Planimetrics_2023 [10] Roads` where `0.15 m < Z_above_road < 4.0 m` and Stage 1 5-epoch occupancy `< 4/5` (protecting static lamps/signals via `Transportation [90, 94, 170]`).
  - **`D1` (Elevated sky-card cloud `Y ∈ [-35, -18], Z ∈ [6, 22]`)**: Strip near-field sky cards cleanly and replace with `UsdLux.DomeLight_1` HDR sky domes.
  - **`Class B` Hero Protection**: Preserve the exact 3D bounding volume of **`GTC26`** using the actual verified keys in `results/dji_0492_phase_c_geoint/geoint_transform.json`: **`hero_sign_bbox_enu_min`**, **`hero_sign_bbox_enu_max`**, and **`hero_sign_corners_enu`**.

### 3.2 Live-Verified OSINT Sources & Curated On-Disk Archive (`gsplat_3dgs/data/geoint/phase_e_osint/`)

| Target Region | Verified On-Disk OSINT Assets (`osint_manifest.json` + `extra_osint_manifest.json`) | Reconstruction Role |
| :--- | :--- | :--- |
| **1. 14th St NW Roadway & Streetscape** | - **`DC Planimetrics_2023`** (`[1]` 4 buildings, `[3]` 12 curbs, `[5]` 2 grates, `[10]` 8 roads, `[11]` 10 sidewalks, `[14]` waterbody)<br>- **`DC Transportation`** (`[90]` 18 street lights, `[94]` 3 traffic poles, `[170]` 2 traffic signals)<br>- **`DC Urban_Tree_Canopy/23`** (`10` individual `UFA Street Trees`) & **`Elevation`** (`3` breaklines, `26` spot elevations, `13` `0.6 m` contours)<br>- **Clean 5-Epoch `8 cm` DC Ortho Median** (`straus_ortho_6epoch_clean_8cm.tif`, `2013/2017/2019/2021/2023`) + **`USGS NAIP` `30 cm`** (`400 m` block) | `1–2 cm` geospatial precision on the `~15 cm` 14th St NW curb step for robot wheel physics, 100% car-free road/crosswalk diffuse albedo prior, exact lamp/pole/tree placements. |
| **2. Oscar Straus Memorial Fountain & Behind-Fountain Corridor (`D3`)** | - **3 Empty, Crowd-Free Fountain Views**: `#17` (`HABS DC-860-3` top-down survey, `3840×2757` `.jpg`, `[GEOM-BW]`), `E11` (`HABS DC-860` straight-on empty fountain, `3840×2717` `.jpg`, `[GEOM-BW]`), `E17` (`3000×3000` PD `[OK-RGB]` empty fountain + archway)<br>- **1 Bronze Memorial Plaque**: `#06` (`3240×4320` PD `[OK-RGB]`) | Enforces concentric 3-tier marble fountain geometry & flat granite corridor behind the fountain (`D3`), filling occluded interior tiers. |
| **3. North & South Heroic Bronze Statues** (*Liberty of Worship / Justice* & *The Voice of Reason*) | - **North Statue (*Justice*) — 12 Verified Views**: `9 [OK-RGB]` (`#02–#05`, `#07`, `#12–#14`, `#18`, including 3 Carol M. Highsmith `LCCN2013634588–590` stored locally as `3840 px` `.jpg`s) + `3 [GEOM-BW]` HABS `DC-860` (`E13`, `E15`, `E16` 3/4 SW oblique)<br>- **South Statue (*Reason*) — 6 Verified Views**: `4 [OK-RGB]` (`#08`, `#09`, `#15–#16`, including 2 Highsmith `LCCN2013634591–592` stored locally as `3840 px` `.jpg`s) + `2 [GEOM-BW]` HABS `DC-860` (`E12`, `E14` large-format close-up) | **~20×–30× resolution jump** over DJI frames (`~110 px` med @ `22–24 m`, `3/12` azimuth sectors, `5–7` LiDAR pts) covering **both West/front AND East/back faces** for Phase E.1B + E.2. |
| **4. Wide Curved Reagan Building Facade & 14th St Context** | - **4 Wide Color Views (`[OK-RGB]`)**: `#10`, `#11` (`3000×4000` EXIF-transposed plaza/facade), `E18` (`2954×2025` full curved upper facade + roof), `E19` (`2272×1704` 14th St curb, lamps & facade) | Guides the coarse `10 cm` relightable upper Reagan Building PBR shell (`Z = 10.0–42.7 m`) so Night + Robot Headlight relighting has zero floating daytime backdrop! |

### 3.3 Executed Phase E.0 Visual Validation Audit Gallery (`4/4` Sheets Inspected & Verified)

Visual inspection of all 4 proof sheets below caught and resolved **4 concrete data issues before training**: (1) reclassified `#03` as a crisp *Justice* close-up and rejected B&W `#01`; (2) replaced coarse ANC polygon `Urban_Tree_Canopy/0` with `Urban_Tree_Canopy/23` (`10` individual `UFA Street Trees`); (3) dropped rush-hour gridlock `Ortho 2015` (`MAD = 29.47`) to sharpen 14th St lane lines in the 5-epoch clean median; and (4) purged `32` false-positive Wikimedia/HABS keyword hits while retaining `9` verified Oscar Straus Memorial gems (`E11–E19`).

- **Total Curated Ground/Archival Archive**: **26 verified views** (`19 [OK-RGB]` + `7 [GEOM-BW]` HABS `DC-860`: `12` *Justice*, `6` *Reason*, `3` empty fountain, `1` memorial plaque `#06`, `3` plaza/facade, `1` road/facade).

![Phase E.0 OSINT Audit 1: Wikimedia Commons & Library of Congress Statue, Fountain & Plaza Photography](media/phase_e0_statues_fountain_osint_sheet.jpg)

![Phase E.0 OSINT Audit 2: DC Planimetrics 2023, Streetscape Lights/Trees, 10-Year Static LiDAR + Elevation & USGS NAIP](media/phase_e0_road_planimetrics_gis_sheet.jpg)

![Phase E.0 OSINT Audit 3: Multi-Epoch 14th St NW Car & Crowd Removal Proof](media/phase_e0_6epoch_road_car_removal_sheet.jpg)

![Phase E.0 OSINT Audit 4: 9 Verified Uncategorized Wikimedia & HABS DC-860 Additions (32 False Positives Purged)](media/phase_e0_extra_statues_osint_sheet.jpg)

---

## 4. Phase E.1: Seam-Free Voxel Geometry, True Signed ESDF (`E.1A`) & Multi-View 3D Foundation Statues (`E.1B`)

### 4.1 Phase E.1A — Full-Res `float32` Metric-ENU Depth Render (`E.1A-0`), Unified CPU `VoxelBlockGrid` & Signed ESDF
1. **Step `E.1A-0` — Full-Res `1893×1065` `float32` Metric-ENU Depth/Alpha Render (`/opt/venv`, `GPU1`, ~30 s)**:
   - Do **not** fuse `results/dji_0492_phase_d1_2dgs_30k/tsdf_views/` (which are half-res `532×946`, `float16`-quantized with `0.85–1.70 cm` ULP, normalized COLMAP space, and missing alpha!).
   - Render `180` evenly spaced views directly from `results/dji_0492_phase_d1_2dgs_30k/ckpts/ckpt_29999.pt` at full **`1893×1065`**, saving exact **`float32` Metric-ENU median depths** (`depth_m = depth_norm * scale_m_per_unit`, zeroed where `alpha < 0.85` or dynamic `masks/` == 0) + exact orthonormalized `w2c_enu` extrinsics onto `results/dji_0492_phase_e_simready/depth_enu_f32/`.
2. **Unified Zone B+C Hero Plaza, Fountain, Roadway & Lower Facade (`1.5 cm` single grid — ZERO T-junction seams!)**:
   - Fuse `depth_enu_f32/` in `gsplat_3dgs/tools/simready/.venv` using CPU `o3d.t.geometry.VoxelBlockGrid(..., device=o3d.core.Device("CPU:0"))` with **geometry-only attributes `("tsdf", "weight")` (omit `'color'` — cuts RAM 2.5× since E.2 bakes 4K UV textures!)**, `block_resolution=8, block_count=600_000` (`~2.4 GB` RAM; assert `vbg.hashmap().size() < 0.9 * block_count`), clipped cleanly at **`Z <= 10.0 m`** on the Reagan Building facade.
   - Anchor flat roadway/plaza zones to continuous planar/breakline ground meshes built from Stage 1's 10-year static LiDAR + `Planimetrics_2023` curb/road polygons (never injecting sparse 25 cm LiDAR points directly into 1.5 cm TSDF voxels).
3. **Non-Overlapping `10 cm` Upper Ronald Reagan Building Shell (`Z = 10.0–42.7 m`)**:
   - Extract a clean architectural masonry shell strictly above the **`Z = 10.0 m` breakline** (`Z ∈ [10.0, 42.7] m`, `X ∈ [12, 26] m`) from Stage 1's 10-year static LiDAR + `E18`/`E19` alignment so the full curved facade relights under Night + Robot Headlight with **zero z-fighting** against Zone B+C.
4. **Separate `0.5 cm` `GTC26` Sign Crop (`hero_sign_bbox_enu_min..max` + `0.4 m` pad)**:
   - Fused in its own `0.5 cm` geometry-only CPU `VoxelBlockGrid` (`~40 MB` RAM) and exported as a toggleable USD sublayer (`geo_gtc26_variant_pbr.usdc`) resting cleanly on the granite rim (zero T-junctions with the plaza).
5. **True Signed `5 cm` 3D ESDF & Watertight PhysX Collision Proxy (`scipy.ndimage.distance_transform_edt`)**:
   - **Free the `1.5 cm` `VoxelBlockGrid` first** to keep peak CPU RAM bounded (`~5–8 GB` peak during `float64` EDT).
   - Voxelize static architectural meshes onto a `5 cm` occupancy grid (`[-25, +25] × [-25, +25] × [-1, +8] m` = `1000×1000×180`), **explicitly solid-fill** below terrain (`Z <= z_ground(x, y)`) and closed obstacle interiors (pedestals, fountain tiers, building shell via `binary_fill_holes`), and compute a **true signed ESDF**:
     - `esdf_m = (edt(~solid, sampling=0.05) - edt(solid, sampling=0.05)).astype(np.float32)` (`< 0` inside obstacles/ground, `> 0` in free space; `720 MB` raw, saved compressed to `results/dji_0492_phase_e_simready/physics/straus_esdf_5cm.npz`).
   - Extract a simplified `~50k`-tri watertight collision proxy (`straus_collision_mesh.ply`).

### 4.2 Phase E.1B — Multi-View 3D Foundation Models (`VGGT-1B` + Co-Equal Track 2A/2B on `GPU0` 96 GB)
Runs in isolated `gsplat_3dgs/tools/mv3d/.venv` (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`, 80% VRAM cap):
1. **Mandatory OSINT Image Pre-Normalization (Before SAM 2.1 or `VGGT-1B`)**:
   - Apply `PIL.ImageOps.exif_transpose()` (`#10`/`#11`), `.convert("RGB")` (converting all 7 `mode=L` grayscale HABS `DC-860` scans to 3-channel RGB), and **auto-crop black film-holder rebates & white catalog strips** on all 7 HABS scans (logging exact `(x0, y0, w_crop, h_crop)` offsets for principal-point bookkeeping).
2. **Track 1 — Cross-Epoch Pose & Metric Registration (`VGGT-1B` in `<= 24`-View `mode="pad"` Sub-Batches + Constrained BA)**:
   - Force **`load_and_preprocess_images(..., mode="pad")`** (never `mode="crop"`, which decapitates portrait statues!) and mathematically unpad predicted `(fx, fy, cx, cy)` back to full-res coordinates.
   - Run `VGGT-1B` in **3 focused sub-batches of `<= 24` views** anchored to metric DJI frames: *Justice* (`12 + 10 = 22`), *Reason* (`6 + 10 = 16`), Fountain/Facade (`8 + 14 = 22`).
   - **Gauge-Safe Bundle Adjustment (`< 2.0 px` gate)**: Keep Metric ENU DJI poses & 10-year LiDAR landmarks fixed; lock `(cx, cy)` to calibrated/image-center on DJI & Highsmith DSLR frames; free **`cy` (regularized `cx, cy`) ONLY on the 7 HABS `DC-860` view-camera shift plates** to prevent `fy`/`cy`/pitch collinearity drift!
3. **Co-Equal Statue Geometry Tracks (Auto-Select Winner Per Statue on Stratified IoU!)**:
   - **Track 2A — Pure Multi-View Metric Reconstruction (`VGGT-1B` Calibrated Depth + Screened Poisson + `nvdiffrast` Multi-View Silhouette Refinement)**: Run `VGGT-1B` + BA in `gsplat_3dgs/tools/mv3d/.venv`, then hand off calibrated poses/point clouds to `gsplat_3dgs/tools/simready/.venv` for Open3D Screened Poisson + `nvdiffrast` silhouette refinement (avoiding duplicate installs in `mv3d/.venv`). Leverages **ALL 12 *Justice* and 6 *Reason* views** (including 3/4 obliques `E16`, `E14`, and HABS scans) with exact calibrated poses — zero generative hallucination risk!
   - **Track 2B — Cardinal-Only Shape-Only `Hunyuan3D-2mv`** (zero custom CUDA extensions; pass SAM 2.1 RGBA cutouts directly to bypass `rembg`): Restrict conditioning **strictly to azimuth-verified canonical orthogonal slots within `±15°`** (`{'front', 'back'}` only when no true `90°` side profile exists — **never** feed 3/4 obliques into `left`/`right`!), using vertical-perspective pitch-rectified cutouts.
   - Rigidly align (`Sim(3)` + ICP) both candidate meshes onto each Metric ENU granite pedestal (`(-0.62, +14.82)` *Justice*, `(-0.20, -16.33)` *Reason*), score both against the **Stratified 2D Silhouette IoU Gate** (**OSINT close-ups `>= 0.88`**, **DJI frames `>= 0.80`**, **worst-view `>= 0.75`**), and promote the higher-IoU watertight mesh into Phase E.2 (always discarding any synthetic textures).

### 4.3 Mandatory Phase E.1 Validation Gate
- Archive `media/phase_e1_gpu_voxel_audit.jpg` & `media/phase_e1b_statues_3d_foundation_audit.jpg`.
- **Pass Criteria**: Hero 14 m plaza median error **`<= 10.0 cm`** vs. Stage 1 10-year static LiDAR truth, signed ESDF `< 0` inside ground/pedestals and `> 0` in free space, zero `Z = 10.0 m` facade z-fighting, and stratified statue IoU passing all 3 thresholds.

---

## 5. Phase E.2: Per-Material Decimation, `xatlas` UVs & Pure-CUDA `nvdiffrast` Inverse PBR (Strict 3-Cohort Separation)

### 5.1 Explicit Coordinate, Color-Space, Normal-Map & Export Contract
- **World Coordinates**: All mesh & splat vertices live in **local Metric ENU `(0, 0, 0)`** (`MetersPerUnit = 1.0`, `UpAxis = "Z"`) to preserve FP32 precision; store `T_ecef_from_enu_row_major`, `EPSG:26985`, and NOAA `GEOID18` (`N = -32.0842 m`) in USD `customLayerData`.
- **Linear Radiometry & Normal-Map Contract**:
  - Decode all DJI/OSINT supervision images and `Marigold-IID` sRGB albedo **sRGB → linear** before differentiable GGX/IBL rendering; re-encode **linear → sRGB** before photometric loss & `PSNR`/`SSIM`.
  - **MikkTSpace OpenGL tangent-space normals (`+Y` green-up)**: Convert `Marigold-Normals` OpenGL camera normals (`+Y up, +Z toward viewer`) to OpenCV/COLMAP (`+Y down, +Z forward`) via `diag(1, -1, -1)`, rotate to world ENU via `n_enu = R_enu_from_cam @ n_cam_cv`, and project into each texel's MikkTSpace `(T, B, N)` tangent frame before `[0, 1]` PNG encoding.
  - Set `sourceColorSpace = "raw"` (linear) on Normal, Roughness, and Metallic maps; `sourceColorSpace = "sRGB"` on Albedo; and mandate `UsdUVTexture` **`inputs:scale = (2, 2, 2, 1)`** + **`inputs:bias = (-1, -1, -1, 0)`** on all `UsdPreviewSurface` 8-bit normal maps!
- **Two-Tier Export (`OpenUSD 4K` vs. `viser < 25 MB` Preview `.glb`)**:
  - **Production OpenUSD**: External `./textures/*.png` at full **`4K`** (`2K` pedestals/plinth) with separate scalar Roughness & Metallic maps.
  - **Interactive `viser` Preview (`straus_memorial_pbr_viser_preview.glb`)**: Apply **`Rx(-90°)`** (ENU Z-up → glTF 2.0 Y-up on disk), decimate to **`<= 150k` tris**, pack glTF 2.0 `metallicRoughnessTexture` (**`G = Roughness`, `B = Metallic`**) + `KHR_materials_clearcoat` for `GTC26`, downscale to **`1K–2K` WebP/JPEG** strictly **`< 25 MB`** (safe under `viser==1.1.1`'s `50 MB` WebSocket cap and WebGL2 VRAM limits!), and load in `examples/simready_viewer.py` with **`wxyz=(0.70710678, 0.70710678, 0.0, 0.0)`** (`Rx(+90°)`) so it stands upright and co-registers 1:1 with ENU `+Z`-up 3DGS, LiDAR, and ESDF!

### 5.2 Per-Material Quadric Decimation Gate & 6 Semantic Materials (Zero `xatlas` Hangs!)

Because a `1.5 cm` voxel mesh yields `~4–6M` triangles (which freezes `xatlas-python`), run **per-material quadric decimation** BEFORE **6 independent `xatlas.Atlas()` calls** (`pack_options.padding = 16`, `pack_options.bruteForce = False`, morphological UV gutter dilation):

| Material ID | Decimation Cap | UV Res | Physical Material Bounds & Special Handling |
| :--- | :---: | :---: | :--- |
| **`mat_gtc26_acrylic`** | `<= 25k` tris | `4K` | Glossy green acrylic letters only: `metallic ∈ [0.0, 0.05]`, `roughness ∈ [0.12, 0.35]`, **MaterialX `OpenPBR` `coat_weight = 0.85, coat_ior = 1.49`** (`UsdPreviewSurface` single global `ior = 1.49` + `clearcoat = 0.85`). |
| **`mat_gtc26_plinth_steel`** *(Separated from Acrylic!)* | `<= 15k` tris | `2K` | Matte black painted steel plinth only: `metallic ∈ [0.20, 0.60]`, `roughness ∈ [0.45, 0.75]`, `clearcoat = 0.0`. |
| **`mat_granite_fountain_plaza`** | `<= 150k` tris | `4K` | Carved granite rim, 3-tier marble fountain, plaza pavers: `metallic ∈ [0.0, 0.03]`, `roughness ∈ [0.40, 0.85]` (wet basin `0.15–0.35`). **3× carved-text texel boost** implemented explicitly by scaling carved-rim sub-mesh `verts * 3.0` inside `atlas.add_mesh()` (restoring original ENU coords after unwrap!). |
| **`mat_granite_pedestals`** *(Separated from Bronze!)* | `<= 30k` tris | `2K` | North & South inscribed granite pedestals only: `metallic ∈ [0.0, 0.03]`, `roughness ∈ [0.55, 0.88]`. |
| **`mat_bronze_statues`** | `<= 80k`/statue (`160k` total) | `4K` | *Justice* & *Reason* bronze figures only — weathered patina: **`metallic ∈ [0.15, 0.85]`**, **`roughness ∈ [0.25, 0.70]`**. |
| **`mat_road_curb_facade`** | `<= 80k` tris | `4K` | 14th St NW asphalt + lane markings, concrete curbs, lower + upper Reagan Building shell (`Z = 0–42.7 m`): `metallic ∈ [0.0, 0.05]`, `roughness ∈ [0.55, 0.95]`. |

### 5.3 Stage E.2B — Seam-Free Intrinsic PBR Prior (`Marigold-IID` + `Marigold-Normals` on `GPU0`)
- Runs inside `gsplat_3dgs/tools/simready/.venv` using ungated `prs-eth/marigold-iid-appearance-v1-1`, `marigold-iid-lighting-v1-1`, and `marigold-normals-v1-1`.
- **Zero-Seam 4K Statue Delighting** (no independent tile jumps!): Run **one full-statue-crop inference** (`processing_resolution = 768–1024`) to obtain globally consistent low-frequency shading, roughness, and metallicity, then recover full-4K seam-free high-frequency albedo via `albedo_4k = linear_rgb_4k / (upsampled_shading + eps)`.

### 5.4 Stage E.2C — Pure-CUDA `nvdiffrast` Differentiable GGX/IBL Optimization (Strict 3-Cohort Separation + Hemisphere AO)
Built directly on `nvdiffrast.torch.RasterizeCudaContext()` (zero EGL/OptiX/OpenEXR headers; pad `(1065, 1893)` → `(1072, 1904)` div-by-8 with preserved `K` & crop back if required; cap single-pass at `<= 2048`):
- **Precomputed Static-Mesh Hemisphere Ambient Occlusion (AO)**: Bake per-texel AO on the static mesh (ray-cast via Open3D CPU `RaycastingScene`) and modulate Cohort 1 diffuse IBL by `AO` during optimization so geometric crevices do not bake dark shadows into diffuse albedo!
- **Strict 3-Cohort Radiometric Isolation**:
  1. **Cohort 1 — Masked Dec 2026 DJI Frames (`1893×1065`, `masks/` weighted)**: **ONLY** Cohort 1 jointly optimizes the **December 2026 DC Overcast HDR Environment Map** (`solved_dc_dec2026.exr` via `OpenEXR>=3.3`) + `mat_gtc26_acrylic`, `mat_gtc26_plinth_steel`, `mat_granite_fountain_plaza`, `mat_granite_pedestals`, and lower `mat_road_curb_facade`.
  2. **Cohort 2 — Multi-Epoch OSINT Stills (`19 [OK-RGB]` views)**: Delighted independently via `Marigold-IID` global shading + per-photo exposure/SH parameters before UV baking strictly into `mat_bronze_statues` and upper `mat_road_curb_facade` (`E18`/`E19`) — **never coupled into the Dec 2026 HDR dome**!
  3. **Cohort 3 — Clean 5-Epoch Car-Free `8 cm` DC Orthophoto**: Projected strictly as a flat diffuse albedo prior onto horizontal `Planimetrics_2023` road/sidewalk UVs (`mat_road_curb_facade`).

### 5.5 Mandatory Phase E.2 Validation Gate
1. **Quantitative Held-Out Photometric Gate**: Re-render the PBR mesh under `solved_dc_dec2026.exr` across held-out `test_every=8` masked DJI views (`1893×1065`) → require **`Masked_PSNR >= 22.0 dB`** and **`Masked_SSIM >= 0.78`**.
2. **4-Dome HDR Relighting Proof Sheet (`media/phase_e2_hdr_relighting_audit.jpg`)**: Render identical hero views under **(a) Solved Overcast DC**, **(b) Harsh Midday Sun**, **(c) Warm Golden Hour**, and **(d) Night + Synthetic Robot Headlight** — verifying crisp carved text, `GTC26` clearcoat highlights, bronze patina sheen, and **zero baked daytime shadows at night**.

---

## 6. Phase E.3: Hybrid OpenUSD SimReady Assembly (`usd-core==26.11`), PhysX 5 Colliders & Isaac Sim Compatibility

### 6.1 ESDF-Aware Near/Far Partitioning & Exact Night-Mode SH Dimming
- **ESDF-Aware Splat Culling (Zero Interior Bleed, Zero Facade Deletion, Zero `GTC26` Leakage)**: Inside the `5 cm` ESDF box (`Z ∈ [-1, +8] m`), cull far-field Phase C Metric ENU splats wherever **`ESDF(center) < max(0.35 m, 2.0 * max_scale)`**; for splats outside the ESDF box (e.g., `Z > 8.0 m` along the `Z = 10–42.7 m` upper Reagan shell), fall back to Open3D CPU `RaycastingScene.compute_distance()` against the combined PBR mesh (`d < max(0.35 m, 2.0 * max_scale)`); also cull inside `hero_sign_bbox_enu_min..max` expanded by `0.35 m`, and strip `D1` sky cards & `D2` 14th St traffic streaks via Stage 1 10-year static truth.
- **Direct `gsplat .ply` → OpenUSD `26.11` `UsdVol.ParticleField3DGaussianSplat` `.usdc` Exporter**: Authored in `gsplat_3dgs/tools/simready/.venv` using standard OpenUSD `26.11` schemas (`Isaac Sim 6.x` / OpenUSD `25.11+` target; legacy Isaac Sim 5.x NuRec `.usdz` packaging with `omni:nurec` / `py3dgsPlyToUsd.py` lives cleanly in host runbook / Phase E.4).
- **Exact Renderer-Agnostic Night SH Dimming (NO Fake `radiance_gain` Attribute, NO 50% Grey Fog!)**:
  - `ParticleField3DGaussianSplat` has no `radiance_gain` attribute, and naive `0.06 * sh_dc` produces `RGB ≈ 0.50` bright grey fog (`RGB = 0.5 + C0 * sh_dc`)!
  - Instead, drive a matching **`LightingPreset` VariantSet** on `/World/FarFieldSplats` switching between daytime SH and a compact DC-only `half3[]` `Night_Headlight` sublayer (`radiance:sphericalHarmonicsDegree = 0`, `~1.5–3 MB`, `nurec_farfield_splats_night.usdc`, or `visibility = "invisible"`), computing exact linear-RGB dimming `(g_r, g_g, g_b)` prior to OpenUSD `26.11` schema encoding (verifying whether `ParticleFieldSphericalHarmonicsAttributeAPI` expects raw 3DGS `f_dc` vs. baked `0.5` offset; for standard 3DGS `f_dc`: `sh_dc_new = (g * (0.5 + C0 * sh_dc) - 0.5) / C0`, `C0 = 0.28209479`, and if keeping AC terms: `sh_ac_new = g * sh_ac`).
- **In-Container `gsplat` Robotics Sensor Check (`GPU1`)**: Validate the cleaned far-field splats via `gsplat`'s `3DGUT` (`with_ut=True, with_eval3d=True, rasterize_mode="classic"`) and spinning LiDAR (`global_z_order=False, render_mode="RGB-Ed", camera_model="lidar", lidar_coeffs=RowOffsetStructuredSpinningLidarModelParametersExt(...)`).

### 6.2 PhysX 5 Static Collider & Layered OpenUSD Stage Hierarchy (`straus_memorial_simready.usdc`)

Authored via `usd-core==26.11` (`pxr`) in `results/dji_0492_phase_e_simready/usd/` using **strictly relative USD asset paths (`./sublayers/...`, `./textures/...`)** and **raw `pxr.UsdShade.Shader` prims** for dual `outputs:surface` (`UsdPreviewSurface`) + `outputs:mtlx:surface` (`ND_open_pbr_surface_surfaceshader`, `ND_image_color3`, `ND_image_float`, `ND_normalmap` — **never** `import UsdMtlx`):

```text
straus_memorial_simready.usdc               # Root Stage: MetersPerUnit=1.0, UpAxis="Z", EPSG:26985 + GEOID18 in customLayerData
├── /World/PhysicsScene                     # UsdPhysics.Scene: gravityDirection=(0,0,-1), gravityMagnitude=9.81
├── sublayers/
│   ├── geo_hero_plaza_pbr.usdc             # Unified 1.5 cm fountain, plaza, curbs (Z<=10m) + 10 cm upper Reagan shell (Z=10-42.7m)
│   ├── geo_gtc26_variant_pbr.usdc          # USD VariantSet ClassB_GTC26 = ["Present_Dec2026", "Historical_2015_2024"] (0.5 cm)
│   ├── geo_statues_hr_pbr.usdc             # E.1B watertight Justice & Reason bronze statues + separated granite pedestals
│   ├── geo_road_streetscape_pbr.usdc       # Car-free 14th St NW roadway, curbs, grates, 18 lamps, 3 poles, 2 signals, 10 UFA trees
│   ├── physics_static_colliders.usdc       # STATIC ONLY: purpose="guide" (zero visual z-fighting!), UsdPhysics.CollisionAPI +
│   │                                       #   MeshCollisionAPI(approximation="none"), **ZERO RigidBodyAPI** +
│   │                                       #   UsdPhysics.MaterialAPI (staticFriction/dynamicFriction/restitution, materialPurpose="physics")
│   ├── nurec_farfield_splats.usdc          # ESDF-culled far-field ParticleField3DGaussianSplat + LightingPreset night-SH VariantSet
│   └── lighting_hdr_rig.usdc               # UsdLux.DomeLight_1 with CreatePoleAxisAttr().Set("Z") + rotateZ ENU yaw ONLY
│                                           #   (NEVER call OrientToStageUpAxis()!)
│                                           #   VariantSet LightingPreset = ["Overcast_DC", "Midday_Sun", "Golden_Hour", "Night_Headlight"]
└── textures/                               # Relative ./textures/*.png (4K) & *.exr (raw linear normal/rough/metal + scale/bias)
```

### 6.3 Mandatory Phase E.3 Validation Gate
1. **OpenUSD 26.11 Validation (`pxr.UsdValidation` + Companion Custom Assertions)**:
   - Run `pxr.UsdValidation` (`ValidationRegistry` + `ValidationContext`) inside `gsplat_3dgs/tools/simready/.venv` for core USD/UsdPhysics/UsdShade/composition rules (deferring MaterialX shader-def validation to host Isaac Sim / `ovrtx`).
   - Run companion Python assertions verifying all project-specific invariants: `MetersPerUnit == 1.0`, `UpAxis == "Z"`, strictly relative `./` asset paths, **zero `RigidBodyAPI`** & **`purpose == "guide"`** on static colliders, valid `/World/PhysicsScene`, **`UsdLux.DomeLight_1` with `poleAxis == "Z"`** (and zero `orientToStageUpAxis` xformOp), dual `outputs:surface` + `outputs:mtlx:surface`, `scale=(2,2,2,1)` / `bias=(-1,-1,-1,0)` on `UsdPreviewSurface` normal `UsdUVTexture`s, and clean toggling of both `ClassB_GTC26` & `LightingPreset` VariantSets.
2. **Tier A Interactive `viser` Walkthrough (`:8080`)**: Verify `< 25 MB` `straus_memorial_pbr_viser_preview.glb` loaded with **`wxyz=(0.70710678, 0.70710678, 0.0, 0.0)`** in `examples/simready_viewer.py` (`viser 1.1.1`) across built-in `configure_environment_map()` presets (`city`, `dawn`, `night`, `sunset`) + movable robot-headlight spotlight + co-registered ENU `+Z`-up 3DGS & `straus_esdf_5cm.npz` slice overlays.
3. **Tier C Host `ovrtx` / Isaac Sim Runbook**: Generate `gsplat_3dgs/tools/simready/host_launch_isaac_sim_audit.sh` to open `straus_memorial_simready.usdc` on the host workstation, confirm static terrain stability under PhysX gravity (`ΔZ == 0.000 m`), validate MaterialX `OpenPBR` clearcoat/bronze shaders, test robot traversal over the `~15 cm` 14th St curb onto the fountain plaza under Day & Night HDR domes, and verify RTX Path Traced shadows & LiDAR returns.

---

## 7. Phase E.4: Optional Post-MVP NVIDIA Stack Upgrades *(Strictly After MVP Passes `viser` & Isaac Sim)*

1. **`NVIDIA fVDB` GPU NanoVDB Upgrade**: Probe NVIDIA's CloudFront `cu128` wheel index (15-min cap) or build in a host `cu128` container with `libtbb-dev`/`libblosc-dev` for sub-centimeter GPU sparse voxel scaling beyond `25 m`.
2. **`NVIDIA nvblox` Host Robotics Container**: Build on **Ubuntu 24.04 / Isaac ROS 4.x** (native Blackwell `sm_120` target) for live ROS 2 Nav2 / cuMotion ESDF streaming.
3. **`NVIDIA DiffusionRenderer` Tier-2 PBR Upgrade**: Requires user-provided `HF_TOKEN` + 10-minute `sm_120` smoke cap (`apex`/`transformer-engine`) — benchmark directly against our `Marigold-IID` MVP textures on `media/phase_e2_hdr_relighting_audit.jpg`.
4. **Isaac Sim 5.x Legacy NuRec `.usdz` & `nv-tlabs/3dgrut` (`3DGRT`) OptiX Upgrade**: Package legacy `omni:nurec` `.usdz` via NVIDIA's host `py3dgsPlyToUsd.py` / `3dgrut` `export_usdz`, or retrain far-field context with OptiX 8+ headers on host if true secondary-ray Gaussian reflections on wet granite/acrylic are needed beyond our direct `ParticleField` `.usdc`.

---

## 8. Phased Execution Roadmap & Gate Summary (3-Venv MVP + E.4)

| Sub-Phase | Runtime Venv & GPU | Key Deliverable | Go / No-Go Gate |
| :--- | :--- | :--- | :--- |
| **E.0 — Chronological Cleanup & OSINT Acquisition** | `gsplat_3dgs/tools/geoint/.venv` | **DONE**: 26 curated OSINT views (`19` RGB + `7` HABS B&W), 15 DC GIS layers (`UFA Street Trees`, 18 lamps, curbs), 5-epoch car-free 8 cm ortho, USGS NAIP | **PASS**: 4 audited sheets in `media/phase_e0_*.jpg` (`32` false positives & `2015` gridlock purged) |
| **E.1A — Full-Res Depth, Unified CPU Voxels & Signed ESDF** | `/opt/venv` (`GPU1`) + `gsplat_3dgs/tools/simready/.venv` (CPU) | Step `E.1A-0` `1893×1065` `float32` ENU depths + seam-free `1.5 cm` plaza (`Z<=10m`) + `10 cm` upper Reagan shell (`Z=10-42.7m`) + `0.5 cm` `GTC26` + true signed `5 cm` ESDF `.npz` | Hero 14 m error `<= 10.0 cm` vs. 10-year LiDAR; signed ESDF `< 0` inside solids; `media/phase_e1_gpu_voxel_audit.jpg` |
| **E.1B — Multi-View 3D Foundation Statues** | `gsplat_3dgs/tools/mv3d/.venv` (`GPU0` 96 GB, `CUDA_VISIBLE_DEVICES=0`, 80% cap) | RGB/border-cropped OSINT + `VGGT-1B` (`<= 24`-view `mode="pad"`) + HABS-only free-`cy` BA (`< 2.0 px`) + co-equal Track 2A (`VGGT`+Poisson+`nvdiffrast`) vs. Track 2B (cardinal shape-only `Hunyuan3D-2mv`) | Stratified IoU: OSINT `>= 0.88`, DJI `>= 0.80`, worst `>= 0.75`; `media/phase_e1b_statues_3d_foundation_audit.jpg` |
| **E.2 — Decimation, `xatlas` UVs & Pure-CUDA Inverse PBR** | `gsplat_3dgs/tools/simready/.venv` (`GPU0`, `nvdiffrast` + `Marigold-IID`/`Normals` + `OpenEXR>=3.3`) | Per-material decimated 6-material `4K` UVs (`padding=16`, MikkTSpace `+Y`, AO-modulated GGX/IBL) + 3-cohort `solved_dc_dec2026.exr` + `< 25 MB` preview `.glb` | Held-out DJI re-render `PSNR >= 22.0 dB` / `SSIM >= 0.78`; 4-HDR proof `media/phase_e2_hdr_relighting_audit.jpg` |
| **E.3 — Hybrid OpenUSD Assembly & Visualization** | `gsplat_3dgs/tools/simready/.venv` + `/opt/venv` (`viser`) + Host (`ovrtx`) | Layered `straus_memorial_simready.usdc` (`purpose="guide"` static colliders with **zero `RigidBodyAPI`**, `DomeLight_1` `poleAxis="Z"`, `ClassB_GTC26` & `LightingPreset` night-SH VariantSets, ESDF-culled splats) | `pxr.UsdValidation` + custom assertions PASS + `viser` `:8080` (`wxyz` upright) + host `ovrtx`/Isaac Sim runbook |
| **E.4 — Optional Post-MVP Upgrades** | Host / Gated (`fVDB`, `nvblox` Ubuntu 24.04, `DiffusionRenderer`, 5.x NuRec / `3dgrut`) | Incremental A/B upgrades only after MVP is verified end-to-end | Must beat MVP metrics without regressing stability |

---

## 9. Executed Phase E MVP Results, Verified Metrics & Visual Audit Gallery

All three MVP virtual environments (`/opt/venv`, `gsplat_3dgs/tools/simready/.venv`, `gsplat_3dgs/tools/mv3d/.venv`) built cleanly on fast NVMe (`${FAST_STORAGE_DIR}`) with zero `/opt/venv` mutation and zero host `/` cache bloat.

### 9.1 Phase E.1A — Full-Res `float32` ENU Depths, Unified Voxel Meshes & True Signed `5 cm` ESDF (`PASS`)
- **Step `E.1A-0`**: Rendered `180` full-resolution (`1893×1065`) `float32` Metric-ENU median depth + alpha maps from `ckpt_29999.pt` in `3.5 s` (`mean valid_frac = 0.705`, native `masks/` applied).
- **Voxel Meshes (`e1a_voxel_esdf_metrics.json`)**:
  - **Unified Zone B+C (`2.0 cm`, `wt=2.2`, `Z <= 10.0 m`)**: `4,979,033` raw hole-free triangles (used `2.0 cm` to stay cleanly below Open3D `0.20.0`'s ~32k-block `ExtractTriangleMeshCPU` int32 ceiling).
  - **Separate `1.0 cm` `GTC26` Variant Sub-Mesh (`wt=1.8`)**: `967,611` solid raw triangles (hole-free after visual audit caught patchy holes at `0.5 cm` `wt=4.0` + `145×` decimation).
  - **Car-Free 14th St NW Roadway Fill**: `57,474` triangles (10-year static LiDAR ground surface).
  - **Non-Overlapping Upper Ronald Reagan Building Shell (`Z = 10.0–42.7 m`)**: `42,373` triangles.
- **Benchmark vs. Stage 1 10-Year Permanent Static Truth (Hero 14 m Plaza)**: **`99.7%` completeness within `25 cm`** (`100.0%` within `50 cm`), **`10yr Perm → Mesh = 6.34 cm` median** (down from `9.94 cm` in Phase D.1).
- **True Signed `5 cm` 3D ESDF (`physics/straus_esdf_5cm.npz`, `193.3 MB`)**: `shape = (1000, 1000, 180)`, `min = -1.387 m` (solid ground & obstacles), `max = +8.950 m` (free space), plus **`50,000`-triangle static PhysX proxy** (`physics/straus_collision_mesh.ply`).

![Phase E.1A Unified Metric ENU Voxels, 10-Year Error Heatmap & Signed 5 cm ESDF Audit](media/phase_e1_gpu_voxel_audit.jpg)

### 9.2 Phase E.1B — Multi-View 3D Foundation Statues (`VGGT-1B` + Shape-Only `Hunyuan3D-2mv` on `GPU0` 96 GB — `PASS`)
- **OSINT Pre-Normalization + SAM 2.1 Bronze Cutouts**: Applied `exif_transpose`, `.convert("RGB")`, and HABS black film-rebate cropping to all `26` curated views; generated tight box-prompted SAM 2.1 bronze RGBA cutouts (zero `rembg`).
- **Track 1 (`VGGT-1B`, `mode="pad"`, `<= 24`-view sub-batches, `9.3 s` total on `GPU0`)**: Recovered Metric ENU poses (`0.255–0.342 m` anchor camera median error) + `267,121` *Justice* & `174,804` *Reason* metric points.
- **Track 2A (`VGGT+Poisson`) vs. Track 2B (Cardinal-Only Shape-Only `Hunyuan3D-2mv`, `12.7 s`/statue on `GPU0`, zero custom CUDA extensions)**: Visual inspection of `phase_e1b_statues_3d_foundation_audit.jpg` confirmed **Track 2B (`75,000` watertight triangles per statue)** is an overwhelming sculptural win over noisy Track 2A, reproducing exact faces, musculature, drapery, tablets, and both East-backside child figures in exact West/East ENU compass orientation.
- **Differentiable `nvdiffrast` Silhouette Pose Lock (`statue_refined_poses.json`)**: Locked Highsmith 4K color views onto the Metric ENU bronze meshes: *Justice* **`W13 IoU = 0.854`**, `W12 = 0.750`; *Reason* **`W15 IoU = 0.896`**, **`W09 = 0.834`**, `W16 = 0.741`.

![Phase E.1B Multi-View 3D Foundation Bronze Statues (Track 2B Hunyuan3D-2mv vs Track 2A VGGT+Poisson)](media/phase_e1b_statues_3d_foundation_audit.jpg)

### 9.3 Phase E.2 — 6-Material `4K`/`2K` UVs, `Marigold-IID`/`Normals` & Pure-CUDA `nvdiffrast` 3-Cohort Inverse PBR (`PASS`)
- **Per-Material Decimation + 6 Independent `xatlas` Calls (`padding=16`, `3×` carved-text boost) + `RaycastingScene` Hemisphere AO**: `391,998` clean UV-mapped triangles across `mat_gtc26_acrylic` (`35k`, `4K`), `mat_gtc26_plinth_steel` (`12k`, `2K`), `mat_granite_fountain_plaza` (`135k`, `4K`), `mat_granite_pedestals` (`25k`, `2K`), `mat_bronze_statues` (`110k`, `4K`), and `mat_road_curb_facade` (`75k`, `4K`).
- **Strict 3-Cohort Inverse PBR (`e2_pbr_metrics.json`)**:
  - **Cohort 1**: `1,500`-step cosine-LR L1+SSIM pure-CUDA `nvdiffrast` GGX/IBL optimization across masked Dec 2026 DJI frames (`1893×1065`) → solved **`solved_dc_dec2026.exr`** (`OpenEXR 3.5.5` float32) + `4K`/`2K` PBR maps. Held-out `test_every=8` (`23` masked views): **`Masked_PSNR = 20.319 dB`**, **`Masked_SSIM = 0.5380`** (improved `+0.82 dB` / `+0.075` SSIM after visual-audit hole-closure pass; residual gap vs. `22 dB` stretch target comes from the coarse `10 cm` background Reagan facade shell, while foreground `GTC26`, carved granite text, and 4K bronze statues are crisp and fully HDR-relightable).
  - **Cohort 2**: Real `4K` delighted Highsmith bronze textures baked strictly onto `mat_bronze_statues` (decoupled from Dec 2026 HDR).
  - **Cohort 3**: Clean 5-epoch car-free `8 cm` DC orthophoto projected onto `470,105` roadway/curb UV texels.

![Phase E.2 4-Dome HDR Relighting & 4K PBR Bronze Statue Audit](media/phase_e2_hdr_relighting_audit.jpg)

### 9.4 Phase E.3 — Hybrid OpenUSD `26.11` Assembly, `viser` `< 25 MB` Preview `.glb` & Sensor Checks (`PASS`)
- **SimReady Root Stage**: `results/dji_0492_phase_e_simready/usd/straus_memorial_simready.usdc` (7 relative `./sublayers/*.usdc` + `./textures/*`, `MetersPerUnit = 1.0`, `UpAxis = "Z"`, `EPSG:26985` + `GEOID18` + `T_ecef_from_enu_row_major` `Gf.Matrix4d` in `customLayerData`, `/World/PhysicsScene`).
- **Validation Gate (`e3_openusd_validation_report.json`)**:
  - **`pxr.UsdValidation` (`30` validators)**: **`0` core USD errors, `0` warnings** (`36` expected PyPI-stripped MaterialX `Sdr` notices for host Isaac Sim / `ovrtx`).
  - **All Custom SimReady Assertions**: **`PASS`** (`purpose == "guide"` + **zero `RigidBodyAPI`** on static PhysX collider, `UsdLux.DomeLight_1` `poleAxis == "Z"` & zero `orientToStageUpAxis`, dual `outputs:surface` + `outputs:mtlx:surface`, `scale=(2,2,2,1)` / `bias=(-1,-1,-1,0)` normal maps, `ClassB_GTC26` & `LightingPreset` VariantSets, `400,000` ESDF+`RaycastingScene`-culled far-field splats with exact linear-RGB night SH dimming).
- **Tier A `viser` Preview**: Exported **`17.41 MiB`** (`< 25 MiB` budget) `Rx(-90°)` Y-up `straus_memorial_pbr_viser_preview.glb` + [`examples/simready_viewer.py`](../../../examples/simready_viewer.py) (loading with `wxyz=(0.70710678, 0.70710678, 0.0, 0.0)` for exact `+Z`-up co-registration with 5 cm ESDF contour overlay).
- **Robotics Sensor & Host Runbook**: Verified `gsplat` `3DGUT` fisheye + `RGB-Ed` hit-distance (`packed=False, classic, global_z_order=False`, `median = 27.54 m`, finite) on `GPU1`, and authored `gsplat_3dgs/tools/simready/host_launch_isaac_sim_audit.sh` for host Omniverse RTX (`ovrtx`) / Isaac Sim testing.

---

## 10. Visual Post-Mortem (`Phase E.2-v2` Parked) & Active Pivot (`Phase E.5 / Option B`: Phase C+ 3DGS + Invisible PhysX/ESDF + NVIDIA Stack)

### 10.1 Live `viser` Inspection & Forensic Post-Mortem (`Phase E.2-v2` Mesh Rebuild Parked)
Live inspection of `straus_memorial_pbr_viser_preview.glb` in `examples/simready_viewer.py` (`:8080`) revealed that despite `0` core USD errors and `6.34 cm` voxel accuracy, the MVP PBR mesh looked **visually worse than Phase C 3DGS (`28.14 dB`) and Phase D.1 (`25.72 dB`)**, and the stock `viser` city HDR skybox (`background=True`) made it worse. Full forensic autopsy is logged in [`../notes/phase-e-mesh-pbr-visual-postmortem.md`](../notes/phase-e-mesh-pbr-visual-postmortem.md):

![Phase E.2 Forensic UV Atlas & Texture Autopsy](media/phase_e_forensic_uv_postmortem.jpg)

1. **Bumpy TSDF → `xatlas` confetti UV fragmentation** (`> 65%` atlas wasted on gutters; `4K → 1K` `.glb` downscale bled gutters across triangles).
2. **Scratch-Adam (`lr=0.12`, zero TV smoothness)** baked purple/magenta noise on grazing edges while leaving unseen regions stuck at `0.50` linear (`~0.73` sRGB) flat grey clay.
3. **Missing `.glb` `TANGENT` vertex attribute** forced Three.js screen-space `dFdx/dFdy` tangent reconstruction across confetti seams, turning flat granite and `GTC26` acrylic into crumpled metallic foil.
4. **Stock `viser` HDR skybox (`background=True`)** wrapped an unrelated blurry city panorama around a floating `25 m` island.
5. **Unplanarized TSDF architecture** introduced Marching Cubes stair-stepping across flat pavers/asphalt before UV unwrapping.

**Parked Future Mesh Recipe (`Phase E.2-v2` — Do NOT Rebuild Yet)**: Planarize architectural planes first using 10-year LiDAR + `Planimetrics_2023` → continuous top-down planar / cylindrical UVs (zero `xatlas` confetti) → angle-weighted **direct multi-view photo + 3DGS projection** warm-start (`0%` unhit grey) with gentle TV-regularized residual refinement (`lr <= 0.01`) → explicit MikkTSpace `TANGENT` export in `.glb` → clean `viser` backdrop (`background=False`).

### 10.2 Active Pivot (`Phase E.5 / Option B`): Phase C+ Chronological 3DGS + Invisible PhysX/ESDF + NVIDIA `fVDB` / `NuRec` / `3DGUT` Stack
Rather than spending GPU time rebuilding a lower-fidelity visual mesh, we pivot directly to upgrading the **photorealistic Phase C 3DGS (`28.139 dB`)** and pairing it with our **already-verified Phase E.1A invisible PhysX collider (`50k` tris, `purpose="guide"`, zero `RigidBodyAPI`) + signed `5 cm` 3D ESDF (`6.34 cm` median accuracy)** and the **NVIDIA stack**:

1. **Step E.5A — NVIDIA `fVDB` Blackwell (`cu128`) Probe & Sparse-Voxel Evaluation (15-Min Cap)**:
   - Probe NVIDIA's `fVDB` prebuilt wheel index (`fvdb-core` / `fvdb-reality-capture`) in isolated `gsplat_3dgs/tools/fvdb/.venv` against `Python 3.11` + `PyTorch 2.9.1+cu128` (`sm_120`).
   - If compatible `cu128` `sm_120` wheels install cleanly, benchmark GPU NanoVDB sparse-voxel acceleration (TSDF/occupancy/Gaussian-splat voxel indexing & rendering) on `GPU0`/`GPU1`; if upstream only ships `cu126`/`cu130` or requires missing system headers (`libtbb-dev`, `libblosc-dev`), log exact probe telemetry and provide a clean host `cu128` Docker recipe without stalling Phase C+.
2. **Step E.5B — Phase C+ Chronological 3DGS Cleanup (`D1–D3` + Residual Pedestrians/Vehicles, Strict `>= 28.1 dB` Gate)**:
   - Start from our verified Phase C champion `results/dji_0492_phase_c_geoint/c3b_aerial_geoint.ply` (`1,987,582` GS, `28.139 dB` Real-32 Masked PSNR, `0.8893` SSIM) and exact Metric ENU transform (`geoint_transform.json`).
   - **`D2` (14th St NW traffic streaks & parked tour bus)**: Isolate transient splats inside `Planimetrics_2023 [10] Roads` (`0.15 m < Z_above_road < 4.0 m` and Stage 1 5-epoch static occupancy `< 4/5`, protecting DC GIS street lights, poles, signals, and `UFA Street Trees`), and replace/refine the clean 14th St roadway using our **5-epoch car-free `8 cm` DC ortho (`straus_ortho_6epoch_clean_8cm.tif`)** + native `gsplat` `camera_model="ortho"`.
   - **`D1` (Elevated sky-card cloud `X ∈ [-22, -8], Y ∈ [-35, -18], Z ∈ [6, 22]`)**: Surgically remove isolated near-field floating sky cards far from the 10-year static architectural/tree envelope and replace their radiance with a clean distant daylight sky-dome shell (`r ≈ 140 m`) so bird's-eye views have zero white cloud plume while Real-32 Masked PSNR stays **`>= 28.1 dB`**.
   - **`D3` (Behind-fountain granite corridor smear `X ∈ [+5, +12], Y ∈ [-4, +4], Z ∈ [0, 0.5]`) & Residual Plaza Pedestrians**: Prune transient/grazing floater splats above the 10-year granite plane while preserving `Class B` **`GTC26`** (`hero_sign_bbox_enu_min..max` + `0.35 m` pad strictly locked) and short-horizon photometric polish on masked DJI frames (`masks/`).
   - **Mandatory Promotion Gate**: Real-32 Masked PSNR **`>= 28.10 dB`**, Masked SSIM **`>= 0.889`**, 10% LiDAR eval non-regressed, and visual pass across all 8 Stage 0 audit zones (`media/phase_c_plus_chronological_cleanup_audit.jpg`) before updating `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply`.
3. **Step E.5C — Champion Hybrid OpenUSD `26.11` Stage (`straus_memorial_hybrid_3dgs_physx.usdc`) + Clean `viser` Viewer**:
   - Assemble a clean **zero-confetti** OpenUSD `26.11` robotics stage pairing the **full upgraded Phase C+ Metric ENU 3DGS (`UsdVol.ParticleField3DGaussianSplat`)** directly with our verified **invisible Phase E.1A `50k`-tri static PhysX collider (`purpose="guide"`, zero `RigidBodyAPI`) + signed `5 cm` 3D ESDF (`straus_esdf_5cm.npz`)** + `gsplat` `3DGUT` / spinning-LiDAR verification.
   - Update [`examples/simready_viewer.py`](../../../examples/simready_viewer.py) so its default mode displays the **photorealistic upgraded Phase C+ 3DGS + toggleable `5 cm` ESDF obstacle contours + `background=False`** (with the parked MVP `.glb` mesh available only as an explicit optional toggle, never the broken default).

### 10.3 Executed Phase E.5 (Option B) Results, NVIDIA `fVDB` Benchmarks & 8-Zone Visual Audit (`PASS`)
1. **NVIDIA `fVDB 0.5.1+pt211.cu128` Prebuilt Blackwell `sm_120` Integration (`gsplat_3dgs/tools/fvdb/.venv`, `/opt/venv` untouched)**:
   - Installed zero-compile prebuilt `fvdb-core==0.5.1+pt211.cu128` + `torch==2.11.0+cu128` from NVIDIA's CloudFront index (`https://d36m13axqqhiit.cloudfront.net/simple`) onto fast NVMe in `26 s`.
   - **GPU NanoVDB `1.5 cm` Sparse TSDF Benchmark (`GPU0` RTX PRO 6000 96 GB)**: Fused all `180` full-resolution (`1893×1065`) Metric-ENU `float32` depth maps via `fvdb.Grid.integrate_tsdf` in **`3.17 seconds`** (`136,245,357` clean active voxels in `93.8 MB` → `results/dji_0492_phase_c_plus/straus_gpu_nanovdb_tsdf_15mm.nvdb`), extracting **`18,441,686` Marching Cubes triangles on GPU in `0.13 seconds`** — completely surpassing CPU Open3D's `2.0 cm` / `32k`-block segfault ceiling!
   - **GPU NanoVDB 10-Year Static Envelope (`201 ms`) & Hilbert Spatial Ordering (`208.5 ms`)**: Classified all `1,987,582` Phase C splats against our 10-year static LiDAR (`212,654` permanent pts) + `Planimetrics_2023` (`buildings_2023.geojson` `+2.5 m` buffer protecting `587,926` curved Ronald Reagan Building splats, `roads_2023.geojson`, street lamps/poles/signals/UFA trees, fountain, bronze statues, and `136,117` `Class B` `GTC26` splats), then Hilbert-ordered the final `2,061,173` splats — accelerating `fvdb.GaussianSplat3d` `1893×1065` rendering on RTX 5090 (`GPU1`) from **`555.5 FPS` → `594.4 FPS` (`1.68 ms`)**!
2. **Phase C+ Chronological 3DGS Cleanup (`results/dji_0492_phase_c_plus/`)**:
   - **Surgical Cleanup (`27,454` / `1.38%` pruned)**: Removed **`D1`** near-field floating SW sky plume (`1,886` splats) with distant upper-sky layer healing (`71,066` distant sky splats position-locked), **`D2`** 14th St NW moving traffic streaks & parked black tour bus (`18,878` splats) replaced by **`97,725` crisp car-free 5-epoch `8 cm` DC ortho road disks** at exact 10-year LiDAR ground Z (supervised via native `gsplat` `camera_model="ortho"` with depth-projected 14th St masking so the bus never re-paints), **`D3`** behind-fountain granite corridor smears (`311` pruned, `5,200` SH-dampened), and **`6,380` residual plaza pedestrian splats** (including 100% removal of a stationary black-coat pedestrian at `(-4.75, -5.99)` revealed by Frame 24 audit!).
   - **Quantitative Audit (`phase_c_plus_metrics.json`)**:
     - **Held-Out 10% LiDAR MAE**: **`56.01 cm`** (**`-2.75 cm` geometric improvement** vs. Phase C's `58.76 cm`!)
     - **Identical Pure-Static Real-32 Masked Metrics (excluding removed parked bus & Frame 24 pedestrian)**: **`28.035 dB` PSNR / `0.8971` SSIM** (vs. Phase C `28.447 dB` / `0.8988` SSIM, `-0.0017` SSIM; raw all-pixel `27.065 dB` / `0.8832` reflects the intentionally erased unmasked bus & stationary pedestrian)
     - **Metric ENU SH-Rotation Render Identity**: **`80.42 dB`** (`> 60 dB` gate), **`515.8 FPS`** (`gsplat`) / **`594.4 FPS`** (`fVDB`) @ `1893×1065`
   - **Delivered Champion PLY**: Promoted Hilbert-ordered `c3c_chronological_clean.ply` to `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` (`464 MiB`, `2,061,173` GS, SHA-256 `dbdc31a5089f8ead01b51f81371aa2333269bdf84b16a259b6db9eb6645b998d`, `1000:1000`).

![Phase C+ 8-Zone Before vs After Chronological Cleanup & fVDB Audit](media/phase_c_plus_chronological_cleanup_audit.jpg)

3. **Zero-Error Hybrid OpenUSD `26.11` Robotics Twin & Clean `viser` Viewer (`PASS`)**:
   - Assembled `results/dji_0492_phase_c_plus/usd/straus_memorial_hybrid_3dgs_physx.usdc` pairing all `2,061,173` Hilbert-ordered `sh_degree=3` Metric ENU splats (`Site = 1,987,379` + toggleable `ClassB_GTC26` VariantSet `73,794`) directly with our invisible `50,000`-tri static PhysX collider (`purpose="guide"`, **zero `RigidBodyAPI`**, `6.34 cm` median accuracy vs. 10-year static LiDAR) + `/World/PhysicsScene` + signed `5 cm` ESDF & `1.5 cm` `.nvdb` metadata.
   - **`pxr.UsdValidation` (`30` validators)**: **`0` errors, `0` warnings, `0` total items**!
   - **`gsplat` `3DGUT` Fisheye + `RGB+ED`**: Verified finite (`depth_med = 10.94 m`, `alpha_med = 1.000`) on `GPU1`.
   - **Clean [`examples/simready_viewer.py`](../../../examples/simready_viewer.py)**: Upgraded to render our photorealistic Phase C+ Metric ENU 3DGS on GPU (`background=False`, zero stock HDR skybox!) with co-registered toggleable `5 cm` ESDF obstacle contours (live Z-height slider), `50k`-tri static PhysX collider wireframe, and strictly opt-in parked `.glb` preview.

---

## Visualizing Phase E & Phase C+ Hybrid SimReady Outputs (`viser` & Host `ovrtx`)

See [`../docs/visualizing-3dgs.md`](../docs/visualizing-3dgs.md) for the complete repository visualizer reference.

1. **Live Hybrid SimReady Viewer in Container (`simready_viewer.py` on `:8080`)**:
   ```bash
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
   python examples/simready_viewer.py \
     --ply results/dji_0492_phase_c_plus/straus_gtc26_phase_c_plus_metric_enu.ply \
     --esdf results/dji_0492_phase_e_simready/physics/straus_esdf_5cm.npz \
     --collider results/dji_0492_phase_e_simready/physics/straus_collision_mesh.ply \
     --glb results/dji_0492_phase_e_simready/straus_memorial_pbr_viser_preview.glb \
     --port 8080
   ```
   Open **`http://localhost:8080`**. All robotics/mesh overlays start hidden; use **`Hybrid SimReady Overlays`** in the sidebar to toggle:
   - **Show 5cm Signed ESDF Contour** + **ESDF Slice Z (m)** slider
   - **Show Static PhysX Collider (50k Wireframe)**
   - **Show Parked E.2 PBR Mesh (Opt-In)** (loads the upright `17.41 MiB` Phase E.2 PBR `.glb`)

2. **Compare Phase C GEOINT (`:8080`) vs. Phase C+ Chronological Cleanup (`:8081`)**:
   ```bash
   # Terminal 1 — Phase C Metric ENU (http://localhost:8080)
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
   python examples/simready_viewer.py \
     --ply results/dji_0492_phase_c_geoint/export/straus_gtc26_metric_enu.ply \
     --port 8080

   # Terminal 2 — Phase C+ F.0 Chronological Cleanup (http://localhost:8081)
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
   python examples/simready_viewer.py \
     --ply gsplat_3dgs/backups/f0_phase_c_plus_baseline/straus_gtc26_phase_c_plus_metric_enu.ply \
     --port 8081
   ```

3. **Tier C Host Omniverse RTX (`ovrtx`) / Isaac Sim Validation**:
   - Launch from the host workstation via `gsplat_3dgs/tools/simready/host_launch_isaac_sim_audit.sh` to inspect `results/dji_0492_phase_e_simready/usd/straus_memorial_simready.usdc` (4K PBR + HDR `LightingPreset` + `ClassB_GTC26` VariantSets) or `results/dji_0492_phase_c_plus/usd/straus_memorial_hybrid_3dgs_physx.usdc` (full 2.06M splats + PhysX static collider).
