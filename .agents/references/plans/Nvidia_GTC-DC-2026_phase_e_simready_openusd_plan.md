# Phase E Master Plan: SimReady OpenUSD Digital Twin — GPU Voxels (`fVDB`/`nvblox`), Inverse PBR & HDR Relighting (`nvdiffrecmc`/`DiffusionRenderer`), OSINT High-Res Reconstruction & Hybrid RTX (`NuRec`/`3DGRT`)

- **Status**: **Phase E.0 OSINT Data Downloaded & Visually Audited** (Stored on `gsplat_3dgs` / `/mnt/models_fast`, 2.4 TB free); **Ready for E.0 Relocalization & E.1–E.3 Execution**
- **Parent Plan**: [`Nvidia_GTC-DC-2026_plan.md`](Nvidia_GTC-DC-2026_plan.md)
- **Phase C GEOINT Plan**: [`Nvidia_GTC-DC-2026_phase_c_geoint_plan.md`](Nvidia_GTC-DC-2026_phase_c_geoint_plan.md)
- **Phase D Validation & Mesh Plan**: [`Nvidia_GTC-DC-2026_phase_d_validation_chronology_and_mesh_plan.md`](Nvidia_GTC-DC-2026_phase_d_validation_chronology_and_mesh_plan.md)
- **Empirical Findings Note**: [`../notes/chronological-geoint-and-3dgs-vs-2dgs-findings.md`](../notes/chronological-geoint-and-3dgs-vs-2dgs-findings.md)
- **Target Hardware (Dual Blackwell)**:
  - **`GPU0` — NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM, `sm_120`)**: Heavy inverse-rendering / video-diffusion (`DiffusionRenderer`), `nvdiffrecmc` Monte Carlo path tracing, high-resolution `fVDB` sparse voxel grids.
  - **`GPU1` — NVIDIA GeForce RTX 5090 (32 GB VRAM, `sm_120`)**: `gsplat` (`3DGS` / `2DGS` / `3DGUT`), `nvdiffrast` UV baking, `3DGRT` / `NuRec` validation, interactive `viser` viewer.
- **Storage Policy**: All tool venvs, downloads, OSINT media, caches, voxel grids, and OpenUSD exports route to fast NVMe (`gsplat_3dgs/` → `/mnt/models_fast/gsplat/`, >2.3 TB free). Primary `/` NVMe (~100 GB free) and `/opt/venv` stay strictly untouched.

---

## 0. Executive Summary: Why Phase E Is Required for Robotics & HDR

Phases A–D proved two complementary facts (see [`chronological-geoint-and-3dgs-vs-2dgs-findings.md`](../notes/chronological-geoint-and-3dgs-vs-2dgs-findings.md)):
1. **Standard 3DGS (`Phase C`, `28.14 dB`) cannot natively relight under HDR domes or robot headlights**: Illumination is baked into Spherical Harmonics (`sh0`/`shN`), so changing sun angle, testing night operations, casting dynamic robot shadows, or running PhysX contact/collision fails.
2. **Raw CPU TSDF vertex-colored meshes (`Phase D.1`, `2.10M` tris @ `2.5 cm`) look blurry and incomplete**: `2.5 cm` flat per-vertex RGB loses carved text and metallic/acrylic reflectance, hard depth truncation leaves black voids around the plaza, and grazing handheld views under-resolve **14th St NW (roadway)**, the **Oscar Straus Memorial fountain**, and both **Adolph Weinman bronze statues (*Liberty of Worship / Justice* and *The Voice of Reason*)**.

**Phase E bridges real-to-sim for Physical AI / Isaac Sim** by combining:
- **E.0**: Chronological pedestrian & vehicle eradication + targeted **OSINT multi-sensor reconstruction** (DC GIS Planimetrics/Lights/Breaklines + multi-epoch car-free orthophotos + Library of Congress HABS / Wikimedia Commons high-res `.tif` statue & fountain photography).
- **E.1**: GPU sparse voxels (**`NVIDIA fVDB`** + **`NVIDIA nvblox`**) replacing CPU Open3D for finer hero resolution (`0.5–1.0 cm`), ESDF robot collision fields, and native OpenUSD export — paired with **Multi-View 3D Foundation Models (`VGGT`/`MASt3R` + `Hunyuan3D-2mv`/`TRELLIS` Multi-View on `GPU0` 96 GB)** to reconstruct watertight, high-detail bronze statues (*Justice* & *Reason*) locked to real 4K silhouettes and pedestals.
- **E.2**: Inverse rendering (**`NVIDIA DiffusionRenderer`** + **`NVIDIA nvdiffrecmc`** + `xatlas`/`nvdiffrast`) replacing flat vertex colors with **4K lighting-free PBR UV maps (`Albedo`, `Roughness`, `Metallic`, `Normal`) + solved HDR environment lighting** (`OpenPBR` / `MaterialX`).
- **E.3**: Hybrid RTX Ray Tracing (**`NVIDIA NuRec` + `3DGRT` / `3DGUT`**) assembling a layered **SimReady OpenUSD (`straus_memorial_simready.usdc`)** stage combining near-field PBR/PhysX geometry with far-field ray-traced Gaussians for **Omniverse RTX (`ovrtx`) / Isaac Sim**.

---

## 1. Live Codebase, Dependency & Runtime Compatibility Audit (`Blackwell sm_120` / `cu128`)

Every package and system library below was verified directly inside this devcontainer and against live PyPI / upstream metadata.

### 1.1 Already Available in Current Repo & `/opt/venv` (Zero Changes Needed)

| Component | Verified State | Role in Phase E |
| :--- | :--- | :--- |
| **`gsplat==1.6.0`** + **`torch==2.9.1+cu128`** | Installed in `/opt/venv` (`sm_120` verified) | Native **`3DGUT`** (`with_ut=True, with_eval3d=True`, fisheye & rolling shutter in [`gsplat/rendering.py`](../../../gsplat/rendering.py)), native **LiDAR ray/azimuth kernels** ([`gsplat/cuda/_lidar.py`](../../../gsplat/cuda/_lidar.py)), native **`camera_model="ortho"`**, patched **`2DGS`** ([`examples/simple_trainer_2dgs.py`](../../../examples/simple_trainer_2dgs.py)). |
| **`viser==1.1.1`** + **`trimesh==5.2.2`** | Installed in `/opt/venv` | Fast interactive WebGL2 viewer (`:8080`) with native **`add_glb`, `add_mesh_trimesh`, `add_gaussian_splats`, `set_environment_map`, `configure_environment_map`**, and directional/point/spot/rectarea lights. |
| **OpenGL / EGL / Vulkan Runtime** | `libEGL_nvidia.so.595.112.07`, `libGL.so.1`, `libGLEW.so.2.2`, `/usr/bin/vulkaninfo` present | Supports headless GPU EGL rasterization for `nvdiffrast` and `nvdiffrecmc` inside isolated venvs without needing an X11 display. |
| **Existing Phase C/D Assets on Disk** | `straus_permanent_static_10yr_enu.npz` (`212,654` pts), `straus_ortho_clean_8cm.tif`, `data/dji_0492_dense_undistorted` (`374` frames + `masks/`), `straus_gtc26_metric_enu.ply`, `straus_gtc26_2dgs_tsdf_metric_enu.ply`, `openusd_nurec_spec.json` | Direct Metric ENU inputs for E.0–E.3 (zero re-registration required; exact `EPSG:26985` + NOAA `GEOID18` origin already locked to `8.32 cm` RMSE). |

### 1.2 Missing Dependencies & Isolation Strategy (Strict `/opt/venv` Non-Mutation)

| Package / Stack | Verified Availability (`cp311` / `cu128` / `sm_120`) | Target Isolation Environment | Notes & Risks |
| :--- | :--- | :--- | :--- |
| **`usd-core==26.11` (`pxr`)** | **Verified PyPI `cp311-manylinux_x86_64` wheel** | `gsplat_3dgs/tools/simready/.venv` | Enables native `.usdc` / `.usdz` authoring (`UsdGeom`, `UsdShade`, `UsdPhysics`, `UsdLux.DomeLight`, `MaterialX` bindings) directly inside container! |
| **`xatlas==0.0.11`** + **`pygltflib==1.16.5`** | **Verified PyPI `cp311-manylinux_x86_64` wheels** | `gsplat_3dgs/tools/simready/.venv` | Fast UV unwrapping + `.glb` PBR export for `viser` interactive preview. |
| **`nvdiffrast`** + **`tiny-cuda-nn`** + **`nvdiffrecmc`** | **Not on PyPI** — build from GitHub source with `nvcc 12.8`, `TORCH_CUDA_ARCH_LIST="12.0"` | `gsplat_3dgs/tools/simready/.venv` (pinned `torch==2.9.1+cu128`) | Uses container `libEGL_nvidia.so` + CUDA 12.8. `nvdiffrecmc` runs in `16–24 GB` VRAM (fits on `GPU1` or `GPU0`). |
| **`NVIDIA DiffusionRenderer`** (`nv-tlabs/cosmos-transfer1-diffusion-renderer`) | GitHub + HuggingFace weights; needs **`>= 48 GB` VRAM** | `gsplat_3dgs/tools/diffusion_renderer/.venv` (`GPU0` **96 GB RTX PRO 6000**) | Upstream tested on PyTorch 2.4 (`cu121`), so run isolated on `torch==2.9.1+cu128` (Blackwell requires `cu128` for `sm_120`) with a mandatory 1-frame smoke gate. |
| **Multi-View 3D Foundation Models (`VGGT` / `MASt3R` + `Hunyuan3D-2mv` / `TRELLIS`)** | Open-weights PyTorch (`cu128`) + HuggingFace checkpoints (`12–32 GB` VRAM) | `gsplat_3dgs/tools/mv3d/.venv` (`GPU0` **96 GB RTX PRO 6000**) | Cross-epoch pose/depth registration across B&W HABS + color OSINT + DJI frames (`VGGT`/`MASt3R`) and watertight multi-view statue mesh synthesis (`Hunyuan3D-2mv`/`TRELLIS`), strictly gated by real-photo silhouette IoU (`>= 0.85`). |
| **`NVIDIA fVDB` (`fvdb-core==0.7.0` / `fVDB-Reality-Capture`)** | PyPI has source `fvdb_core-0.7.0.tar.gz` only (no `cu128` `x86_64` wheel on PyPI yet) | `gsplat_3dgs/tools/fvdb/.venv` (source build via `nvcc 12.8`, `TORCH_CUDA_ARCH_LIST="12.0"`) **or** host sibling container | Verify C++/CMake headers (`libtbb-dev`, `libblosc-dev`, `libboost-iostreams-dev`); if system `-dev` libs are absent in devcontainer, execute in a host-built `cu128` sibling Docker container (same pattern as Phase D.2). |
| **`NVIDIA nvblox`** (`nvidia-isaac/nvblox`) | C++/CUDA CMake library (`nvblox_torch`) + ROS 2 / Isaac Sim integration | **Host-executed sibling container** (`gsplat_3dgs/tools/nvblox/Dockerfile.blackwell_cu128`) | Requires CMake/glog/gflags/Eigen/SQLite `-dev` packages; keeps devcontainer lean and outputs `.ply` collision mesh + `.npz`/`.nvblx` ESDF grids onto shared `/mnt/models_fast/gsplat/`. |
| **`NVIDIA 3DGRT / 3DGUT` (`nv-tlabs/3dgrut`)** | Explicitly supports **CUDA 12.8+ / Blackwell `sm_120`**, PyTorch 2.x, `16–24 GB` VRAM | `gsplat_3dgs/tools/3dgrut/.venv` (or host container if OptiX SDK header required) | OptiX 8+ headers required for `3DGRT` BVH ray tracing; `gsplat` already runs `3DGUT` natively without OptiX. |
| **Omniverse RTX (`ovrtx` / Isaac Sim 5.x / `usdrecord`)** | **Not installed inside this devcontainer** (`docker`, `usdview`, `usdrecord`, `blender` all absent) | **Host workstation / Host NGC Isaac Sim container** mounting `/mnt/models_fast/gsplat` | Required for final RTX Path Traced validation, `NuRec` ParticleField hybrid ray tracing, and PhysX 5 robot simulation. |

---

## 2. Visualization Architecture: Can We Keep Using `viser` or Do We Need Omniverse RTX (`ovrtx`)?

**Short Answer: We use BOTH in a 3-Tier Visualization Strategy.** `viser` (`1.1.1`) stays our fast, zero-friction interactive workbench inside the devcontainer on `:8080`, while **Omniverse RTX (`ovrtx` / Isaac Sim)** is strictly required for true RTX hardware path tracing, OpenUSD `MaterialX/OpenPBR`, `NuRec`/`3DGRT` secondary rays, and PhysX robotics sensors.

### Capability Matrix: `viser` vs. Headless `nvdiffrecmc` vs. Omniverse RTX (`ovrtx` / Isaac Sim)

| Capability | Tier A: `viser 1.1.1` (In Container `:8080`) | Tier B: Headless `nvdiffrast` / `nvdiffrecmc` (In Container `GPU0/1`) | Tier C: Omniverse RTX (`ovrtx` / Isaac Sim on Host) |
| :--- | :---: | :---: | :---: |
| **Interactive 3DGS / 2DGS Viewing** | **Yes** (`simple_viewer.py`, `245 FPS`) | Offline render only | **Yes** (`NuRec` / `3DGRT` / `3DGUT` USD) |
| **UV-Textured PBR Mesh (`.glb`: Albedo/Rough/Metal/Normal)** | **Yes** (`scene.add_glb()`, Three.js WebGL2 PBR) | **Yes** (Monte Carlo path tracing) | **Yes** (`OpenUSD` `MaterialX / OpenPBR`) |
| **Interactive HDR Environment Map + Movable Lights** | **Yes — Approximate WebGL2 IBL** (`set_environment_map`, `add_light_*`) | **Yes — Physically Accurate Monte Carlo** | **Yes — Real-Time RTX Hardware Path Tracing** |
| **Overlay 3DGS + PBR Mesh + 10-Yr LiDAR + ESDF Slices** | **Yes** (single Python script on `:8080`) | No (batch proof sheets) | **Yes** (layered USD sublayers) |
| **True RTX Secondary-Bounce GI, Wet Reflections & Dynamic Robot Shadows** | **No** (WebGL2 rasterizer only) | **Yes** (offline single-bounce/MC proof) | **Yes** (full RTX Path Tracer) |
| **Hybrid `NuRec` (`3DGRT` Ray-Traced Gaussians + PBR Mesh)** | **No** | **No** | **Yes** (native Omniverse / Isaac Sim) |
| **Native `.usdc` Loading, PhysX 5 Collisions, RTX LiDAR & Robot Sensors** | **No** | **No** | **Yes** (Isaac Sim / Isaac Lab) |

### Concrete Visualization Workflow
1. **Day-to-Day Iteration (`Tier A` — `viser` on `:8080`)**: Build a lightweight `examples/simready_viewer.py` (or standalone script in `gsplat_3dgs/tools/simready/`) using `viser 1.1.1` that loads our UV-baked PBR `.glb` + selectable `.hdr` dome + movable spotlight + toggleable Phase C 3DGS / Stage 1 LiDAR / `nvblox` ESDF collision slices. Works immediately over host-network `:8080` with zero Omniverse install!
2. **Automated Quantitative Relighting Gates (`Tier B` — Headless GPU Path Tracer)**: Every PBR bake must pass an automated 4-HDR Monte Carlo proof sheet (`media/phase_e2_hdr_relighting_audit.jpg`: Overcast DC, Midday Sun, Golden Hour, Night + Robot Headlight) inspected visually before export.
3. **Final Robotics & RTX Path-Tracing Validation (`Tier C` — Host `ovrtx` / Isaac Sim)**: Open `straus_memorial_simready.usdc` on the host in **NVIDIA Isaac Sim / Omniverse USD Composer (`ovrtx`)** to validate RTX Path Tracing, `NuRec` hybrid secondary rays, PhysX wheel/foot contact on the fountain plaza & 14th St curb, and synthetic RTX LiDAR / RGB camera streams.

---

## 3. Phase E.0: Pedestrian & Vehicle Removal + Multi-Source OSINT Targeted Reconstruction (Road, Fountain & Statues)

Before converting geometry into voxels and PBR materials, we fix the **root data bottlenecks**: removing dynamic pedestrians/vehicles permanently and injecting high-resolution open-source geospatial and archival photography into the three lowest-resolution regions.

### 3.1 Chronological Pedestrian, Vehicle & Sky-Clutter Eradication
- **Multi-Epoch Static Truth Mask**: Combine our verified Stage 1 **5-epoch DC LiDAR consensus** (`2015–2024`, `>= 4/5` epochs, `212,654` pure architectural points) + **multi-epoch DC orthophoto temporal median** (expanding from 3 epochs to **6 leaf-off spring epochs: `2013, 2015, 2017, 2019, 2021, 2023`** over `Planimetrics_2023` roads/sidewalks) + **SAM 2.1 video-tracked dynamic masks** (`data/dji_0492_dense_undistorted/masks/`).
- **Exact Defect Targets**:
  - **`D2` (14th St NW moving traffic streaks & parked black tour bus)**: Zero out all handheld splats/depths inside `Planimetrics_2023 [10] Roads` where height `0.15 m < Z_above_road < 4.0 m` and Stage 1 5-epoch occupancy `< 4/5` (100% vehicles/pedestrians removed; static traffic poles & street lamps protected via `Transportation_Signs_Signals_Lights [90, 94, 170]`).
  - **`D1` (Elevated sky-card cloud `Y ∈ [-35, -18], Z ∈ [6, 22]`)**: Strip near-field sky cards cleanly in the OpenUSD/mesh pipeline and replace with a physically based **`UsdLux.DomeLight` HDR sky dome**!
  - **`Class B` Hero Protection**: Preserve the exact 3D DBSCAN bounding volume of **`GTC26`** (`hero_sign_bbox_enu` in `geoint_transform.json`) so chronological filtering never touches the December 2026 sign.

### 3.2 Live-Verified OSINT Sources for Road, Fountain & Statues

Every open-source data feed below was **live-probed** over `38.8938362° N, -77.0316168° E` and requires passing a mandatory visual inspection sheet (`media/phase_e0_osint_validation_sheet.jpg`) before ingestion:

| Target Region (Current Weakness) | Live-Verified Open-Source Intelligence (OSINT) Sources | Direct Inspection / API Access | Reconstruction Role |
| :--- | :--- | :--- | :--- |
| **1. 14th St NW & Pennsylvania Ave Roadway + Streetscape** *(Traffic streaks, blurry curb, missing lamps/signals)* | - **DC OCTO `Planimetrics_2023`**: `[3] Curb`, `[5] Grates`, `[10] Roads`, `[11] Sidewalks`, `[13] Traffic Barrier`, `[1] Building Footprints`<br>- **DC `Transportation_Signs_Signals_Lights`**: `[88] Specialty Lighting`, `[90] Street Lights`, `[94] Traffic Pole`, `[170] DDOT Traffic Signals`<br>- **DC `Elevation_WebMercator`**: `[0] Topography Breaklines`, `[1] Spot Elevations`<br>- **6-Epoch DC `8 cm` Ortho Median** (`2013–2023`) + **`USGS NAIP`** (`30 cm` multispectral context) + **OSM** lane/crosswalk geometry | - `https://maps2.dcgis.dc.gov/dcgis/rest/services/DCGIS_DATA/Planimetrics_2023/MapServer`<br>- `https://maps2.dcgis.dc.gov/dcgis/rest/services/DCGIS_DATA/Transportation_Signs_Signals_Lights_WebMercator/MapServer`<br>- `https://maps2.dcgis.dc.gov/dcgis/rest/services/DCGIS_DATA/Elevation_WebMercator/MapServer`<br>- `https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer` | Crisp CAD-sharp curb breaklines (`1–2 cm` step height for robot wheel physics!), car-free asphalt + crosswalk albedo, exact street-lamp/signal/bollard placements, and clean roadway plane free of `D2` streaks. |
| **2. Oscar Straus Memorial Fountain & Behind-Fountain Corridor (`D3`)** *(Grazing-angle paver smear, occluded basin interior)* | - **Library of Congress `HABS DC-860-3.tif`** (high-angle architectural survey looking straight down into the 3-tiered marble fountain & both pedestals!)<br>- **Wikimedia Commons** (`Oscar Straus Fountain and Statues`, `Ronald Reagan Building (2013) - 2/3`, `Classic d.c.`)<br>- **DC 5-Epoch Static LiDAR** + **Phase D.1 2DGS median depths** | - `https://commons.wikimedia.org/wiki/Category:Oscar_Straus_Memorial` *(18 verified open files)*<br>- Direct HABS survey: `File:View_looking_down_to_the_Oscar_S._Straus_Memorial_Fountain..._HABS_DC-860-3.tif` | Enforces exact concentric circular fountain geometry & flat granite plaza plane behind the fountain (`D3`), filling the occluded upper fountain bowl & inscription (*"Statesman, Author, Diplomat"*). |
| **3. North & South Heroic Bronze Statues** (*Liberty of Worship / Justice* & *The Voice of Reason* by Adolph Weinman — *currently blurry/under-observed at edges of DJI walk*) | - **6 Ultra-High-Res Library of Congress Carol M. Highsmith `.tif` Close-Ups** (Public Domain on Wikimedia Commons!):<br>  • *Liberty of Worship / Justice* (North): `LCCN2013634588.tif`, `LCCN2013634589.tif`, `LCCN2013634590.tif`<br>  • *The Voice of Reason* (South): `LCCN2013634591.tif`, `LCCN2013634592.tif`<br>- **7+ Multi-Angle Wikimedia CC Close-Ups**: `DSC08489.JPG`, `2245030.jpg`, `2245031.jpg` (*Justice*), `2245028.jpg`, `2245029.jpg` (*Reason*), `DSC08487.JPG` (plaque) | - `https://commons.wikimedia.org/wiki/Category:Oscar_Straus_Memorial` | **Cross-epoch relocalization & high-res sub-asset reconstruction**: Register verified high-res PD/CC photos into our ENU SfM rig via `SuperPoint + LightGlue` / `pycolmap` (rejecting any image with reprojection error `> 2.0 px` or inconsistent lighting) to boost bronze sculptural geometry (`0.5 cm` voxels) and `4K` patina/bronze PBR textures! |
| **4. Optional Future Drone / Satellite Expansion** | - OpenAerialMap / USGS 3DEP / Mapillary API v4 (with free token) / user-captured DJI drone nadir+oblique flight | Modular ingestion folder `data/geoint/osint_extra/` | Drop-in registration via the exact same `SuperPoint + LightGlue` → `geoint_transform.json` ENU pipeline if additional drone or street-level imagery is collected later. |

### 3.3 Phase E.0 Executed OSINT Data Acquisition & Visual Validation Audit (`PASS`)

All open-source datasets were downloaded strictly onto the largest free-space volume (`gsplat_3dgs/data/geoint/phase_e_osint/`, `/mnt/models_fast` — `2.4 TB` free vs. `/` at `98%` full) and cataloged in `osint_manifest.json`. Every dataset was visually inspected via the three proof sheets below **before** entering reconstruction, catching and fixing three real data issues upfront:

1. **Wikimedia Commons & Library of Congress HABS / Highsmith (`18` files downloaded → `16` Accepted Color + `1` Geometry-Only B&W + `1` Rejected B&W)**:
   - **North Bronze Statue (*Liberty of Worship / Justice*)**: **9 accepted color photos** (`[OK-RGB]`) covering **both West/front AND East/back faces** at up to `6144×4096` Public Domain (`#02`, `#03`, `#04`, `#05`, `#07`, `#12`, `#13`, `#14`, `#18`). Visual audit caught that `#03` (`497295021`) is a close-up of *Justice* rather than a wide fountain shot and reclassified it cleanly.
   - **South Bronze Statue (*The Voice of Reason*)**: **4 accepted 4K–6K color photos** (`[OK-RGB]`) covering **both West/front AND East/back faces** (`#08`, `#09`, `#15` `5730×3968` PD, `#16` `5872×4032` PD).
   - **Fountain, Plaque & Plaza**: `#17` (`HABS DC-860-3`, `4951×3555` PD) is an archival **Black & White** high-angle survey → accepted **strictly for geometry/symmetry (`[GEOM-BW]`)**, excluded from RGB/PBR albedo. `#06` (`3240×4320` PD plaque), `#10` & `#11` (`3000×4000` facade/plaza obliques) accepted (`[OK-RGB]`).
   - **Rejected**: `#01` (`Classic d.c. - Flickr - karmajaxx.jpg`) rejected (`[REJECT]`) — artistic B&W duplicate offering no color/geometry gain over 4K–6K color shots.

![Phase E.0 OSINT Audit 1: Wikimedia Commons & Library of Congress Statue, Fountain & Plaza Photography](media/phase_e0_statues_fountain_osint_sheet.jpg)

2. **DC OCTO `Planimetrics_2023`, Streetscape & Elevation GIS + `USGS NAIP` (`15` GeoJSON layers + `400 m` regional block)**:
   - Verified sub-pixel alignment of `Planimetrics_2023` (`[1]` 4 buildings, `[3]` 12 curbs, `[5]` 2 grates, `[10]` 8 road polygons, `[11]` 10 sidewalks, `[14]` fountain waterbody), `Transportation` (`[90]` 18 street lights, `[94]` 3 traffic poles, `[170]` 2 traffic signals), and `Elevation` (`[0]` 3 breaklines, `[1]` 26 spot elevations, `[10]` 13 `0.6 m` contours) locked to our `EPSG:26985` Metric ENU origin.
   - **Visual Audit Catch & Fix**: Initial pull of `Urban_Tree_Canopy/0` returned a coarse ANC neighborhood polygon covering the whole block; replaced with **`Urban_Tree_Canopy/23` (`UFA Street Trees`)**, isolating the exact **10 individual street trees** along 14th St NW!

![Phase E.0 OSINT Audit 2: DC Planimetrics 2023, Streetscape Lights/Trees, 10-Year Static LiDAR + Elevation & USGS NAIP](media/phase_e0_road_planimetrics_gis_sheet.jpg)

3. **6-Epoch DC `8 cm` Roadway Orthophotos (`2013–2023`) & Car-Free Master Synthesis (`straus_ortho_6epoch_clean_8cm.tif`)**:
   - **Visual Audit Catch & Fix**: Inspecting all 6 epochs side-by-side revealed **`Ortho 2015`** had bumper-to-bumper rush-hour traffic on 14th St NW and dense sidewalk crowds (`MAD = 29.47`, ~2× higher than every other year), softening the road median. Dropping `2015` and fusing the **clean 5-epoch median (`2013, 2017, 2019, 2021, 2023`)** over `Planimetrics_2023` roads/sidewalks eradicated **100% of cars, both white tour buses, and the 2023 tourist group** while keeping double-yellow centerlines and dashed white lane markings crisp (`road MAD = 9.64–15.46`).

![Phase E.0 OSINT Audit 3: Multi-Epoch 14th St NW Car & Crowd Removal Proof](media/phase_e0_6epoch_road_car_removal_sheet.jpg)

4. **Expanded Uncategorized Wikimedia & Library of Congress HABS `DC-860` Pull (`41` candidates queried → `9` Verified Gems Retained, `32` False Positives Purged)**:
   - Queried uncategorized Wikimedia full-text searches (`"Oscar Straus"`, `"Voice of Reason" Weinman`, `"Liberty of Worship" Weinman`, `"Ronald Reagan Building" fountain`, `HABS DC-860`) and LOC P&P (noting Openverse v1 now requires OAuth 401; direct Wikimedia/LOC APIs returned the highest-resolution archival scans cleanly).
   - **Visual Audit Catch & Purge**: Visually inspected all 41 candidates and purged **32 false positives** (Austrian composer Oscar Straus, unrelated `HABS SC-860` / Ellsworth AFB / `Bearing Witness` on Wilson Plaza), retaining **9 pure Oscar Straus Memorial gems (`E11–E19`)**:
     - **South Statue (*The Voice of Reason*)**: **`E12`** (`1920×2712` HABS `DC-860-8`) & **`E14`** (`3840×2722` HABS `DC-860-9` large-format close-up with crisp inscription) → brings *Reason* from 4 → **6 verified multi-angle high-res views**!
     - **North Statue (*Liberty of Worship / Justice*)**: **`E13`** (`1920×2695` HABS `DC-860-5`), **`E15`** (`3840×2738` HABS `DC-860-6`), & **`E16`** (`3840×2740` HABS `DC-860-7` new 3/4 SW oblique!) → brings *Justice* from 9 → **12 verified multi-angle high-res views**!
     - **Crowd-Free Empty Fountain & Wide Curved Facade/Road**: **`E11`** (`3840×2717` HABS straight-on empty fountain, zero people/sign), **`E17`** (`3000×3000` PD **RGB** empty fountain & archway, zero crowds!), **`E18`** (`2954×2025` **RGB** full curved Reagan Building upper facade & roof), and **`E19`** (`2272×1704` **RGB** 14th St NW curb, lamps & traffic signals)!
   - **Total Curated Phase E.0 Ground/Archival Archive**: **26 verified views** (`19 [OK-RGB]` color + `7 [GEOM-BW]` large-format HABS `DC-860` scans) stored in `gsplat_3dgs/data/geoint/phase_e_osint/{statues_and_fountain,statues_extra_osint}/`.

![Phase E.0 OSINT Audit 4: 9 Verified Uncategorized Wikimedia & HABS DC-860 Additions (32 False Positives Purged)](media/phase_e0_extra_statues_osint_sheet.jpg)

- **Empirical Coverage Audit (Why Multi-View 3D Foundation Models Are Required for the Statues)**:
  - Measured directly from our DJI COLMAP poses & 10-year LiDAR: our DJI walk only observed *Justice* at `114 px` median height (`22.4 m` median distance, `3/12` azimuth sectors, `7` LiDAR pts) and *Reason* at `107 px` median height (`24.3 m` median distance, `3/12` azimuth sectors, `5` LiDAR pts).
  - Our curated 26-image OSINT archive boosts statue resolution by **~20×–30×** and covers **both West/front and East/back faces**, but 6–12 sparse archival views with mixed lighting still have narrow unobserved North/South end-on crevices where classic COLMAP MVS leaves holes — motivating **Phase E.1B (Multi-View 3D Foundation Models)** below.

---

## 4. Phase E.1: GPU Sparse Voxels (`NVIDIA fVDB` & `nvblox`) Replacing CPU Open3D

### 4.1 `NVIDIA fVDB` (`fvdb-core` / `fVDB-Reality-Capture`) — High-Res Multi-Scale Surface Voxels
- **Why Replace CPU Open3D**: Our Phase D.1 CPU `VoxelBlockGrid` ran at a uniform `2.5 cm` grid across `16.5 m` radius (`2.10M` tris) — too coarse for the bronze statues, carved granite text, and `GTC26` bevels, yet too heavy to scale to the full `80 m` city block.
- **Multi-Resolution GPU NanoVDB Strategy (`GPU0` 96 GB)**:
  1. **Zone A — Hero Sculpture & Pedestals (`0.5 cm` voxels)**: Fuse 2DGS median depths + relocalized HABS/Wikimedia statue views (`MoGe`/`MASt3R` metric depth refined to 10-year LiDAR pedestals) for crisp bronze drapery and `GTC26` typography.
  2. **Zone B — Oscar Straus Fountain Plaza & 14th St Curb (`1.5 cm` voxels)**: Fuse opaque (`alpha >= 0.85`) 2DGS depths + 10-year permanent static LiDAR + `Planimetrics_2023` curb/road breakline constraints (eliminating grazing paver undulations and `D3` corridor artifacts).
  3. **Zone C — Reagan Building Lower Facade & Sidewalks (`3.0 cm` voxels)**: Clean architectural masonry up to `Z = 18 m` anchored to 5-epoch static LiDAR.
- **Build & Fallback Gate**:
  - Attempt isolated `fvdb-core==0.7.0` source build in `gsplat_3dgs/tools/fvdb/.venv` with `nvcc 12.8` + `TORCH_CUDA_ARCH_LIST="12.0"` (smoke-test `fvdb.GridBatch` TSDF + marching cubes on GPU0).
  - *Deterministic Fallback*: If `fvdb-core` requires missing system `-dev` headers inside the devcontainer, package `fVDB` alongside `nvblox` in the **host-executed `cu128` sibling Docker container** (same zero-bloat pattern as Phase D.2) — or use GPU `o3d.t.geometry.VoxelBlockGrid(..., device=o3d.core.Device("CUDA:0"))` as an immediate in-container bridge so E.2 is never blocked!

### 4.2 `NVIDIA nvblox` — Robotics TSDF + ESDF Collision & Navigation Fields
- **Author Host-Executed Sibling Pack**: `gsplat_3dgs/tools/nvblox/Dockerfile.blackwell_cu128` + `host_run_nvblox.sh` (Ubuntu 22.04 + CUDA 12.8.1 + `nvidia-isaac/nvblox` compiled for `sm_120`).
- **Inputs**: Our calibrated Metric ENU depth views (`alpha >= 0.85`, pedestrians/vehicles masked out) + Stage 1 10-year static LiDAR ground/curb truth + `GTC26` protected volume.
- **Outputs (Written to `results/dji_0492_phase_e_simready/nvblox/`)**:
  - `straus_nvblox_esdf_5cm.npz` — 3D Euclidean Signed Distance Field (exact metric distance to nearest obstacle at every `(X, Y, Z)` meter — directly consumable by ROS 2 Nav2 / cuMotion / Isaac Lab!).
  - `straus_nvblox_collision_mesh.ply` — Watertight, simplified PhysX collision mesh (`~50k` tris, exact `15 cm` curb height along 14th St NW & crisp fountain rim step).

### 4.3 Phase E.1B: Multi-View 3D Foundation Model Reconstruction (`VGGT`/`MASt3R` + `Hunyuan3D-2mv`/`TRELLIS` on `GPU0` 96 GB)

To reconstruct **watertight, museum-grade bronze statues (*Liberty of Worship / Justice* & *The Voice of Reason*)**, the **crowd-free fountain interior**, and the **upper Ronald Reagan Building facade** from our sparse cross-epoch OSINT views (`6` *Reason* + `12` *Justice* + `3` empty fountain + `5` wide facade views), Phase E integrates a **two-track 3D foundation model pipeline** in an isolated venv (`gsplat_3dgs/tools/mv3d/.venv`, `torch==2.9.1+cu128`, `GPU0` RTX PRO 6000 96 GB):

1. **Track 1 — Cross-Epoch Pose & Metric Dense Geometry (`VGGT` / `MASt3R`)**:
   - Classic SIFT/COLMAP fails across black-and-white HABS `DC-860` scans (`E11–E16`, `#17`), multi-decade seasonal lighting changes, and our December 2026 DJI frames.
   - **`VGGT` (Visual Geometry Grounded Transformer)** / **`MASt3R`** jointly recovers camera poses and dense metric point maps across **all 26 curated OSINT views (both RGB and B&W HABS!) + key DJI anchor frames**, anchored directly into our exact Metric ENU coordinate frame (`geoint_transform.json`) via `Sim(3)` alignment to Stage 1's 10-year static LiDAR & pedestals.
   - Feeds clean, cross-epoch calibrated depth maps of the **empty fountain (`E11`, `E17`)** and **upper Reagan Building masonry (`E18`, `E19`)** directly into the Phase E.1 GPU sparse voxel volume!

2. **Track 2 — Multi-View Conditioned Watertight Sculpture Synthesis (`Hunyuan3D-2mv` / `TRELLIS` Multi-View)**:
   - For each bronze statue (*Justice* and *Reason*), feed **SAM 2.1 foreground-segmented real views covering Front (West), Back (East), and 3/4 Oblique angles** (e.g., `#12`, `#13`, `#05`, `E16` for *Justice*; `#15`, `#16`, `#09`, `E14` for *Reason*) into a multi-view conditioned 3D mesh generator (`Hunyuan3D-2mv` or `TRELLIS` multi-view) on `GPU0` (96 GB VRAM).
   - Generates a **watertight, manifold bronze sculptural mesh** with clean drapery, faces, tablets, and limbs — filling narrow unobserved North/South end-on crevices cleanly where classic MVS fails.

3. **Mandatory Anti-Hallucination Lock & Real-Photo Texture Replacement Gate**:
   - **Pedestal Metric Lock**: Rigidly align (`Sim(3)` + ICP) each statue mesh onto its exact Metric ENU granite pedestal (`(-0.62, +14.82)` for *Justice*, `(-0.20, -16.33)` for *Reason*) anchored to Stage 1 10-year static LiDAR + `E12`/`E13` HABS pedestal proportions.
   - **Multi-View Silhouette IoU Gate (`>= 0.85`)**: Project each reconstructed bronze statue mesh back into ALL real calibrated views (`12` *Justice* / `6` *Reason* OSINT views + `~70` DJI frames) and require **median 2D silhouette IoU `>= 0.85`** (archived in `media/phase_e1b_statues_3d_foundation_audit.jpg`) so the foundation model cannot hallucinate wrong poses or proportions.
   - **Zero Synthetic Textures Shipped**: Discard any synthetic RGB textures emitted by `Hunyuan3D-2mv`/`TRELLIS` — pass **only the verified watertight geometry** into **Phase E.2 (`DiffusionRenderer` + `nvdiffrecmc`)** so the final `4K` bronze Albedo, Metallic, Roughness, and Normal maps are baked strictly from our real 4K–6K Highsmith/Wikimedia color photographs!

### 4.4 Mandatory Phase E.1 Validation Gate
- Benchmark multi-scale GPU voxel mesh against Stage 1 10-year permanent static truth (`straus_permanent_static_10yr_enu.npz`):
  - **Target**: Hero 14 m plaza median error **`<= 10.0 cm`** (improving on Phase D.1's `18.15 cm`), zero pedestrian/car bumps on 14th St NW, crisp continuous curb step, and bronze statue silhouette IoU **`>= 0.85`** archived in `media/phase_e1_gpu_voxel_audit.jpg` & `media/phase_e1b_statues_3d_foundation_audit.jpg`.

---

## 5. Phase E.2: Solving Blurry Vertex Colors & Baked Lighting (`NVIDIA DiffusionRenderer` & `nvdiffrecmc`)

This is the core stage that transforms raw voxel geometry into a **photorealistic, HDR-relightable PBR asset** that outperforms 3DGS under dynamic robotics lighting.

### 5.1 Stage E.2A — Clean Topology, Semantic Material Partitioning & `xatlas` UV Unwrapping
- Decimate & manifold-clean each zone mesh (`Zone A` statues + `GTC26`, `Zone B` fountain + plaza + curbs, `Zone C` roadway + lower facade) into a clean `~350k–600k` triangle hero mesh preserving sharp architectural edges (`quadric decimation` + `Taubin` smoothing only on noisy planar pavers).
- Assign **4 semantic material IDs** (driven directly by our ENU bounding boxes + `Planimetrics_2023` polygons!) and unwrap separate **`4K` (`4096×4096`) UV atlases** via `xatlas==0.0.11`:
  1. `mat_gtc26_acrylic` — Glossy green acrylic letters + matte black steel plinth
  2. `mat_granite_fountain_plaza` — Carved granite rim (`MEMORY OF OSCAR S. STRAUS`), marble fountain tiers, granite pavers
  3. `mat_bronze_statues` — Oxidized dark bronze (*Justice* & *Reason*) + granite pedestals
  4. `mat_road_curb_facade` — 14th St NW asphalt + painted lane markings (from car-free 6-epoch DC ortho) + concrete curbs + Reagan Building limestone

### 5.2 Stage E.2B — Intrinsic PBR G-Buffer Extraction (`NVIDIA DiffusionRenderer` on `GPU0` 96 GB)
- Build isolated venv `gsplat_3dgs/tools/diffusion_renderer/.venv` targeting `GPU0` (RTX PRO 6000 96 GB — safely above `DiffusionRenderer`'s `>= 48 GB` recommendation!).
- Run `DiffusionRenderer` **inverse rendering** on:
  - A dense stride of our `374` masked `1920×1080` DJI frames (e.g., 90–120 keyframes covering 360°),
  - Verified OSINT high-res statue & fountain photos (from E.0),
  - The clean 6-epoch car-free 8 cm DC orthophoto (for road/curb diffuse albedo).
- Outputs per-frame lighting-free **`Albedo`**, **`Roughness`**, **`Metallic`**, and **`World Normal`** buffers (masked cleanly by `masks/` so pedestrians/cars never contaminate texture projections!).

### 5.3 Stage E.2C — Differentiable Monte Carlo Inverse Rendering (`NVIDIA nvdiffrecmc` + `nvdiffrast`)
- Build isolated venv `gsplat_3dgs/tools/simready/.venv` (`torch==2.9.1+cu128`, `usd-core==26.11`, `xatlas==0.0.11`, `nvdiffrast` compiled for `sm_120`, `trimesh`, `pygltflib`).
- Starting from our cleaned UV-unwrapped mesh (E.2A) and `DiffusionRenderer` PBR priors (E.2B), run **`nvdiffrecmc`** (Monte Carlo path tracing + multiple importance sampling + denoiser, with `masks/` weighting every pixel):
  - **Optimizes**: `4K` **Albedo**, **Roughness**, **Metallic**, and **Tangent-Space Normal** maps + the **December 2026 DC Overcast HDR Environment Map** (explicitly factoring out baked sky lighting and soft shadows from the textures!).
  - **Prevents Albedo-Lighting Ambiguity**: Regularizes diffuse albedo & roughness/metallic against `DiffusionRenderer` G-buffers and enforces material-class bounds (e.g., bronze metallic `> 0.6`, granite metallic `~ 0.0`, glossy green acrylic roughness `0.15–0.35`).
- Exports BOTH:
  - **`OpenPBR / MaterialX` textures + `.usdc`** for Omniverse RTX / Isaac Sim, AND
  - **`glTF 2.0` PBR (`.glb`)** for immediate interactive inspection in **`viser`** on `:8080`!

### 5.4 Mandatory Phase E.2 Validation Gate (Multi-HDR Relighting Audit)
- Render and visually inspect `media/phase_e2_hdr_relighting_audit.jpg`:
  1. **Original Lighting Reconstruction**: Compare PBR mesh re-rendered under the solved Dec 2026 HDR map against held-out real DJI frames (verify crisp carved granite typography, legible `GTC26`, crisp bronze statues, and zero blurry vertex color!).
  2. **4-Dome HDR Relighting Stress Test**: Render identical camera viewpoints under **(a) Solved Overcast DC**, **(b) Harsh Midday Sun (sharp cast shadows)**, **(c) Warm Golden Hour**, and **(d) Night + Synthetic Robot Headlight** — confirming physically plausible specular highlights on `GTC26` acrylic & bronze statues, dynamic shadows across the fountain steps, and zero baked-in daytime shadows at night!

---

## 6. Phase E.3: Hybrid RTX Ray Tracing & SimReady OpenUSD Assembly (`NVIDIA NuRec` + `3DGRT` / `3DGUT` → Isaac Sim)

### 6.1 Why Hybrid Near-Field PBR Mesh + Far-Field `NuRec / 3DGRT` Is Optimal for Robots
A robot navigating the Oscar Straus Memorial plaza and 14th St NW needs:
- **Exact contact physics, sharp curb steps, and true HDR/headlight relighting** everywhere within `r <= 25 m` (fountain, `GTC26`, bronze statues, plaza pavers, crosswalk, street poles) → served by our **Phase E.1/E.2 PBR OpenUSD Mesh + `nvblox` PhysX Colliders**.
- **Photorealistic surrounding city context** (`25 m < r <= 120 m`: upper Ronald Reagan Building floors, bare winter trees, Federal Triangle skyline) without spending 50M triangles on tree twigs → served by **`NVIDIA NuRec` / `3DGRT` (`nv-tlabs/3dgrut`) + `gsplat` `3DGUT`** ray-traced Gaussians (with `Class C` near-field clutter removed so near and far layers meet seamlessly!).

### 6.2 `3DGRT` / `3DGUT` Context Preparation
1. **In-Container (`gsplat` `3DGUT` — Available Today)**: Clean Phase C Metric ENU splats by cropping/feathering the near-field `r <= 22 m` interior (already represented by our crisp PBR mesh!) and stripping `D1` sky cards & `D2` 14th St traffic streaks using our Stage 1 10-year static truth mask. Validate via `gsplat`'s native `with_ut=True, with_eval3d=True` (fisheye, rolling shutter) and `gsplat/cuda/_lidar.py` (simulated spinning LiDAR beam returns).
2. **Ray-Traced Upgrade (`nv-tlabs/3dgrut` — Blackwell `cu128` Ready)**: Package `3dgrut` in `gsplat_3dgs/tools/3dgrut/` (or host container if OptiX SDK headers are on host) to export a native **`NuRec` OpenUSD ParticleField (`nurec_farfield_3dgrt.usdc`)** supporting RTX secondary rays, reflections on wet granite/acrylic, and Isaac Sim RTX LiDAR.

### 6.3 Layered SimReady OpenUSD Stage Hierarchy (`straus_memorial_simready.usdc`)

Authored programmatically via `usd-core==26.11` (`pxr`) in `results/dji_0492_phase_e_simready/usd/`:

```text
straus_memorial_simready.usdc           # Root SimReady Stage (MetersPerUnit=1.0, UpAxis=Z, EPSG:26985 + GEOID18 metadata)
├── sublayers/
│   ├── geo_hero_plaza_pbr.usdc         # E.1/E.2 Fountain, granite rim, plaza, curbs (4K MaterialX / OpenPBR)
│   ├── geo_gtc26_install_pbr.usdc      # Class B toggleable Dec 2026 GTC26 sculpture (disable for 2015-2024 historical mode!)
│   ├── geo_statues_hr_pbr.usdc         # High-res OSINT-boosted Justice & Reason bronze statues (0.5 cm + 4K bronze PBR)
│   ├── geo_road_streetscape_pbr.usdc   # Car-free 14th St NW roadway, curbs, grates, lamps & signals (DC Planimetrics_2023)
│   ├── physics_nvblox_colliders.usdc   # Invisible UsdPhysics.CollisionAPI + RigidBodyAPI + nvblox ESDF metadata
│   ├── nurec_farfield_3dgrt.usdc       # Far-field 25-120 m NuRec/3DGRT ray-traced Gaussian context
│   └── lighting_hdr_rig.usdc           # UsdLux.DomeLight (swappable Overcast / Noon / Sunset / Night HDRIs) + camera rig
└── textures/                           # 4K Albedo, Roughness, Metallic, Normal PNG/EXR + solved_dc_dec2026.exr HDRI
```

### 6.4 Mandatory Phase E.3 Validation Gate
1. **USD Structural Integrity (`usdchecker` / `pxr` validator in `tools/simready/.venv`)**: Zero broken asset paths, valid `MetersPerUnit=1.0`, valid `UpAxis=Z`, verified `UsdPhysics` collision schemas, verified `MaterialX` / `UsdPreviewSurface` bindings.
2. **Tier A (`viser` `:8080`) Live Walkthrough**: Verify `.glb` PBR hero + swappable HDR dome + movable robot-headlight spotlight + 3DGS far-field toggle + `nvblox` ESDF slice cleanly in browser.
3. **Tier C (`ovrtx` / Isaac Sim Host Launch Script)**: Generate `gsplat_3dgs/tools/simready/host_launch_isaac_sim_audit.sh` to open `straus_memorial_simready.usdc` in host Omniverse RTX / Isaac Sim, run a synthetic robot drive across 14th St curb → fountain plaza under Day + Night HDR domes, and verify zero physics fall-through and physically accurate RTX shadows/LiDAR returns.

---

## 7. Phased Execution Roadmap & Gate Summary

| Sub-Phase | Primary GPU / Runtime | Key Deliverable | Go / No-Go Gate |
| :--- | :--- | :--- | :--- |
| **E.0 — Chronological Cleanup & OSINT Acquisition** | Container (`tools/geoint/.venv`) | **DONE**: 26 curated OSINT views (19 RGB + 7 HABS B&W), 15 DC GIS layers (`UFA Street Trees`, 18 lamps, curbs), 5-epoch car-free 8 cm ortho, USGS NAIP | **PASS**: 4 audit sheets embedded in `media/phase_e0_*.jpg` (32 false positives & 2015 gridlock purged) |
| **E.1A — GPU Sparse Voxels (`fVDB` & `nvblox`)** | `GPU0` 96 GB (`tools/fvdb/.venv` or host container) + host `nvblox` container | Multi-scale `0.5–1.5 cm` Metric ENU hero mesh + `5 cm` `nvblox` ESDF + PhysX collision mesh | Hero 14 m error `<= 10.0 cm` vs. 10-year LiDAR truth; `media/phase_e1_gpu_voxel_audit.jpg` |
| **E.1B — Multi-View 3D Foundation Models (`VGGT`/`MASt3R` + `Hunyuan3D-2mv`/`TRELLIS`)** | `GPU0` 96 GB (`tools/mv3d/.venv`) | Cross-epoch pose/depth registration (RGB + B&W HABS) + watertight bronze statue meshes (*Justice* & *Reason*) locked to ENU pedestals | Statue silhouette IoU `>= 0.85` across real OSINT + DJI frames; `media/phase_e1b_statues_3d_foundation_audit.jpg` |
| **E.2 — Inverse PBR & HDR Relighting (`DiffusionRenderer` + `nvdiffrecmc`)** | `GPU0` 96 GB (`diffusion_renderer`) + `GPU0/1` (`simready` `nvdiffrast`) | `4K` Albedo/Roughness/Metallic/Normal UV maps + solved `.exr` HDRI + `.glb` preview | 4-HDR relighting proof sheet `media/phase_e2_hdr_relighting_audit.jpg` (zero baked shadows at night) |
| **E.3 — Hybrid OpenUSD (`NuRec` / `3DGRT`) & Visualization** | Container (`usd-core` + `viser`) + Host (`ovrtx` / Isaac Sim) | Layered `straus_memorial_simready.usdc`, `viser` PBR/HDR viewer, host Isaac Sim launch/audit script | `pxr` schema pass + live `viser` `:8080` walkthrough + host `ovrtx` RTX Path Tracing verification |
