# End-to-End Study & Blueprint: SimReady 3DGS from Handheld Video, Multi-Epoch GEOINT, Municipal GIS & Archival OSINT

> **Case Study**: NVIDIA GTC DC 2026 Sign & Oscar S. Straus Memorial (`38.8938362° N, -77.0316168° E`, Washington, DC) — From Single Handheld Mobile Video to a `596 FPS` SimReady OpenUSD `26.11` Digital Twin Running Live Bipedal Microduck Robots in Isaac Lab-Arena.

- **Date Completed (UTC)**: `2026-12-08`
- **Primary Workstation (`Tier 1` Blackwell DevContainer)**: CUDA `12.8`, PyTorch `2.9.1+cu128` (`sm_120` pure-JIT `gsplat`), `GPU1` NVIDIA GeForce **RTX 5090** (`32 GB`) & `GPU0` NVIDIA **RTX PRO 6000** (`96 GB`), `32` CPU cores, fast NVMe storage (`gsplat_3dgs/`, `data/`, `results/`)
- **Status**: **Part I (`gsplat` 3DGS + GEOINT + OSINT + SimReady OpenUSD + Flyby + Arena Handoff) Complete & Verified** | **Part II (`isaaclab-arena-private` Microduck Simulation & Final Video Addendum) Ready for Merge**
- **Companion Technical Reports**:
  - Detailed Stage Log (Phases A–E.5): [`Nvidia_GTC-DC-2026-3dgs-report.md`](Nvidia_GTC-DC-2026-3dgs-report.md)
  - Chronological GEOINT & 3DGS vs. 2DGS Findings: [`chronological-geoint-and-3dgs-vs-2dgs-findings.md`](chronological-geoint-and-3dgs-vs-2dgs-findings.md)
  - Phase E PBR Mesh Visual Post-Mortem: [`phase-e-mesh-pbr-visual-postmortem.md`](phase-e-mesh-pbr-visual-postmortem.md)
  - Blackwell `sm_120` CUDA Extension Notes: [`blackwell-sm120-cuda-extensions.md`](blackwell-sm120-cuda-extensions.md)
  - Interactive Viewer & Flyby Guide: [`../docs/visualizing-3dgs.md`](../docs/visualizing-3dgs.md)

---

## Executive Summary

This report documents the complete, end-to-end engineering methodology developed to transform a single **177.68-second handheld DJI Osmo Pocket 3 video** — augmented with **10 years of public airborne LiDAR (`2015–2024`)**, **6 epochs of `8 cm` aerial orthophotos (`2015–2025`)**, **15 municipal DC GIS vector layers**, and **curated ground & archival OSINT photography (including Library of Congress HABS `DC-860` view-camera plates and Carol M. Highsmith DSLR stills)** — into a **photorealistic, metrically georeferenced, physics-ready OpenUSD `26.11` environment** capable of running real-time bipedal **Microduck** robots in **NVIDIA Isaac Lab-Arena**.

Rather than relying on a single reconstruction paradigm, the project uncovered three high-leverage architectural principles that serve as a reusable blueprint for any future outdoor **SimReady 3DGS** digital twin:

1. **Temporal Consensus (`Change Over Time`) Beats Single-Epoch Filtering**: Fusing 5 independent LiDAR epochs (`2015–2024`) and multi-epoch orthophotos (`2019/2021/2023`) unlocked an exact **3-Class Temporal Decomposition** (`Class A` permanent architecture, `Class B` verified current-epoch installations, `Class C` ephemeral clutter) that provided objective centimeter-level geometric truth (`212,654` invariant points) and zero-hallucination car-free roadway fill.
2. **Decoupled Hybrid SimReady Architecture Beats Monolithic PBR Meshes**: After our forensic post-mortem proved why raw Marching Cubes → `xatlas` → scratch-Adam PBR meshes visually degrade outdoor urban architecture, pivoting to **Hybrid SimReady OpenUSD `26.11`** — pairing **NVIDIA `fVDB` Hilbert-ordered photorealistic 3DGS (`596.2 FPS`)** for visual rendering with an **invisible, planarized static PhysX triangle collider (`purpose="guide"`, `0.0000 mm` apron ripple)** and a **true signed `5 cm` GPU-queried 3D ESDF** — delivered both cinema-grade visuals and rock-solid tiny-foot bipedal physics simultaneously.
3. **Backup-Gated, Flyby-First Verification Prevents Regressions**: Locking immutable SHA-256 checkpoints before and after visual polish (`F.0` and `F.3`) and diagnosing the scene via real `1080p60` motion flybys caught critical production bugs (viewer `far_plane = 100 m` skyline clipping, zenith sky holes, `8.12 cm` p95 walking-apron ripples, and duplicate `PhysicsScene` conflicts) *before* robot simulation handoff.

### End-to-End Pipeline Architecture

```mermaid
flowchart TD
  subgraph Inputs["1. Diverse Multi-Source Inputs"]
    V["Handheld Video<br/>DJI Osmo Pocket 3 (10-bit 1080p60)"]
    L["5-Epoch Airborne LiDAR<br/>DC OCTO QL1 (2015-2024, 14.3 pts/m2)"]
    O["6-Epoch Aerial Orthophotos<br/>DC 8cm Imagery (2015-2025)"]
    G["Municipal GIS Vectors<br/>15 DC Layers (Buildings, Curbs, Trees, Lamps)"]
    OS["Curated Ground & Archival OSINT<br/>Highsmith DSLR + HABS DC-860 Plates"]
  end

  subgraph Vision["2. Photorealistic 3DGS + World-Model + GEOINT Fusion (Phases A-C)"]
    A["Phase A: Pre-Masked SfM (374/374)<br/>SAM 2.1 Video Tracking + 3D-Anchor Whitelist"]
    B["Phase B: Difix3D+ 2-Round Distillation<br/>96 Elevated/Pullback Novel Views (+2.26 dB)"]
    C["Phase C: Survey-Grade Sim(3)+ICP (8.32 cm)<br/>MoGe v1 + DA-V2 + Native gsplat Ortho Fusion"]
  end

  subgraph Geo["3. Chronological Truth, Meshing & Hybrid SimReady Pivot (Phases D-E.5)"]
    D["Phase D: 10-Yr Static Truth (212.7k pts)<br/>2DGS (14+2 Fixes) + 2.5cm Metric ENU TSDF"]
    E["Phase E MVP: 2cm/1cm Voxels + 5cm Signed ESDF<br/>VGGT-1B + Hunyuan3D-2mv Statues + PBR Post-Mortem"]
    E5["Phase E.5 (Option B): NVIDIA fVDB 0.5.1 (594 FPS)<br/>Phase C+ Chronological Cleanup + 0-Error Hybrid USD"]
  end

  subgraph Robotics["4. Backup-Gated Flyby, Polish & Robotics Handoff (Phase F -> Arena)"]
    F12["Phase F.0-F.3: Immutable Backups + 1080p60 Flybys<br/>far_plane=500 + Full-360 Zenith Sky Cap (596.2 FPS)"]
    F4["Phase F.4: Microduck Planar Apron (0.0000 mm Ripple)<br/>Zero-PhysicsScene Arena USD + GPU ESDF + 60fps Cam Rig"]
    AR["Isaac Lab-Arena (isaaclab-arena-private)<br/>Live Bipedal Microduck Flock + Final Video"]
  end

  V --> A --> B --> C
  L --> C
  O --> C
  G --> C
  L --> D
  O --> D
  OS --> E
  G --> E
  C --> D --> E --> E5 --> F12 --> F4 --> AR
```

### Quantitative Progression Across Every Milestone

| Milestone / Stage | Representation & Key Addition | Primitives / Tris | Masked PSNR (dB) | Masked SSIM | Geometric Truth Metric | Speed (`1893×1065`) | Deliverable Size |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| **Stage 3 (`v0` 7k)** | Unmasked 250-frame baseline | `1.30M` GS | `22.25` *(raw)* | `0.7361` | — | `430 FPS` | — |
| **Stage 4 (`v1` 30k)** | Unmasked 250-frame `absgrad` + `antialiased` | `943,224` GS | `25.256` *(static)* / `24.272` *(Gold)* | `0.7966` / `0.7960` | — | `542 FPS` | `212.3 MiB` |
| **Phase A (`v2` 40k)** | Inconsistency-gated Mask R-CNN + DeepLabv3 | `1,731,167` GS | `25.506` *(static)* / `25.037` *(Gold)* | `0.8120` / `0.8125` | `0.571 px` SfM | `350 FPS` | `389.6 MiB` |
| **Phase A (`v2.1-HD`)** | SAM 2.1 bidirectional tracking + 3D-anchor whitelist | `2,753,879` GS | `25.592` *(Gold)* | `0.8240` *(Gold)* | `100%` ghost removal | `223 FPS` | `619.8 MiB` |
| **Phase A.5 (`45k Clean`)** | Pre-masked 374-frame SfM + 100%-view + floater prune | `1,826,661` GS | `25.640` *(Real-32)* | `0.8696` | `0.541 px` SfM (`260k` pts) | `~330 FPS` | `411.1 MiB` |
| **Phase B (`Difix3D+`)** | 2-round 96-view elevated/pullback distillation | `1,899,553` GS | **`27.899`** (`+2.259`) | `0.8754` | `57.44 cm` 10% LiDAR MAE | `~310 FPS` | `427.5 MiB` |
| **Phase C (`C.3B GEOINT`)** | `Sim(3)+ICP` + `MoGe`/`DA-V2` + native `ortho` fusion | `1,987,582` GS | **`28.139`** | `0.8893` | `8.32 cm` ICP RMSE; `92.91%` 10-yr comp. | `245.1 FPS` (`gsplat`) | `447.3 MiB` |
| **Phase D.1 (`2DGS+TSDF`)** | 14+2 2DGS bug fixes + 2.5 cm Open3D TSDF mesh | `1.45M` surfels / `2.10M` tris | `25.720` *(held-out 47)* | `0.8295` | `18.15 cm` med (`9.94 cm` truth→mesh) | `174 FPS` (`2DGS`) | `86.5 MB` mesh |
| **Phase E MVP (PBR USD)** | `2 cm`/`1 cm` voxels + `5 cm` ESDF + `Hunyuan3D-2mv` + 4K PBR | `392k` UV tris (`50k` PhysX) | `20.32` *(PBR mesh)* | `0.538` | **`6.34 cm` med**, **`99.7%` comp.** | WebGL (`17.4 MiB` GLB) | `0` USD errors |
| **Phase E.5 (`C+ / fVDB`)** | Chronological cleanup + `fVDB` Hilbert + Hybrid USD | `2,061,173` GS + `50k` PhysX | **`28.035`** *(pure-static)* | **`0.8971`** | **`56.01 cm`** LiDAR MAE (`-2.75 cm`) | **`594.4 FPS`** (`fVDB`) | `464.0 MiB` (`0` USD err) |
| **Phase F.2 / F.4 (Final)** | Full-360° sky cap + `far_plane=500` + `0.0000 mm` apron | **`2,060,270` GS** + `50k` PhysX | `27.304` *(F.2 A/B)* / **`80.07 dB` SH** | `0.8937` | **`0.0000 mm`** apron ripple; `8` ESDF spawns | **`596.2 FPS`** (`fVDB`) | `1,133.05 MiB` bundle (`22` files) |

---

## 1. Infrastructure Foundation: Blackwell `sm_120` & Isolated Tool-Venv Topology

Before running a single reconstruction step, two infrastructure decisions prevented days of dependency conflicts and ABI breakage across a 7-model pipeline:

1. **Pinned Blackwell `sm_120` Core Runtime (`/opt/venv`)**:
   - Kept the primary `gsplat` environment strictly pinned to `torch==2.9.1+cu128` and `torchvision==0.24.1+cu128` inside our `Tier 1` devcontainer ([`.devcontainer/Dockerfile`](../../../.devcontainer/Dockerfile), [`.devcontainer/devcontainer.json`](../../../.devcontainer/devcontainer.json)) with pure-JIT editable `gsplat` (`BUILD_NO_CUDA=1`) backed by persistent `TORCH_EXTENSIONS_DIR` and `ccache` volumes.
   - Enforced **both** `TORCH_CUDA_ARCH_LIST="12.0"` (for `gsplat`/`ppisp`) **and** `CUDA_ARCHITECTURES="120"` (for `fused-ssim`, which ignores `TORCH_CUDA_ARCH_LIST`) plus upstream `fused-bilagrid` commit `3bd774b6` — verified at build time via `cuobjdump --list-elf | grep sm_120` (see [`blackwell-sm120-cuda-extensions.md`](blackwell-sm120-cuda-extensions.md)).
   - Routed all heavy caches (`HF_HOME`, `TORCH_HOME`, `UV_CACHE_DIR`, `PIP_CACHE_DIR`, `TMPDIR`), working datasets (`data/`), training outputs (`results/`), and read-only backups (`gsplat_3dgs/backups/`) onto fast NVMe (`> 2.3 TB` free) while keeping the root container overlay lean.

2. **Strict Multi-Venv Isolation Strategy (Never Pollute `/opt/venv`)**:
   Every external foundation model, geospatial stack, or next-gen CUDA wheel ran in its own standalone `uv` virtual environment under `gsplat_3dgs/tools/<tool>/.venv/`, exchanging data solely via standard disk formats (`.png`, `.npz`, `.ply`, `.tif`, `.usdc`, `.json`):

| Isolated Venv (`gsplat_3dgs/tools/...`) | Key Packages / Versions | Role in Pipeline | Why Isolated |
| :--- | :--- | :--- | :--- |
| **`sam2/.venv`** | `sam2`, `facebook/sam2.1-hiera-large`, `torch 2.9.1+cu128` | Bidirectional dynamic object video tracking (`90–126` tracks) | Keeps SAM 2.1 deps & HF cache decoupled from `gsplat` |
| **`Difix3D/.venv`** | `diffusers==0.25.1`, `transformers==4.38.0`, `peft==0.9.0`, `numpy==1.26.4` | Single-step novel-view artifact repair (`nvidia/difix_ref`, `11.5 img/s`) | Requires legacy `diffusers`/`numpy 1.x` incompatible with newer stacks |
| **`geoint/.venv`** | `laspy[lazrs]`, `pyproj`, `rasterio`, `shapely`, `open3d 0.20.0` | Multi-epoch LAS/LAZ fusion, GeoTIFFs, `EPSG:26985` + `GEOID18`, TSDF | Heavy CPU GIS/geodesy binaries kept off GPU training env |
| **`moge/.venv`** | `MoGe v1`, `Depth-Anything-V2-Metric`, `torch 2.9.1+cu128` | Dense monocular camera normals & LiDAR-calibrated depth priors | Avoids model-specific `transformers`/`timm` version clashes |
| **`mv3d/.venv`** | `VGGT-1B`, `Hunyuan3D-2mv` (shape-only) | Multi-view OSINT statue registration & watertight 3D mesh generation | Heavy 3D diffusion/foundation deps (`GPU0` 96 GB) |
| **`simready/.venv`** | `usd-core 26.11`, `nvdiffrast`, `Marigold-IID/Normals`, `OpenEXR 3.5.5`, `xatlas` | Differentiable PBR, OpenUSD `26.11` assembly & 30-validator verification | Isolates `usd-core` & `nvdiffrast` CUDA JIT |
| **`fvdb/.venv`** | `fvdb-core 0.5.1+pt211.cu128`, `torch==2.11.0+cu128` | `3.17 s` GPU NanoVDB `1.5 cm` TSDF & `596 FPS` Hilbert-ordered 3DGS | Requires `PyTorch 2.11` (incompatible with `/opt/venv`'s pinned `2.9.1`) |

---

## 2. Multi-Source Data Fusion Taxonomy (Handheld + GEOINT + GIS + OSINT)

One of the defining successes of this project was proving how **heterogeneous, non-coincident data sources** — spanning a full decade (`2015–2026`), ground + aerial + archival viewpoints, and point/raster/vector/image modalities — can be fused into one metrically locked frame without visual artifacts or coordinate drift.

| Source Category | Specific Dataset / Asset | Coverage & Resolution | Coordinate Frame / Projection | Role in Final Digital Twin | Key Discovery / Hygiene Gate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Handheld Mobile Capture** | `media_3dgs/DJI_20261203140438_0492_D.MP4` (DJI Osmo Pocket 3) | `1920×1080`, 10-bit HEVC `bt709`, `59.94 fps`, `177.68 s` (`0–166 s` kept → `374` sharpest PNGs) | Local COLMAP → `Sim(3)+ICP` → Metric ENU | Primary photorealistic `Dec 2026` appearance, `GTC26` sign, fountain, carved text, foreground foliage | Must convert `bt709 tv → full sRGB rgb24`, trim walking-away tail (`t > 166 s`), and pre-mask dynamic objects *before* SfM |
| **Multi-Epoch Airborne LiDAR (`2015–2024`)** | DC OCTO QL1 LAS tiles `2016.las` + `2015.las` (`2015, 2018, 2020, 2022, 2024`) + USGS 3DEP `2015` cross-check | `645,916` pts in `120 m` radius (`14.28 pts/m²` in 2024); `212,654` 10-yr invariant pts (`>= 4/5` epochs) | `EPSG:26985` (MD State Plane, meters) + `NAVD88` (`GEOID18 N = -32.0842 m`) → Metric ENU | Survey-grade `Sim(3)+ICP` lock (`8.32 cm` RMSE), 10-yr static architectural truth, 90%/10% held-out depth eval, planar apron fit (`n = 4,821` ground pts) | `1.00 cm` vertical agreement across epochs; `>= 4/5`-epoch voxel occupancy removes 100% of cars, pedestrians, tents, and signage |
| **Multi-Epoch Aerial Orthophotos (`2015–2025`)** | DC OCTO `8 cm` RGB orthophotos (`2015, 2017, 2019, 2021, 2023, 2025`) | `8 cm/px` true-ortho GeoTIFFs covering full block + 14th St NW + Ronald Reagan Building roof | `EPSG:26985` → Metric ENU | Zero-hallucination supervision for unobserved roofs & 14th St NW via native `gsplat` `camera_model="ortho"` (`93,648` aerial splats + `97,725` Phase C+ road disks) | **Newer ≠ cleaner!** `Ortho_2025` had deep building shadows & curb construction; `2015` had rush-hour traffic. Using shadow-free `2019+2023` (plaza) & multi-epoch pixel median over road polygons gave 100% car-free asphalt |
| **Municipal Vector GIS (`15` DC Layers)** | DC Open Data `buildings_2023.geojson`, `Planimetrics_2023` (roads, curbs, sidewalks, grates), street lights (`18`), poles (`3`), signals (`2`), UFA trees (`10`) | Survey-grade 2D/2.5D polygons & point features | `EPSG:4326` / `EPSG:26985` → Metric ENU | Protected `587,926` curved Ronald Reagan Building splats (`+2.5 m` buffer) during pruning; defined exact road/curb masks for car-free ortho median & curb-edge cleanup | Polygon-gated pruning prevented ever deleting real facades, street lamps, or trees while aggressively cleaning traffic lanes |
| **Curated Ground & Archival OSINT** | `26` vetted photos (`19` RGB: Carol M. Highsmith DSLR + Wikimedia/ground stills; `7` Library of Congress HABS `DC-860` B&W plates); `32` false positives purged | High-res close-ups of *Justice* & *Reason* bronze statues, upper Reagan facade, and historic stonework | Uncalibrated → `VGGT-1B` sub-batches (`<= 24` views) + gauge-safe BA locked to Metric ENU DJI/LiDAR | Multi-view 3D foundation statue reconstruction (`VGGT-1B` + cardinal `Hunyuan3D-2mv`, IoU `0.834–0.896`) & upper-facade context | Always apply EXIF transpose, crop HABS black film rebates & white catalog strips, and free principal-point shift **`cy` ONLY on view-camera plates** (preventing `fy`/`cy`/pitch collinearity drift) |
| **Geodetic & SH Rotation Bridge** | `geoint_transform_full.json` + exact fp64 Condon-Shortley Wigner-D matrices (`l = 1..3`) | Exact `Sim(3)` (`scale = 8.71461 m/unit`, `R`, `t`) + ENU↔ECEF↔WGS84 | COLMAP ↔ Metric ENU (`+X` E, `+Y` N, `+Z` U) ↔ `EPSG:26985` / `EPSG:4979` | Exact Metric ENU `.ply` & OpenUSD export with `sh_degree = 3` view-dependent fidelity verified at **`80.07–80.42 dB` PSNR identity** | Rotating 3DGS positions/quaternions without Wigner-D rotating `shN` (`l = 1..3`) silently corrupts specular reflections; enforce `> 60 dB` render identity gate |

---

## 3. Core Conceptual Model: 3-Class Temporal Decomposition (`Class A / B / C`)

Every outdoor urban scene captured in the wild contains three physically distinct object classes that single-date algorithms conflate. Formalizing this taxonomy early was the single most important design decision in the project:

| Class | Physical Definition | How Identified | Pipeline Treatment |
| :--- | :--- | :--- | :--- |
| **Class A — Permanent Static Architecture** | Granite plaza, 3-tier fountain, bronze statues (*Justice* & *Reason*) & pedestals, 14th St NW asphalt & curbs, Ronald Reagan Building facade (`50.41%` of core `r <= 65 m` splats) | Occupied in `>= 4/5` DC LiDAR epochs (`2015–2024`, `212,654` pts) + `buildings_2023.geojson` + COLMAP static tracks (`track_length >= 6`) | **Locked & preserved** across all pruning/refinement stages; serves as non-circular centimeter truth (`6.34 cm` voxel median, `13.07 cm` 3DGS median) |
| **Class B — Verified Current-Epoch Installations** | Intentional new/temporary landmarks present in `Dec 2026` capture: green acrylic **`GTC26`** sign & plinth (`18,541`–`136,117` splats depending on mask radius; `5.93%` of core) | 3D DBSCAN segmentation + explicit Metric ENU bounding box verified against `Dec 2026` video | **Explicitly protected** from historical LiDAR erosion; exposed as an OpenUSD `ClassB_GTC26` **VariantSet** (`Present_Dec2026` vs. `Historical_2015_2024`) and an analytical CSG union in `esdf_reward.py` |
| **Class C — Ephemeral / Unwanted Clutter & Artifacts** | Walking/standing pedestrians (incl. Frame 24 ped), baby stroller, camera-operator shadow, moving/parked cars & tour bus on 14th St NW, near-field sky plumes (`D1`), paver smears (`D3`) (`43.66%` unmatched) | Pre-SfM + SAM 2.1 video tracking + warm-up render residual gating + outside `Class A ∪ Class B` envelope | **Aggressively masked, pruned, or replaced** by multi-epoch car-free `8 cm` ortho disks or smooth far-field sky caps — without ever touching Class A or B |

---

## 4. Phase-by-Phase Engineering Walkthrough (Phases A → F.4)

### Phase A — Clean Ground Reconstruction: Pre-Masked SfM, SAM 2.1 Video Tracking & Floater Pruning
- **Plan & Log**: [`Nvidia_GTC-DC-2026_plan.md`](../plans/Nvidia_GTC-DC-2026_plan.md), [`Nvidia_GTC-DC-2026-3dgs-report.md`](Nvidia_GTC-DC-2026-3dgs-report.md)
- **What we built**:
  - Extended [`examples/datasets/colmap.py`](../../../examples/datasets/colmap.py) and [`examples/simple_trainer.py`](../../../examples/simple_trainer.py) with per-image distractor masking, RGB-only loss zeroing in `RGB+ED` mode, `masked_l1`, NaN-safe depth guards, `test_every <= 0` full-view training, and eroded-mask `masked_psnr` / `masked_ssim`.
  - Upgraded from single-frame Mask R-CNN + DeepLabv3 (`v2`, `+0.250 dB`) to **bidirectional `SAM 2.1` video propagation (`v2.1-HD`)** protected by a **COLMAP Static 3D-Anchor Whitelist (`track_length >= 6`)** so dark bronze statues and fountain rims were never misclassified as people, achieving **`+1.32 dB` Gold PSNR** and **100% ghost removal** (pedestrians, stroller, operator shadows).
  - Scaled to **dense 3.0 fps pre-masked `pycolmap 4.2.1` SfM (`Phase A.5`)**: `374 / 374` frames registered (`100%`), **`260,450` pure-static 3D points** (`+73%`), mean reprojection error tightened to **`0.5410 px`**, followed by a 45k 100%-view showcase bake (`909.6 s`, `4.26 GB` VRAM) and `726,761`-splat floater pruning (`1,826,661` GS, `411.1 MiB`).
- **Key Limit Identified**: Eye-level-only handheld supervision left ragged dark perimeter streaks and sky clouds when viewed from 35° elevated bird's-eye or wide pullback angles — motivating Phase B and Phase C.

### Phase B — `Difix3D+` Two-Round World-Model Distillation (Elevated & Pullback Novel-View Repair)
- **What we built**:
  - Provisioned `nvidia/difix_ref` (`bfloat16`, `5.79 GiB` VRAM, `11.53 img/s` at `1024×576`, `num_inference_steps=1`, `timesteps=[199]`, `guidance_scale=0.0`, prompt `"remove degradation"`) in isolated `Difix3D/.venv`.
  - Rendered **96 targeted novel views** (3 elevated/pullback rings) each paired with its nearest clean real training frame (`>= 90%` static mask keep), repaired them with `Difix3D+` (`45.7 s`/round), and ran **2 rounds of distillation** (`8k` steps with densification + `6k` frozen-densification polish, 70–75% real masked `1893×1065` + 25–30% Difix `1024×576`).
- **Result**: **`+2.259 dB` Real-32 Masked PSNR jump (`25.640 → 27.899 dB`)**, `0.8754` SSIM, smooth granite pavers in elevated orbits, and **zero text hallucination** on `GTC26` or carved `MEMORY OF OSCAR S. STRAUS` granite lettering (`1,899,553` GS, `427.5 MiB`).

### Phase C — Multi-Source GEOINT & Native `gsplat` Aerial-Ground Orthophoto Fusion
- **Plan**: [`Nvidia_GTC-DC-2026_phase_c_geoint_plan.md`](../plans/Nvidia_GTC-DC-2026_phase_c_geoint_plan.md)
- **What we built**:
  - Co-registered the full `360°` `2024` QL1 LiDAR (`2016.las` + `2015.las`, `645,916` pts) and synthesized `straus_ortho_clean_8cm.tif` (shadow-free `2019+2023` plaza + 3-epoch car-free median on `Planimetrics_2023` roads).
  - Locked COLMAP → Metric ENU via landmark-anchored `Sim(3)` + balanced walls/fountain/ground multi-scale ICP: `scale = 8.71461 m/unit`, **`8.32 cm` Point-to-Plane RMSE (`3.48 cm` median)**, with a stratified 90%/10% static LiDAR train/eval split (`225,809` / `25,089` pts).
  - Generated dense `MoGe v1` world-polarity-verified normals (`median dot = 0.8165`) and LiDAR-calibrated `DA-V2-Metric` depth across all 374 frames (`49.9 s`).
  - Executed **staged ablation (`C.3A → C.3B`)**: `C.3A` tightened hero normals (`-23%` error, `28.175 dB`); `C.3B` injected `93,648` unobserved aerial LiDAR context splats supervised by `straus_ortho_clean_8cm.tif` via **native `gsplat` `camera_model="ortho"`** (`o_rgb -73%`, `o_dsm -45%` to `3.67 cm`, **`28.139 dB` PSNR / `0.8893` SSIM**).
  - Exported geospatial standards: exact fp64 Wigner-D rotated Metric ENU `.ply` (`76.94 dB` identity), `EPSG:26985` `Dec 2026` `8 cm` GeoTIFF Ortho + DSM, OGC 3D Tiles 1.1 `tileset.json`, and Omniverse `openusd_nurec_spec.json`.

### Phase D — Full-Stack Validation, 10-Year Chronological Truth & 2DGS + TSDF Meshing
- **Plan & Findings**: [`Nvidia_GTC-DC-2026_phase_d_validation_chronology_and_mesh_plan.md`](../plans/Nvidia_GTC-DC-2026_phase_d_validation_chronology_and_mesh_plan.md), [`chronological-geoint-and-3dgs-vs-2dgs-findings.md`](chronological-geoint-and-3dgs-vs-2dgs-findings.md)
- **What we built**:
  - **Stage 0 Audit**: Caught and rejected a blind height-based sky-pruning ablation (`-1.09 dB` PSNR regression) and logged three targeted visual defects (`D1` bird's-eye sky plume, `D2` 14th St parked bus/car streaks, `D3` behind-fountain paver smear).
  - **Stage 1 10-Year Truth**: Fused 5 DC LiDAR epochs (`2015, 2018, 2020, 2022, 2024`) → `212,654` invariant architectural points; Phase C 3DGS scored **`92.91%` completeness (`<= 50 cm`, `13.07 cm` median)**.
  - **Phase D.1 2DGS Remediation & TSDF**: Fixed **14 audited bugs + 2 upstream `gsplat` bugs** (including `.contiguous()` in [`gsplat/cuda/_wrapper.py`](../../../gsplat/cuda/_wrapper.py) 2DGS projection backward and zero-NaN `normals_from_depth.detach()` in [`examples/simple_trainer_2dgs.py`](../../../examples/simple_trainer_2dgs.py); `tests/test_2dgs.py` `18/18` PASS), trained 30k 2DGS (`1.45M` surfels, `25.720 dB` held-out), and extracted a `2.5 cm` Metric ENU Open3D `VoxelBlockGrid` TSDF mesh (`2.10M` tris, `18.15 cm` median vs. 10-yr truth, `9.94 cm` truth→mesh).

### Phase E MVP → Forensic PBR Post-Mortem → Phase E.5 (Option B: NVIDIA `fVDB` + Hybrid OpenUSD `26.11`)
- **Plan & Post-Mortem**: [`Nvidia_GTC-DC-2026_phase_e_simready_openusd_plan.md`](../plans/Nvidia_GTC-DC-2026_phase_e_simready_openusd_plan.md), [`phase-e-mesh-pbr-visual-postmortem.md`](phase-e-mesh-pbr-visual-postmortem.md)
- **What succeeded in Phase E MVP**:
  - **Geometry & Physics (`E.1A`)**: Full-res `1893×1065` ENU voxel fusion (`2.0 cm` plaza + `1.0 cm` `GTC26` + `10 cm` upper Reagan shell `Z = 10–42.7 m` + car-free roadway fill) achieved **`99.7%` hero completeness within `25 cm`** and **`6.34 cm` median accuracy** vs. 10-year static truth, plus a **true signed `5 cm` 3D ESDF (`straus_esdf_5cm.npz`, `[-1.39, +8.95] m`)** and a **`50k`-tri static PhysX collider (`purpose="guide"`, zero `RigidBodyAPI`)**.
  - **Multi-View OSINT Statues (`E.1B`, `GPU0` 96 GB)**: `VGGT-1B` (`9.3 s`, `0.25–0.34 m` anchor accuracy) + cardinal-only shape-only `Hunyuan3D-2mv` (`12.7 s`/statue) + `nvdiffrast` silhouette lock produced watertight *Justice* & *Reason* bronze meshes (`IoU 0.834–0.896`).
  - **OpenUSD `26.11` Compliance (`E.3`)**: `0` errors / `0` warnings across all `30` `pxr.UsdValidation` validators.
- **Why we pivoted away from the MVP PBR mesh (`E.2-v2` parked)**:
  - Live `viser` inspection exposed 5 deterministic visual regressions (`phase-e-mesh-pbr-visual-postmortem.md`): (1) bumpy TSDF → `xatlas` UV confetti wasting `> 65%` of `4K` atlas area on gutters, (2) scratch-Adam chromatic noise + `0.50` unhit grey plastic patches, (3) missing `.glb` `TANGENT` vertex attribute causing `dFdx/dFdy` foil artifacts, (4) stock `viser` city HDR skybox framing a floating `25 m` island, and (5) unplanarized architectural planes.
- **The Winning Pivot — Phase E.5 (Option B)**:
  - **NVIDIA `fVDB 0.5.1+pt211.cu128` Integration**: Benchmarked GPU NanoVDB `1.5 cm` sparse TSDF over all `180` full-res frames in **`3.17 s`** (`136.2M` voxels, `18.44M` GPU Marching Cubes tris in **`0.13 s`**) and GPU NanoVDB **Hilbert curve spatial ordering** (`208.5 ms`), boosting `1893×1065` rendering to **`594.4 FPS` (`1.68 ms`)** on RTX 5090!
  - **Phase C+ Chronological Cleanup**: Surgically pruned `27,454` (`1.38%`) Class C defect splats (`D1` sky plume, `D2` parked bus/cars replaced by `97,725` car-free 5-epoch ortho road disks, `D3` corridor smears, Frame 24 standing pedestrian) while strictly protecting `587,926` Reagan Building splats and `136,117` `GTC26` splats — tightening held-out LiDAR MAE **`58.76 → 56.01 cm` (`-2.75 cm`)** with **`28.035 dB` pure-static PSNR / `0.8971` SSIM** and **`80.42 dB`** ENU SH-rotation identity.
  - **Zero-Error Hybrid OpenUSD `26.11`**: Paired `2,061,173` Hilbert-ordered `ParticleField3DGaussianSplat` primitives (`ClassB_GTC26` VariantSet) + invisible `50k`-tri static PhysX collider (`0` errors, `0` warnings across all `30` USD validators) and verified `gsplat` `3DGUT` fisheye `RGB+ED` (`depth_med = 10.94 m`).

### Phase F (`F.0 → F.4`) — Backup-Gated Flybys, Zero-Jitter Polish & Isaac Lab-Arena Microduck Handoff
- **Plan & Session Log**: [`Nvidia_GTC-DC-2026_phase_f_flyby_and_isaaclab_arena_microduck_plan.md`](../plans/Nvidia_GTC-DC-2026_phase_f_flyby_and_isaaclab_arena_microduck_plan.md), [`20261208_023715_040481368.md`](../../memory/sessions/20261208_023715_040481368.md)
- **`F.0` & `F.3` Immutable Backups**: Locked two read-only SHA-256 archives (`gsplat_3dgs/backups/f0_phase_c_plus_baseline/`, `2.33 GiB`, `12/12` OK; `gsplat_3dgs/backups/f3_visual_polished/`, `1.07 GiB`, `13/13` OK) guaranteeing zero unintended visual regressions during robotics packaging.
- **`F.1` Flyby-First Motion Audit**: Built [`examples/render_flyby_video.py`](../../../examples/render_flyby_video.py) (`1080p60` H.264 CRF 16 at `~67 FPS` end-to-end) and authored 3 `nerfview`-compatible Metric ENU trajectories (`01_gtc26_hero_showcase.json` `24 s`, `02_straus_architectural_flyby.json` `30 s`, `03_microduck_ego_parade.json` `18→20 s`). Inspecting real motion frames caught 4 defects invisible in single stills: default `far_plane = 100 m` skyline black clipping, an upward-looking Microduck-ego zenith sky hole, a secondary NW floating cloud, and dark 14th St curb smudges.
- **`F.2` Zero-Jitter Visual Polish**: Fixed [`examples/simready_viewer.py`](../../../examples/simready_viewer.py) defaults (`far_plane = 500.0`, `rasterize_mode = "antialiased"`), pruned `4,359` (`0.21%`) targeted defect splats leaving all `2,056,814` other splats untouched, added a seamless **full-360° `r = 360 m` upper-zenith smooth overcast sky cap (`3,456` tangent disks, `el ∈ [16°, 89°]`)**, and re-applied `fVDB` Hilbert ordering (**`596.2 FPS` / `1.68 ms`**, **`80.07 dB`** SH identity). Verified via `ab_f0_vs_f2_flyby_compare.mp4` (`1,800` side-by-side frames) and promoted to `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply`.
- **`F.4` Robotics-Grade Microduck Handoff Bundle (`straus_memorial_isaaclab_arena_v1`, `22` files, `1,133.05 MiB`, `22/22` SHA-256 OK)**:
  - **Planarized Granite Walking Apron Collider**: Fitted `z = +0.00177*x - 0.00050*y - 0.4459` to `n = 4,821` 10-year LiDAR ground points (`1.57 cm` median residual) and smoothed `3,320` walking-apron vertices from **`p95 ripple 8.12 cm → 0.0000 mm max`** so tiny bipedal Microduck feet (`~25–35 cm` robots) never snag, while keeping exact 3D colliders on `GTC26`, fountain steps, pedestals, and the `~15 cm` 14th St curb (`purpose="guide"`, zero `RigidBodyAPI`, rubber-foot friction `0.85 / 0.75 / 0.02`).
  - **Zero-Duplicate-`PhysicsScene` Arena USDs**: Delivered `straus_memorial_arena_scene.usdc` (visual + physics) and `straus_memorial_arena_physics_only.usdc` (headless `1024+`-env RL), plus `convert_to_nurec_usdz_5x.sh` if `omni.rtx.spg` requires NuRec `.usdz` — all passing `30/30` `pxr.UsdValidation` validators (`0` errors, `0` warnings, `PhysicsScene = 0`).
  - **Synchronized 60 fps Flyby Rig, Spawns & GPU ESDF Reward**: Included `cameras_flyby_rig.usdc` (3 animated `60 fps` `UsdGeom.Camera` prims), `load_isaac_camera_path.py` (`opengl`/`ros`/`world` `wxyz` quaternions), 5 reference `1080p60` MP4s, `microduck_spawns_enu.json` (**8 ESDF-verified spawns** with `+0.31 m` to `+0.40 m` clearance and `object_min_z <= -1.0` contract), and CUDA-tested `esdf_reward.py` (`StrausESDFReward` with analytical `ClassB_GTC26` CSG union).

---

## 5. Visual Audit Progression Gallery

Every major transition was gated by visual inspection of multi-view storyboards archived under [`../plans/media/`](../plans/media/):

| Stage / Milestone | Key Visual Proof |
| :--- | :---: |
| **Multi-Epoch Ortho Audit (`2019–2025`)** — Proving `Ortho_2025` shadow/construction regressions vs. car-free multi-epoch composite | ![Multi-Year Ortho Compare](../plans/media/ortho_multiyear_compare.jpg) |
| **Phase A → B (`Difix3D+` Distillation)** — Ragged elevated perimeter streaks restored into continuous granite pavers (`+2.26 dB`, zero text warp) | ![Phase A vs B Orbit](../plans/media/phase_a_vs_b_orbit.jpg) |
| **Phase B → C (`GEOINT + Ortho Fusion`)** — Unobserved rooftops & car-free 14th St NW filled via native `camera_model="ortho"` | ![Phase B vs C Orbit](../plans/media/phase_b_vs_c3a_vs_c3b_orbit.jpg) |
| **Stage 1 (10-Year Chronological Truth)** — `Class A` permanent architecture (`92.91%` completeness), `Class B` `GTC26`, `Class C` clutter isolation | ![Stage 1 Chronological Diff](../plans/media/stage1_chronological_diff_audit.jpg) |
| **Phase E Forensic PBR Post-Mortem** — Diagnosing `xatlas` UV confetti (`>65%` gutter waste), scratch-Adam noise, and missing `TANGENT` | ![Phase E Forensic UV Post-Mortem](../plans/media/phase_e_forensic_uv_postmortem.jpg) |
| **Phase C+ Chronological 3DGS Cleanup** — `D1` sky plume, `D2` parked bus/cars, `D3` corridor smear, and Frame 24 pedestrian removed | ![Phase C+ Chronological Cleanup](../plans/media/phase_c_plus_chronological_cleanup_audit.jpg) |
| **Phase F.1 Baseline Flyby Audit** — Real `1080p60` motion audit exposing `far_plane=100 m` skyline clip, ego sky hole, and NW cloud | ![Phase F.1 Baseline Flyby Audit](../plans/media/phase_f1_baseline_flyby_audit.jpg) |
| **Phase F.2 Before vs. After A/B** — Full-360° zenith sky cap, `far_plane=500 m`, NW cloud & curb cleanup (`596.2 FPS` `fVDB`) | ![Phase F.2 Before vs After A/B](../plans/media/phase_f2_before_vs_after_flyby_ab.jpg) |

---

## 6. Hard-Won Lessons & Anti-Patterns (Never Repeat These)

1. **Never Trust "Newest = Cleanest" in Geospatial Data**: `Ortho_2025` had harsh winter shadows and active curb construction; `2015` had rush-hour cars. Always visually audit every historical epoch and compute polygon-masked temporal medians over clean epochs.
2. **Never Run Blind Global Height Pruning on 3DGS**: Hard-pruning above `DSM + 1.8 m` or `+5.0 m` deleted real lampposts, banners, and distant sky cards (`-1.09 dB` PSNR regression). Gate every prune by `Class A` (10-yr LiDAR + building polygons) and `Class B` (3D DBSCAN bbox) protection masks.
3. **Never Feed Raw Marching Cubes TSDF Straight into `xatlas` + Scratch-Adam PBR**: High-frequency `1–2 cm` TSDF bumps shatter flat architectural planes into UV confetti (`> 65%` wasted gutter area) and cause mipmap bleeding + chromatic noise. Either use **Hybrid 3DGS + Invisible PhysX** (Option B) or planarize architecture first, use semantic planar/box UVs, warm-start via direct multi-view photo projection, and always export MikkTSpace `TANGENT`.
4. **Never Leave Uncalibrated Shift Parameters Free Globally (or Fixed on View Cameras)**: When bundle-adjusting archival HABS view-camera plates alongside modern DSLR/mobile frames, lock `(cx, cy)` on modern cameras and free **`cy` ONLY on archival shift-lens plates** to prevent `fy`/`cy`/pitch collinearity drift.
5. **Never Forget Wigner-D SH Rotation When Exporting to Metric ENU**: Transforming splat positions and quaternions into ENU without rotating `shN` bands `l = 1..3` silently breaks specular highlights. Always enforce an automated **`> 60 dB` render identity gate** (we achieved `80.07–80.42 dB`).
6. **Never Bake `/World/PhysicsScene` or `RigidBodyAPI` into Shared Robotics Environment USDs**: Isaac Lab-Arena owns the authoritative PhysX/Newton `PhysicsScene`. Static environment colliders must omit `/World/PhysicsScene`, set `purpose="guide"` + `CollisionAPI` + `MeshCollisionAPI("none")`, and carry **zero `RigidBodyAPI`**.
7. **Never Put Tiny Bipeds on Raw Decimated Marching Cubes Floors**: `1–2 cm` (or `8 cm` p95) decimation ripples trip `25–35 cm` bipedal robots. Fit a mathematical plane to multi-epoch LiDAR ground points across the walking apron (`0.0000 mm` ripple) while preserving 3D triangle colliders on curbs, steps, plinths, and statues.
8. **Watch Negative ENU Ground Elevations (`Z_enu < 0`) in RL Frameworks**: Because our Metric ENU origin sits slightly above the granite apron (`Z_enu ≈ -0.45 m`, 14th St at `-0.84 m`), default Arena reset thresholds (`object_min_z = 0.0`) would immediately terminate episodes. Always publish explicit vertical bounds (`object_min_z <= -1.0`) in the handoff contract.
9. **Never Ship a Viewer with `far_plane = 100 m` for Outdoor Urban Scenes**: Distant buildings (`140–175 m`) and far sky shells (`360 m`) clip into black voids during live viewing and video export; default to `far_plane = 500.0` and `rasterize_mode = "antialiased"`.
10. **Never Pollute the Core CUDA Environment**: Keep `/opt/venv` frozen on pinned `torch+cu128` and isolate `SAM 2.1`, `Difix3D+`, `MoGe`, `VGGT`/`Hunyuan3D`, `usd-core`, and `fVDB` (`torch 2.11`) in separate venvs communicating via standard file artifacts.

---

## 7. Reusable Blueprint: Step-by-Step SOP for Future SimReady 3DGS + GEOINT + OSINT Projects

Use this 8-stage checklist as a standard operating procedure whenever building a new SimReady outdoor or mixed-source 3DGS scene for robotics simulation:

| Stage | Objective | Mandatory Actions | Quantitative Go / No-Go Gate |
| :---: | :--- | :--- | :--- |
| **0. Environment & Storage** | Lock reproducible GPU/NVMe foundation | Verify CUDA/PyTorch ABI & `sm_120` cubins (`cuobjdump`), mount fast NVMe caches, create isolated tool venvs | Core smoke test PASS; `/opt/venv` untouched |
| **1. Multi-Source Ingestion & Visual Audit** | Assemble & vet all diverse data before training | Trim handheld video (BT.709→sRGB, sharpness-windowed); collect `>= 3–5` LiDAR epochs, `>= 3` ortho epochs, municipal GIS vectors, and curated OSINT; visually reject shadowed/cluttered epochs | Clean multi-epoch static truth (`>= 4/5` LiDAR), car-free ortho composite, vetted OSINT manifest |
| **2. Pre-Masked SfM & Clean 3DGS** | Build ghost-free ground reconstruction | Pre-mask dynamic objects before `pycolmap` SfM; run bidirectional `SAM 2.1` tracking + COLMAP static 3D-anchor whitelist + residual gating; train `antialiased` + `absgrad` + `--depth_loss`; prune floaters | `100%` registration, `< 0.6 px` reproj error, `0` foreground pedestrian/shadow ghosts on zoomed crops |
| **3. Novel-View World-Model Repair** | Fill elevated/pullback blind spots | Render targeted elevated/pullback rings paired with nearest clean real frames; run 2-round `Difix3D+` render→repair→distill (`70–75%` real + `25–30%` repaired) | `+1.5` to `+2.5 dB` Masked PSNR; zero text/sign hallucination |
| **4. Metric GEOINT Lock & Ortho Fusion** | Anchor to survey-grade Metric ENU | Landmark-locked `Sim(3)+ICP` to multi-epoch LiDAR; define `Class A / B / C` masks; fuse `MoGe`/`DA-V2` priors + aerial context splats via native `gsplat` `camera_model="ortho"`; export fp64 Wigner-D ENU PLY | `< 10 cm` ICP RMSE; `> 60 dB` SH-rotation render identity; `>= 90%` 10-yr static completeness |
| **5. Physics & ESDF Extraction** | Build decoupled robotics collision & planning fields | Extract `1.5–2.0 cm` GPU NanoVDB (`fVDB`) or Open3D TSDF; fuse upper building shells & car-free road surfaces; compute signed `5 cm` 3D ESDF; planarize robot walking aprons to LiDAR ground plane (`< 2 mm` ripple) | `< 10 cm` median mesh vs. static truth; `0.00 mm` walking apron ripple; verified ESDF sign `< 0` inside obstacles, `> 0` in free space |
| **6. Hybrid OpenUSD & Motion Flyby Polish** | Assemble `0`-error USD & polish via real video | Lock immutable SHA-256 backup #1; author `nerfview` flyby paths & render `1080p60` baseline MP4s; fix clipping (`far_plane=500`), sky cap, and Class C defects; apply `fVDB` Hilbert ordering; verify A/B video; lock backup #2 | `0` `pxr.UsdValidation` errors/warnings; `>= 500 FPS` `fVDB`; A/B video PASS; `100%` SHA-256 verification |
| **7. Robotics Arena Handoff Bundle** | Decouple asset generation from sim codebase | Package strictly relative `./` USDs (zero `PhysicsScene`, visual+physics & physics-only), optional NuRec `.usdz` converter, animated `60 fps` USD camera rig + JSON/Python loader, GPU `esdf_reward.py`, verified spawns JSON, `HANDOFF_BRIEF.md`, and `SHA256SUMS.txt` | `100%` `sha256sum -c` PASS; `PhysicsScene == 0`; CUDA `esdf_reward.py` PASS on all spawns; zero mutation of frozen visual backup |

---

## 8. Repository Code & Artifact Cross-Reference Map

### Code Added or Remediated in This Repository (`gsplat`)
- [`examples/datasets/colmap.py`](../../../examples/datasets/colmap.py) — Per-image distractor mask loading, `patch_size` crop alignment, 4-neighbor bilinear depth-point mask filtering, `test_every <= 0` full-view showcase mode.
- [`examples/simple_trainer.py`](../../../examples/simple_trainer.py) — RGB-only masking in `RGB+ED` mode, `masked_l1`, empty-depth-point NaN guard, un-blacked `eval()` renders with eroded-mask `masked_psnr` / `masked_ssim`.
- [`examples/simple_trainer_2dgs.py`](../../../examples/simple_trainer_2dgs.py), [`examples/simple_viewer_2dgs.py`](../../../examples/simple_viewer_2dgs.py), [`examples/gsplat_viewer_2dgs.py`](../../../examples/gsplat_viewer_2dgs.py), [`gsplat/cuda/_wrapper.py`](../../../gsplat/cuda/_wrapper.py) — Closed `14 + 2` 2DGS training/viewer/CUDA wrapper gaps (`tests/test_2dgs.py` `18/18` PASS).
- [`examples/simready_viewer.py`](../../../examples/simready_viewer.py) — Interactive Hybrid SimReady `viser` viewer (`far_plane = 500.0`, `rasterize_mode = "antialiased"`, `background = False`, toggleable `5 cm` signed ESDF contours and static PhysX collider wireframe, `nerfview` camera-path panel).
- [`examples/render_flyby_video.py`](../../../examples/render_flyby_video.py) — Headless GPU `1080p60` / `4K60` H.264 flyby & side-by-side A/B video renderer consuming exact `nerfview` Metric ENU JSON trajectories.

### Frozen Deliverables & Handoff Paths (Relative to Repo Symlinks)
- **Live Photorealistic `.ply` Champion**: `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` (`464 MiB`, `2,060,270` Hilbert-ordered splats, `596.2 FPS` `fVDB`).
- **Immutable Backups**: `gsplat_3dgs/backups/f0_phase_c_plus_baseline/` (`2.33 GiB`) & `gsplat_3dgs/backups/f3_visual_polished/` (`1.07 GiB`).
- **Isaac Lab-Arena Handoff Bundle**: `gsplat_3dgs/handoff/straus_memorial_isaaclab_arena_v1/` (also symlinked at `results/dji_0492_phase_f_arena`, `22` files, `1,133.05 MiB`, SHA-256 verified) containing `HANDOFF_BRIEF.md`, Arena USDs, `cameras_flyby_rig.usdc`, `physics/esdf_reward.py`, `physics/microduck_spawns_enu.json`, `physics/straus_esdf_5cm.npz`, `camera_paths/`, and `videos/`.
- **Phase Plans**: [`Nvidia_GTC-DC-2026_plan.md`](../plans/Nvidia_GTC-DC-2026_plan.md) | [`Phase C`](../plans/Nvidia_GTC-DC-2026_phase_c_geoint_plan.md) | [`Phase D`](../plans/Nvidia_GTC-DC-2026_phase_d_validation_chronology_and_mesh_plan.md) | [`Phase E`](../plans/Nvidia_GTC-DC-2026_phase_e_simready_openusd_plan.md) | [`Phase F`](../plans/Nvidia_GTC-DC-2026_phase_f_flyby_and_isaaclab_arena_microduck_plan.md).

---

## 9. Part II Addendum: Isaac Lab-Arena Microduck Simulation, Policy Execution & Final Video (`isaaclab-arena-private`)

<!-- ISAACLAB-ARENA-PRIVATE ADDENDUM START -->
> **Instructions for the `isaaclab-arena-private` Agent**:
> Please append/replace the placeholder subsections below with your verified engineering report from `isaaclab-arena-private` (do not alter Sections 1–8 above). Follow `gsplat`'s repository link invariant: **never hardcode absolute container or host paths or `file`-scheme URIs inside this Markdown file** — refer to `isaaclab-arena-private` files via clean repo-relative notation (e.g., `` `isaaclab-arena-private/isaaclab_arena/...` ``) and embed any new audit images copied into `../plans/media/` via relative Markdown links (`../plans/media/<image>.jpg`).

### 9.1 Scene Onboarding & 3DGS Rendering Path in Isaac Sim / Isaac Lab-Arena
- *Pending merge from `isaaclab-arena-private`*: Native `UsdVol.ParticleField3DGaussianSplat` vs. `omni.rtx.spg` NuRec `.usdz` path taken, `object_min_z` / `reset_nested_physics` configuration, `StrausMemorialBackground` registration, and physics-only vs. visual stage behavior.

### 9.2 Microduck Embodiment Onboarding, Bipedal Physics & RL Locomotion Policy
- *Pending merge from `isaaclab-arena-private`*: Pollen Robotics / Open Duck Mini URDF/MJCF → USD conversion, joint/actuator/foot-contact tuning on the `0.0000 mm` planarized granite apron collider, flat-ground RL training (`microduck_flat_rl_environment.py`) and zero-shot / fine-tuned transfer onto the Oscar Straus Memorial (`straus_microduck_environment.py`), plus `StrausESDFReward` integration.

### 9.3 Multi-Microduck Flock Choreography, Camera Flyby Rig & Final Video Production
- *Pending merge from `isaaclab-arena-private`*: Multi-duck spawn layout (`microduck_spawns_enu.json`), integration with `cameras_flyby_rig.usdc` / `load_isaac_camera_path.py`, RTX rendering settings, frame rate / simulation step metrics, and final delivered Microduck showcase video specifications.

### 9.4 Arena-Side Lessons Learned & Handoff Contract Feedback (For Future Projects)
- *Pending merge from `isaaclab-arena-private`*: Concrete friction points, Isaac Sim / Isaac Lab-Arena gotchas encountered during onboarding, and recommended additions/changes to future `gsplat` → `isaaclab-arena-private` handoff bundles (Stage 7 of the blueprint).
<!-- ISAACLAB-ARENA-PRIVATE ADDENDUM END -->
