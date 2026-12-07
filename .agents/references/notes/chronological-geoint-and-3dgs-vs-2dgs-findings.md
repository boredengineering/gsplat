# Research Findings: Chronological Multi-Epoch GEOINT (Change Over Time) & 3DGS vs. 2DGS Trade-Offs

- **Case Study**: NVIDIA GTC DC 2026 Sign at Oscar Straus Memorial (`38.8938362° N, -77.0316168° E`, Washington, DC)
- **Related Plans & Reports**:
  - [`Nvidia_GTC-DC-2026-3dgs-report.md`](Nvidia_GTC-DC-2026-3dgs-report.md)
  - [`../plans/Nvidia_GTC-DC-2026_phase_c_geoint_plan.md`](../plans/Nvidia_GTC-DC-2026_phase_c_geoint_plan.md)
  - [`../plans/Nvidia_GTC-DC-2026_phase_d_validation_chronology_and_mesh_plan.md`](../plans/Nvidia_GTC-DC-2026_phase_d_validation_chronology_and_mesh_plan.md)

---

## 1. Core Empirical Finding: Change Over Time Is the Highest-Leverage Signal

Across Phases A–D on the Oscar Straus Memorial reconstruction, **temporal change analysis across multiple historical epochs (2015–2026)** proved more valuable than any single-epoch sensor, heuristic filter, or isolated neural prior.

### Why Single-Date Data Fails
A single-epoch capture (whether handheld video, a single LiDAR flight, or the newest orthophoto) cannot cleanly separate three fundamentally different physical classes:
1. **Class A — Permanent Static Architecture**: Stone plaza, granite fountain rings, bronze statues/pedestals, roadways, Ronald Reagan Building masonry.
2. **Class B — Verified Current-Epoch Installations**: New temporary or semi-permanent structures intentionally present in the target capture (e.g., the December 2026 `GTC26` green acrylic sculpture & plinth).
3. **Class C — Ephemeral / Unwanted Clutter**: Pedestrians, parked and moving traffic, temporary construction barriers, cast shadows, and near-field sky-card floaters.

Single-date filtering fails in both directions:
- **Newer is not automatically cleaner**: Live visual inspection of DC's newest `Ortho_2025` revealed deep cast building shadows across the plaza and active curb construction along 14th St NW, making it worse than combining older shadow-free epochs (`Ortho_2023 + Ortho_2019`) with a 3-epoch (`2019/2021/2023`) pixel-wise temporal median over `Planimetrics_2023` road polygons (which removed 100% of roadway vehicles without generative hallucination).
- **Blind spatial/height pruning destroys real content**: Hard-pruning splats above a single-epoch `2024 DSM + 1.8 m` (or `+5.0 m`) deleted real lampposts, banners, and sky backdrop, causing a **`-0.94 to -1.09 dB` Real-32 Masked PSNR regression** (`c3b_sky_pruned_ablation_rejected.ply`).

![Multi-Year DC Orthophoto Comparison (2019–2025)](../plans/media/ortho_multiyear_compare.jpg)

### What Multi-Epoch Chronological Consensus Unlocked
Fusing **5 independent DC OCTO LiDAR epochs (`2015, 2018, 2020, 2022, 2024`, tiles `2015 + 2016`)** and retaining only 3D voxels occupied in **`>= 4/5` epochs** produced **`212,654` pure permanent architectural points** (`straus_permanent_static_10yr_enu.npz`) completely free of pedestrians, cars, tents, and temporary signage.

This 10-year static baseline delivered three concrete engineering breakthroughs:
1. **Non-Circular Objective Geometric Truth**: Instead of judging geometric quality against noisy monocular depths or single-frame SfM points, every 3DGS model and 2DGS/TSDF mesh can be scored in centimeters directly against 10-year invariant architecture:
   - **Phase C Dec 2026 3DGS**: **`92.91%` completeness within `<= 50 cm`** (`13.07 cm` median distance from 10-year architecture to 3DGS).
   - **Phase D.1 2.5 cm Metric ENU TSDF Mesh**: **`18.15 cm` median** (`11.66 cm` p25) mesh-to-10yr-truth and **`9.94 cm` median** 10yr-truth-to-mesh in the 14 m hero plaza.
2. **Exact 3-Class Temporal Decomposition (`1,444,238` core splats inside `r <= 65 m`)**:
   - **Class A (Permanent Match)**: `50.41%` — lock and preserve.
   - **Class B (Verified 2026 Install — `GTC26` 3D DBSCAN bbox, `18,541` 3DGS splats / `67,256` TSDF vertices)**: `5.93%` — explicitly protected from historical LiDAR erosion.
   - **Class C (Unmatched / Ephemeral / Sky & Traffic)**: `43.66%` — precisely isolates the logged Stage 0 visual defects (`D1` elevated sky plume, `D2` 14th St traffic streaks, `D3` grazing paver smear) for surgical cleanup without touching Class A or B.
3. **Zero-Hallucination Static Context Fill**: Using multi-epoch car-free/shadow-free orthophotos + 2024 QL1 LiDAR + native `gsplat` `camera_model="ortho"` supervision filled unobserved rooftops and 14th St NW (`93,648` aerial context splats; ortho DSM MAE dropped `-45%` to `3.67 cm`) while improving ground-level Real-32 Masked PSNR by `+0.281 dB` over Phase B.

![Stage 1 10-Year Chronological Multi-Epoch Diff Audit](../plans/media/stage1_chronological_diff_audit.jpg)

---

## 2. Why Phase C (3DGS + GEOINT) Beat Vanilla Phase D.1 (2DGS) Visually — and Why Both Are Needed

### Direct Empirical Comparison

| Metric / Capability | Phase C (`c3b_aerial_geoint.ply` — 3DGS) | Phase D.1 (`ckpt_29999.pt` + TSDF — 2DGS) |
| :--- | :--- | :--- |
| **Primitive Geometry** | Volumetric 3D ellipsoids (`antialiased` EWA) | Planar 2D surfels (`normal_loss` + `dist_loss`) |
| **Training Supervision** | 45k dense 3DGS + `Difix3D+` (96 views) + `MoGe v1` + `DA-V2` + `2024 LiDAR` + clean multi-epoch `8 cm` ortho (`camera_model="ortho"`) | 30k from scratch on 327 raw handheld ground frames only (zero `Difix3D+`, zero GEOINT priors) |
| **Evaluation Protocol** | 100%-view showcase scored on `Real-32` subset | Strict held-out `test_every=8` (`47` unseen real frames) |
| **Masked PSNR / SSIM** | **`28.139 dB` / `0.8893`** | `25.720 dB` / `0.8295` (`LPIPS = 0.262`) |
| **Primitives / Mesh Size** | `1,987,582` 3D GS (`447.34 MiB`) | `1,448,751` 2D surfels (`327 MB`) → **`2,103,032` tris** (`86.5 MB` `.ply`/`.obj`) |
| **Render Speed / Peak VRAM** | **`245.1 FPS`** (`1893×1065`), `1.26 GB` | `~174 FPS` (`0.0057 s/img`), `2.75 GB` train |
| **Accuracy vs. 10-Yr Static Truth** | `92.91%` completeness (`<= 50 cm`), `13.07 cm` median | Hero 14 m TSDF: **`18.15 cm` median** (`9.94 cm` truth→mesh) |
| **Best Role** | **Photorealistic visual hero, flythroughs, full-block viewer / Omniverse / CesiumJS** | **Watertight Metric ENU CAD/collision mesh, crisp normals, relighting & physics** |

### Four Root Causes of the Visual Gap
1. **Cumulative Priors vs. Ground-Only Scratch Run (Largest Impact)**: Phase C accumulated `Difix3D+` novel-view repair, `MoGe v1` + `DA-V2` priors, `2024 QL1 LiDAR` 3D supervision, `93,648` aerial context splats, multi-epoch clean ortho supervision, and `rasterize_mode="antialiased"`. Phase D.1 was deliberately trained from scratch on raw handheld frames alone to isolate and verify our 14+2 2DGS bug fixes and TSDF extraction stack without confounding variables.
2. **Intrinsic 3DGS vs. 2DGS Physics**: Volumetric 3D ellipsoids naturally represent thin winter tree branches, specular acrylic/granite highlights, atmospheric sky gradients, and grazing-angle stonework (typically `+0.8 to +1.5 dB` PSNR advantage outdoors). Planar 2DGS surfels + `normal_loss` + `dist_loss` deliberately collapse multi-layer fuzz into single-layer geometry — trading away some photorealism in exchange for razor-sharp normals and clean TSDF surfaces.
3. **Evaluation Split Difference (`~1.0 dB` of Headline Gap)**: Phase D.1 (`25.720 dB`) was scored on 47 completely unseen `test_every=8` frames, whereas Phase C (`28.139 dB`) is a 100%-view showcase build tracked on `Real-32` for non-regression.
4. **Complementary Outputs**: Neither model replaces the other — Phase C 3DGS is the superior **visual digital twin**, while Phase D.1 2DGS produces sculptural normals and a clean `2.10M`-triangle Metric ENU mesh that volumetric 3DGS cannot directly extract.

| Phase D.1 2DGS Surfel Normals | Phase D.1 2.5 cm Metric ENU TSDF Mesh |
| :---: | :---: |
| ![Phase D.1 2DGS Normals](../plans/media/phase_d1_2dgs_normals_hero.jpg) | ![Phase D.1 Metric ENU TSDF Audit](../plans/media/phase_d1_2dgs_tsdf_audit.jpg) |

---

## 3. Reusable Playbook for Future Outdoor Sites

1. **Build the Chronological Static Baseline First**: Gather `>= 3–5` historical LiDAR epochs and `>= 3` orthophoto epochs, visually audit each epoch (rejecting shadowed/construction years even if newer), and compute a temporal consensus cloud (`Class A`) + car-free median orthophoto before running any optimization.
2. **Explicitly Protect Current-Epoch Installations (`Class B`)**: Isolate intentional new objects (via 3D DBSCAN / bounding boxes) before applying historical LiDAR supervision so multi-year priors never erode newly installed landmarks.
3. **Never Run Blind Global Pruning**: Only prune or replace verified `Class C` transient regions (moving traffic, near-field sky cards) and gate every edit against held-out Masked PSNR + visual spot-audit sheets.
4. **Ship Dual Complementary Assets (or Cross-Distill)**: Deliver **3DGS + Multi-Epoch GEOINT** for photorealistic real-time rendering (`viser` / Omniverse / CesiumJS) alongside **2DGS + `VoxelBlockGrid` TSDF** for watertight Metric ENU CAD/physics meshes — and when a higher-PSNR mesh is needed, feed the same Phase C multi-epoch GEOINT + `Difix3D+` supervision directly into 2DGS.
