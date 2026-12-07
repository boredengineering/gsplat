# Active Plans

| Plan | Description | Status |
| :--- | :--- | :--- |
| [`blackwell-benchmark-and-media-3dgs-plan.md`](blackwell-benchmark-and-media-3dgs-plan.md) | Blackwell (`sm_120`) Mip-NeRF 360 (`garden`) benchmark baseline followed by `media_3dgs` DJI footage SfM + 3DGS pipeline. | Phase 1 Verified (Phase 2 Ready) |
| [`Nvidia_GTC-DC-2026_plan.md`](Nvidia_GTC-DC-2026_plan.md) | 5-stage `gsplat` 3DGS pipeline on GPU1 (RTX 5090) for the **NVIDIA GTC DC 2026** sign (`media_3dgs/DJI_20261203140438_0492_D.MP4`) + audited v2+ roadmap (SAM 2.1 distractor masking, `Difix3D+` world-model repair, DC GEOINT/LiDAR fusion, `2DGS`/`GaussianWrapping`). | Phases A, B, C & D.1 Complete; Phase D.2 Host Pack Ready |
| [`Nvidia_GTC-DC-2026_phase_c_geoint_plan.md`](Nvidia_GTC-DC-2026_phase_c_geoint_plan.md) | Visually validated, staged-ablation Phase C GEOINT Master Plan for the Oscar Straus Memorial (`38.8938362° N, -77.0316168° E`): direct clickable validation links, shadow-free/car-free multi-epoch DC 8 cm ortho (`2019/2021/2023`), 2024 QL1 LiDAR (`2016.las` + `2015.las`), `MoGe v1`+`DA-V2` priors, native `gsplat` `camera_model="ortho"`, and Metric ENU / OpenUSD / 3D Tiles export. | Complete, Verified & Delivered (`28.14 dB`, `76.94 dB` ENU Identity) |
| [`Nvidia_GTC-DC-2026_phase_d_validation_chronology_and_mesh_plan.md`](Nvidia_GTC-DC-2026_phase_d_validation_chronology_and_mesh_plan.md) | Validation-first Next Steps & Phase D Master Plan: Stage 0 full-stack validation & live `viser` spot-audit, Stage 1 5-epoch LiDAR (`2015–2024`) + 6-epoch ortho (`2015–2025`) chronological static-truth diffing, Phase D.1 2DGS gap fixes (14 audited bugs `G1–G11`/`V1–V3`) + decoupled Open3D TSDF meshing, Phase D.2 host-executed `GaussianWrapping` sibling container, and deferred visual-polish backlog. | Stage 0, Stage 1 & Phase D.1 Complete (`2.10M` Tris, `18.15 cm` Med vs 10yr Truth); Phase D.2 Host Pack Ready |

## Visual Reference Media

Visual validation proof sheets, orbit comparisons, and stage audit images referenced by active plans are stored in [`media/`](media/) and embedded via repo-relative Markdown links (`![...](media/...)`).
