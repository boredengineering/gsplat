# Active Plans

| Plan | Description | Status |
| :--- | :--- | :--- |
| [`blackwell-benchmark-and-media-3dgs-plan.md`](blackwell-benchmark-and-media-3dgs-plan.md) | Blackwell (`sm_120`) Mip-NeRF 360 (`garden`) benchmark baseline followed by `media_3dgs` DJI footage SfM + 3DGS pipeline. | Phase 1 Verified (Phase 2 Ready) |
| [`Nvidia_GTC-DC-2026_plan.md`](Nvidia_GTC-DC-2026_plan.md) | 5-stage `gsplat` 3DGS pipeline on GPU1 (RTX 5090) for the **NVIDIA GTC DC 2026** sign (`media_3dgs/DJI_20261203140438_0492_D.MP4`) + audited v2+ roadmap (SAM 2.1 distractor masking, `Difix3D+` world-model repair, DC GEOINT/LiDAR fusion, `2DGS`/`GaussianWrapping`). | Phases A, B & C Complete & Delivered; Phase D Ready |
| [`Nvidia_GTC-DC-2026_phase_c_geoint_plan.md`](Nvidia_GTC-DC-2026_phase_c_geoint_plan.md) | Visually validated, staged-ablation Phase C GEOINT Master Plan for the Oscar Straus Memorial (`38.8938362° N, -77.0316168° E`): direct clickable validation links, shadow-free/car-free multi-epoch DC 8 cm ortho (`2019/2021/2023`), 2024 QL1 LiDAR (`2016.las` + `2015.las`), `MoGe v1`+`DA-V2` priors, native `gsplat` `camera_model="ortho"`, and Metric ENU / OpenUSD / 3D Tiles export. | Complete, Verified & Delivered (`28.14 dB`, `76.94 dB` ENU Identity) |

## Visual Reference Media

Visual validation proof sheets, orbit comparisons, and stage audit images referenced by active plans are stored in [`media/`](media/) and embedded via repo-relative Markdown links (`![...](media/...)`).
