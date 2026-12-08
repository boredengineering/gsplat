# Visualizing 3D Gaussian Splats & Hybrid SimReady Scenes (`gsplat`)

This guide is the up-to-date reference for inspecting 3DGS, 2DGS, 3DGUT, and Hybrid SimReady OpenUSD/PhysX scenes in this repository using browser-based **`viser`** viewers, headless `1080p60` flyby rendering, TensorBoard, and external viewers.

## Primary Viewer & Renderer Files

| Script | Purpose | Best For |
| :--- | :--- | :--- |
| [`examples/simready_viewer.py`](../../../examples/simready_viewer.py) | Hybrid Metric-ENU (`+Z` up) 3DGS + toggleable `5 cm` ESDF contours + PhysX collider wireframe + opt-in PBR `.glb` (`far_plane=500.0`, `rasterize_mode="antialiased"`, `background=False`). | **Primary recommended viewer** for Phase C / C+ / E / F.2 Metric ENU `.ply` scenes and robotics overlays. |
| [`examples/simple_viewer.py`](../../../examples/simple_viewer.py) | Standard interactive `viser` viewer for `.pt` checkpoints and `.ply` splats (`far_plane=100.0` default). | Normalized COLMAP scenes (`garden`, `v1`–`Phase B`, `c3b_aerial_geoint.ply`) and `.pt` checkpoints. |
| [`examples/simple_viewer_2dgs.py`](../../../examples/simple_viewer_2dgs.py) | Interactive 2DGS surfel `.pt` checkpoint viewer with `rgb`, `depth`, `normal`, and `alpha` modes. | Phase D.1 2DGS surfel checkpoints (`ckpt_29999.pt`). |
| [`examples/simple_viewer_3dgut.py`](../../../examples/simple_viewer_3dgut.py) | 3DGUT viewer (`with_ut=True, with_eval3d=True`) for fisheye / non-pinhole evaluation. | 3DGUT fisheye and unscented-transform inspection. |
| [`examples/render_flyby_video.py`](../../../examples/render_flyby_video.py) | Headless GPU `1080p60` H.264 flyby & side-by-side before/after A/B `.mp4` renderer from `nerfview` camera paths. | Rendering polished showcase videos and `F.0` vs. `F.2` comparisons. |
| [`examples/gsplat_viewer.py`](../../../examples/gsplat_viewer.py) & [`examples/gsplat_viewer_2dgs.py`](../../../examples/gsplat_viewer_2dgs.py) | Shared `viser` / `nerfview` GUI controls (`rgb`, `depth`, `normal`, `alpha`, SH degree, camera paths). | Imported by the viewers above. |
| [`.devcontainer/devcontainer.json`](../../../.devcontainer/devcontainer.json) | Host-network port policy (`--network=host`) & default headless GPU 1 (`RTX 5090`). | Port binding (`:8080`, `:8081`, `:6006`; avoid `:5555` and `:8000`). |

---

## 1. Hybrid SimReady Metric-ENU Viewer (`simready_viewer.py`, Recommended)

Because the Tier 1 devcontainer runs with `--network=host`, `viser` binds directly on the host network namespace — no IDE port forwarding is needed. Open **`http://localhost:8080`** once started.

### Quick Start (Latest Phase F.2 Polished Champion)

[`examples/simready_viewer.py`](../../../examples/simready_viewer.py) defaults directly to the F.2 polished Metric ENU `.ply` (`results/dji_0492_phase_c_plus/straus_gtc26_phase_c_plus_metric_enu.ply`) with `far_plane=500.0` (so the 175 m DC skyline and 360 m zenith sky cap never clip) and `rasterize_mode="antialiased"`:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
python examples/simready_viewer.py --port 8080
```

### Inspecting Robotics Overlays (ESDF, PhysX Collider & Microduck Apron)

All overlays start **hidden** so the scene opens in pure photorealistic 3DGS. Toggle them in the **`Hybrid SimReady Overlays`** sidebar folder:
- **Show 5cm Signed ESDF Contour** + **ESDF Slice Z (m)** slider (default `results/dji_0492_phase_e_simready/physics/straus_esdf_5cm.npz`)
- **Show Static PhysX Collider (50k Wireframe)** (default `results/dji_0492_phase_e_simready/physics/straus_collision_mesh.ply`)
- **Show Parked E.2 PBR Mesh (Opt-In)** (default `results/dji_0492_phase_e_simready/straus_memorial_pbr_viser_preview.glb`)

To inspect the **Phase F.4 smoothed `0.0000 mm` Microduck planar walking apron collider** alongside the F.2 polished splats:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
python examples/simready_viewer.py \
  --ply results/dji_0492_phase_c_plus/f2_polish/straus_gtc26_phase_f2_metric_enu.ply \
  --collider results/dji_0492_phase_f_arena/physics/straus_microduck_collision_mesh.ply \
  --port 8080
```

### Loading Pre-Authored `nerfview` Flyby Camera Paths

Inside the browser UI's **Render / Camera Path** panel, load any of the Metric ENU paths in `results/dji_0492_phase_c_plus/camera_paths/`:
- `01_gtc26_hero_showcase.json`
- `02_straus_architectural_flyby.json`
- `03_microduck_ego_parade.json`

---

## 2. Standard 3DGS & 2DGS Viewers (`simple_viewer.py` & `simple_viewer_2dgs.py`)

### Option A: Load a 3DGS Checkpoint (`.pt`) or Normalized `.ply`

```bash
# Load a trained .pt checkpoint
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
python examples/simple_viewer.py \
  --ckpt results/bench_garden_default_30k/ckpts/ckpt_29999_rank0.pt \
  --output_dir results/bench_garden_default_30k \
  --port 8080

# Load a normalized 3DGS .ply
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
python examples/simple_viewer.py \
  --ply results/dji_0492_gpu1_30k/ply/point_cloud_29999.ply \
  --output_dir results/dji_0492_gpu1_30k \
  --port 8080
```

> **Metric ENU Clipping Note**: `simple_viewer.py` defaults to `far_plane=100.0`. If you open a Metric ENU `.ply` in `simple_viewer.py`, raise **Far Plane** to `500` in the GUI (or use `simready_viewer.py`, which sets `500.0` automatically).

### Option B: Load a Phase D.1 2DGS Surfel Checkpoint (`.pt`)

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
python examples/simple_viewer_2dgs.py \
  --ckpt results/dji_0492_phase_d1_2dgs_30k/ckpts/ckpt_29999.pt \
  --output_dir results/dji_0492_phase_d1_2dgs_30k \
  --port 8080
```

Supports live switching between `rgb`, `depth`, `normal` (surfel surface normals), and `alpha`.

### Useful Viewer Flags & Browser Controls

| Flag | Purpose |
| :--- | :--- |
| `--ply <path>` / `--ckpt <path>` | Input `.ply` splat or `.pt` checkpoint. |
| `--port 8080` | HTTP port for `viser` (avoid `:5555` and `:8000`). |
| `--output_dir <dir>` | Directory where screenshots and exported trajectories are saved. |
| `--collider <path>` / `--esdf <path>` / `--glb <path>` | (`simready_viewer.py` only) Override PhysX wireframe, 5 cm ESDF `.npz`, or PBR `.glb` overlay. |
| `--use_gaussian_render_inference_scene` | (`simple_viewer.py` only) Fast non-differentiable inference rasterizer (`rgb` mode only). |
| `--with_ut --with_eval3d` | (`simple_viewer.py` / `simple_viewer_3dgut.py`) 3DGUT unscented transform + 3D eval. |

- **Navigation**: Left-drag to orbit, right-drag / middle-drag to pan, scroll to zoom, **WASD** to fly.
- **Render Modes**: Switch between `rgb`, `depth(accumulated)`, `depth(expected)`, `normal` (2DGS), and `alpha` with selectable colormaps (`turbo`, `viridis`, `magma`, `inferno`, `cividis`, `gray`).
- **Live Visualization During Training**: Omit `--disable_viewer` when invoking [`examples/simple_trainer.py`](../../../examples/simple_trainer.py) (`--port 8080`).

---

## 3. Viewing Progress Across Milestones & Side-by-Side Comparison

Every GTC DC 2026 reconstruction milestone is preserved on fast storage so you can inspect the full progression from unmasked v1 through Phase F.2:

| Milestone | File Path | Size | Coord Space | Recommended Viewer |
| :--- | :--- | :---: | :---: | :--- |
| **1. v1 Baseline (30k unmasked)** | `results/dji_0492_gpu1_30k/ply/point_cloud_29999.ply` | `213 MB` | Normalized | `simple_viewer.py --ply` |
| **2. v2 Mask R-CNN (40k)** | `results/dji_0492_gpu1_v2_masked_40k/ply/point_cloud_39999.ply` | `390 MB` | Normalized | `simple_viewer.py --ply` |
| **3. v2.1-HD SAM 2.1 (40k)** | `results/dji_0492_gpu0_v21_sam2_hd_40k/ply/point_cloud_39999.ply` | `620 MB` | Normalized | `simple_viewer.py --ply` |
| **4. A.5 Dense 374f (45k clean)** | `results/dji_0492_gpu1_showcase_45k/ply/point_cloud_44999_clean.ply` | `412 MB` | Normalized | `simple_viewer.py --ply` |
| **5. Phase B Difix3D+ (R2 clean)** | `results/dji_0492_phase_b_difix/round2/distilled_r2_clean.ply` | `428 MB` | Normalized | `simple_viewer.py --ply` |
| **6. Phase C GEOINT (Normalized)** | `results/dji_0492_phase_c_geoint/c3b_aerial_geoint.ply` | `448 MB` | Normalized | `simple_viewer.py --ply` |
| **7. Phase C GEOINT (Metric ENU)** | `results/dji_0492_phase_c_geoint/export/straus_gtc26_metric_enu.ply` | `448 MB` | **Metric ENU** | `simready_viewer.py --ply` |
| **8. Phase D.1 2DGS Surfels** | `results/dji_0492_phase_d1_2dgs_30k/ckpts/ckpt_29999.pt` (`ply/point_cloud_29999.ply`) | `327 MB` | Normalized | `simple_viewer_2dgs.py --ckpt` |
| **9. Phase C+ / F.0 Baseline** | `gsplat_3dgs/backups/f0_phase_c_plus_baseline/straus_gtc26_phase_c_plus_metric_enu.ply` | `464 MB` | **Metric ENU** | `simready_viewer.py --ply` |
| **10. Phase F.2 Visual Polish** | `results/dji_0492_phase_c_plus/f2_polish/straus_gtc26_phase_f2_metric_enu.ply` | `464 MB` | **Metric ENU** | `simready_viewer.py` *(default)* |

### Live Side-by-Side Comparison (`:8080` vs. `:8081`)

Each viewer uses ~1.5–2.5 GB VRAM on the 32 GB RTX 5090, so you can launch two milestones simultaneously on adjacent ports and compare them live in two browser tabs:

```bash
# Terminal 1 — Before (e.g., Phase C+ F.0 Baseline) -> http://localhost:8080
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
python examples/simready_viewer.py \
  --ply gsplat_3dgs/backups/f0_phase_c_plus_baseline/straus_gtc26_phase_c_plus_metric_enu.ply \
  --port 8080

# Terminal 2 — After (Phase F.2 Visual Polish) -> http://localhost:8081
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
python examples/simready_viewer.py \
  --ply results/dji_0492_phase_c_plus/f2_polish/straus_gtc26_phase_f2_metric_enu.ply \
  --port 8081
```

---

## 4. Headless `1080p60` Flyby & A/B Video Rendering (`render_flyby_video.py`)

Use [`examples/render_flyby_video.py`](../../../examples/render_flyby_video.py) to render smooth `1080p60` H.264 flybys or side-by-side left/right A/B comparisons from any `nerfview` camera path:

```bash
# Single flyby render
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
python examples/render_flyby_video.py \
  --ply results/dji_0492_phase_c_plus/f2_polish/straus_gtc26_phase_f2_metric_enu.ply \
  --camera_path results/dji_0492_phase_c_plus/camera_paths/01_gtc26_hero_showcase.json \
  --output results/dji_0492_phase_c_plus/videos/polished_f2/custom_flyby.mp4

# Side-by-side Before vs. After A/B comparison video
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
python examples/render_flyby_video.py \
  --ply gsplat_3dgs/backups/f0_phase_c_plus_baseline/straus_gtc26_phase_c_plus_metric_enu.ply \
  --compare_ply results/dji_0492_phase_c_plus/f2_polish/straus_gtc26_phase_f2_metric_enu.ply \
  --left_label "BEFORE (F.0 Baseline)" \
  --right_label "AFTER (F.2 Polished)" \
  --camera_path results/dji_0492_phase_c_plus/camera_paths/02_straus_architectural_flyby.json \
  --output results/dji_0492_phase_c_plus/videos/polished_f2/ab_compare.mp4
```

Pre-rendered Phase F.2 videos already on disk under `results/dji_0492_phase_c_plus/videos/polished_f2/`:
- `01_gtc26_hero_showcase_f2.mp4`, `02_straus_architectural_flyby_f2.mp4`, `03_microduck_ego_parade_f2.mp4`, `ab_f0_vs_f2_flyby_compare.mp4`.

---

## 5. External 3DGS & OpenUSD Viewers (`.ply` / `.usdc`)

- **3DGS `.ply` viewers**: Exported `.ply` files (including `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` and `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs_phase_c_metric_enu.ply`) open directly in **SuperSplat**, **SIBR**, **PostShot**, or Blender 3DGS add-ons.
- **OpenUSD / Omniverse RTX (`ovrtx`) / Isaac Sim (Host)**: Open the layered SimReady stages on the host workstation via `gsplat_3dgs/tools/simready/host_launch_isaac_sim_audit.sh`:
  - Phase E PBR + Far-Field stage: `results/dji_0492_phase_e_simready/usd/straus_memorial_simready.usdc`
  - Phase C+ Hybrid 3DGS + PhysX stage: `results/dji_0492_phase_c_plus/usd/straus_memorial_hybrid_3dgs_physx.usdc`
  - Phase F.4 Isaac Lab-Arena Microduck stage (zero duplicate `PhysicsScene`): `results/dji_0492_phase_f_arena/usd/straus_memorial_arena_scene.usdc`

---

## 6. Training Curves & Eval Snapshots (TensorBoard)

Inspect loss curves, PSNR/SSIM/LPIPS progression, and Gaussian counts on `:6006`:

```bash
tensorboard --logdir results/dji_0492_gpu1_showcase_45k/tb --port 6006 --bind_all
```

Then open **`http://localhost:6006`**. Point `--logdir results/` to compare multiple runs side by side.

---

## 7. Quick Troubleshooting

- **Port already in use**: Check listeners with `ss -tlnp | grep -E ':808|:6006'` or pick an alternate free port (`--port 8081`, `--port 8082`; never use `:5555` or `:8000`).
- **Skyline or overhead sky clipped**: Ensure you use [`examples/simready_viewer.py`](../../../examples/simready_viewer.py) (sets `far_plane=500.0` automatically) or raise **Far Plane** to `500` in the `viser` GUI.
- **Choosing a Blackwell GPU**: The devcontainer defaults to `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=1` (headless RTX 5090, 32 GB, keeping host desktop UI on GPU 0 smooth). Override with `CUDA_VISIBLE_DEVICES=0` when you need the RTX PRO 6000 Blackwell (96 GB) or parallel runs.
- **Viewing over SSH**: Forward the host port from your client machine (`ssh -L 8080:localhost:8080 <user>@<host>`), then browse to `http://localhost:8080`.
