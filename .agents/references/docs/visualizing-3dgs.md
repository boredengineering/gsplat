# Visualizing 3D Gaussian Splats (`gsplat`)

This guide covers how to inspect trained 3DGS scenes in this repository, starting with the recommended live browser-based **`viser`** viewer.

## Primary Reference Files

- [`examples/simple_viewer.py`](../../../examples/simple_viewer.py) — Standalone interactive `viser` viewer for `.pt` checkpoints and `.ply` splats.
- [`examples/gsplat_viewer.py`](../../../examples/gsplat_viewer.py) — Viewer GUI controls (`rgb`, `depth`, `alpha`, SH degree, camera model, colormaps).
- [`examples/simple_trainer.py`](../../../examples/simple_trainer.py) — Supports live training visualization (when `--disable_viewer` is omitted) and trajectory `.mp4` / `.ply` / TensorBoard outputs.
- [`.devcontainer/devcontainer.json`](../../../.devcontainer/devcontainer.json) — Host-network port policy (`--network=host`).

---

## 1. Live Interactive 3D Viewer (`viser`, Recommended)

Because the Tier 1 devcontainer runs with `--network=host`, the `viser` server binds directly on the host network namespace — no IDE port forwarding is needed. Open **`http://localhost:8080`** in your browser once the viewer starts.

### Option A: Load a Trained Checkpoint (`.pt`)

```bash
CUDA_VISIBLE_DEVICES=1 python examples/simple_viewer.py \
  --ckpt results/bench_garden_default_30k/ckpts/ckpt_29999_rank0.pt \
  --output_dir results/bench_garden_default_30k \
  --port 8080
```

### Option B: Load an Exported PLY Splat (`.ply`)

```bash
CUDA_VISIBLE_DEVICES=1 python examples/simple_viewer.py \
  --ply results/bench_garden_default_30k/ply/point_cloud_29999.ply \
  --output_dir results/bench_garden_default_30k \
  --port 8080
```

### Useful Viewer Flags

| Flag | Purpose |
| :--- | :--- |
| `--port 8080` | HTTP port for `viser` (default `8080`; avoid `:5555` and `:8000`). |
| `--output_dir <dir>` | Directory where screenshots and custom rendered trajectories are saved. |
| `--use_gaussian_render_inference_scene` | Uses the fast non-differentiable inference rasterizer (`rgb` mode only). |
| `--with_ut --with_eval3d` | Enables 3DGUT unscented transform + 3D evaluation when viewing 3DGUT scenes. |
| `--scene_grid <odd int>` | Tiles the scene into an `N×N` stress-test grid (default `1`). |

### Key Controls in the Browser UI (`gsplat viewer`)

- **Navigation**: Left-drag to orbit, right-drag / middle-drag to pan, scroll to zoom, WASD to fly.
- **Render Modes**: Switch between `rgb`, `depth(accumulated)`, `depth(expected)`, and `alpha` (with selectable colormaps: `turbo`, `viridis`, `magma`, `inferno`, `cividis`, `gray`).
- **Splat Controls**: Adjust `Max SH` degree (`0–5`), `Near/Far` planes, `radius_clip`, `eps2d`, `rasterize_mode` (`classic` vs. `antialiased`), `camera_model`, and background color.
- **Live Stats**: Displays `Total` and `Rendered` Gaussian counts in real time.
- **Camera Path Export**: Keyframe custom flythrough trajectories directly in the UI and render them into `--output_dir`.

### Live Visualization During Training

To watch a scene converge live while training, omit `--disable_viewer` when invoking [`examples/simple_trainer.py`](../../../examples/simple_trainer.py):

```bash
CUDA_VISIBLE_DEVICES=1 python examples/simple_trainer.py default \
  --data_dir data/360_v2/garden \
  --data_factor 4 \
  --result_dir results/garden_live \
  --cache_images \
  --port 8080
```

---

## 2. Pre-Rendered Flythrough Videos (`.mp4`)

During evaluation steps, [`examples/simple_trainer.py`](../../../examples/simple_trainer.py) automatically renders side-by-side RGB + depth flythrough videos (unless `--disable_video` is passed):

- Output path: `results/<run_name>/videos/traj_<step>.mp4`
- Example: `results/bench_garden_default_30k/videos/traj_29999.mp4`
- Control the camera path during training/eval with `--render_traj_path` (`interp`, `ellipse`, `spiral`, or `raw`).

---

## 3. External 3DGS Viewers (`.ply`)

To export standard 3DGS `.ply` point clouds during training, pass `--save_ply` and `--ply_steps <step>`:

- Output path: `results/<run_name>/ply/point_cloud_<step>.ply`
- Example: `results/bench_garden_default_30k/ply/point_cloud_29999.ply`

Exported `.ply` files can be opened directly in external tools such as **SuperSplat**, **SIBR**, **PostShot**, or Blender 3DGS add-ons. Because `results/` is symlinked to the fast NVMe storage directory (`gsplat_3dgs/results`), large `.ply` files stay off the root filesystem.

---

## 4. Training Curves & Eval Snapshots (TensorBoard)

Inspect loss curves, PSNR/SSIM/LPIPS progression, and Gaussian counts with TensorBoard on `:6006`:

```bash
tensorboard --logdir results/bench_garden_default_30k/tb --port 6006 --bind_all
```

Then open **`http://localhost:6006`**. To compare multiple runs side by side, point `--logdir` at `results/`.

---

## 5. Quick Troubleshooting

- **Port already in use**: Check active listeners with `ss -tlnp | grep -E ':8080|:6006'` or pick an alternate free port (e.g., `--port 8081`; avoid `:5555` and `:8000`).
- **Choosing a specific Blackwell GPU**: The devcontainer defaults to `CUDA_VISIBLE_DEVICES=1` (headless RTX 5090, 32 GB, keeping the host desktop UI on GPU 0 smooth). Override with `CUDA_VISIBLE_DEVICES=0` when you need the RTX PRO 6000 Blackwell (96 GB) or want to run a second job in parallel.
- **Viewing from another machine over SSH**: Forward the host port from your client machine:
  ```bash
  ssh -L 8080:localhost:8080 <user>@<host>
  ```
  Then browse to `http://localhost:8080` locally.
