# Phase F Plan: Visual Polish, Cinematic Flyby Video Pipeline & Isaac Lab-Arena Multi-Microduck Integration

- **Status**: **READY FOR EXECUTION** *(Builds directly on delivered Phase E.5 / Phase C+ `594.4 FPS` Hilbert-ordered 3DGS + `0`-error Hybrid OpenUSD `26.11` Stage)*
- **Parent Plan**: [`Nvidia_GTC-DC-2026_plan.md`](Nvidia_GTC-DC-2026_plan.md)
- **Phase E Plan**: [`Nvidia_GTC-DC-2026_phase_e_simready_openusd_plan.md`](Nvidia_GTC-DC-2026_phase_e_simready_openusd_plan.md)
- **Forensic PBR Post-Mortem**: [`../notes/phase-e-mesh-pbr-visual-postmortem.md`](../notes/phase-e-mesh-pbr-visual-postmortem.md)
- **Primary Visual & Physics Assets on Disk**:
  - **Visual Champion (Metric ENU, `+Z` up)**: `results/dji_0492_phase_c_plus/straus_gtc26_phase_c_plus_metric_enu.ply` (`2,061,173` Hilbert-ordered GS, `594.4 FPS` `fVDB` / `515.8 FPS` `gsplat` @ `1893×1065`, `28.035 dB` pure-static PSNR / `0.8971` SSIM, `56.01 cm` held-out LiDAR MAE, `80.42 dB` SH-rotation identity)
  - **Zero-Error Hybrid OpenUSD `26.11` Stage**: `results/dji_0492_phase_c_plus/usd/straus_memorial_hybrid_3dgs_physx.usdc` (`0` errors, `0` warnings, `0` notices across all 30 `pxr.UsdValidation` validators; pairs full Phase C+ 3DGS + `ClassB_GTC26` VariantSet with invisible `50k`-tri static PhysX collider `purpose="guide"`, zero `RigidBodyAPI`)
  - **Robotics Navigation & Volumetric Truth**: `results/dji_0492_phase_e_simready/physics/straus_esdf_5cm.npz` (true signed `5 cm` 3D ESDF, `6.34 cm` median accuracy), `results/dji_0492_phase_c_plus/straus_gpu_nanovdb_tsdf_15mm.nvdb` (`1.5 cm` GPU NanoVDB TSDF), `data/geoint/chronological/straus_permanent_static_10yr_enu.npz` (`212,654` 10-year static points)

---

## 1. Visual Review & Highest-ROI Scene Improvements (`Phase F.1`)

Our Phase E.5 (Phase C+) upgrade eliminated `D1` (bird's-eye white sky plume), `D2` (14th St NW parked black tour bus & moving traffic), `D3` (behind-fountain smear), and the stationary Frame 24 pedestrian while preserving `GTC26` and the curved Ronald Reagan Building at full sharpness. Before recording showcase flyby videos or spawning Microducks, four targeted improvements deliver the highest visual and physical payoff:

| Priority | Improvement | Why It Matters | Exact Technical Fix |
| :---: | :--- | :--- | :--- |
| **P0** | **Viewer `far_plane` (`100 m → 500 m`) & Antialiased Default** | [`examples/gsplat_viewer.py`](../../../examples/gsplat_viewer.py) defaults `far_plane = 100.0` and `rasterize_mode = "classic"`. In Metric ENU, distant DC buildings sit at `140–175 m` and our smooth SW overcast sky shell sits at `360 m` — `far_plane = 100` clips distant buildings/sky during live viewing and flyby renders! | Initialize `render_tab_state.far_plane = 500.0` and `render_tab_state.rasterize_mode = "antialiased"` in [`examples/simready_viewer.py`](../../../examples/simready_viewer.py) (and CLI flyby renderer) so distant DC skyline & sky never clip. |
| **P0** | **Microduck-Safe Planar Granite Apron PhysX Collider (`physics_microduck_colliders.usdc`)** | Microducks are `~25–35 cm` tall with small flat feet; `1–2 cm` Marching Cubes / quadric-decimation ripples in `straus_collision_mesh.ply` (`50k` tris) can catch a tiny foot during walking policies. | Replace the flat granite plaza walking apron triangles (`X ∈ [-11.5, +11.0], Y ∈ [-16.0, +16.0]`, outside fountain `r > 6.8 m`, outside `GTC26`, outside statue pedestals) with a **mathematically smooth planar/low-order quadric granite slab fitted to Stage 1 10-year static LiDAR** (`Z_enu ≈ -0.45 m`), while retaining exact 3D static triangle-mesh colliders for the `GTC26` plinth, 3-tier fountain, carved rim steps, statue pedestals, and `~15 cm` 14th St NW curb. |
| **P1** | **14th St Curb-Edge & High-Altitude Flyby Perimeter Polish** | In Zone 6 (`14th St NW`), a few faint dark residual car-shadow smudges remain along the eastern curb edge, and high-altitude crane shots (`Z > 22 m`) can expose sparse `r > 32 m` perimeter floaters. | Add a surgical GPU NanoVDB curb-edge shadow cleanup (`X ∈ [-13.5, -10.5]`, `0.06 m < z_above_road < 0.8 m`, protecting curbs/lamps/trees) + clean radial opacity taper beyond `r > 65 m` so elevated flyby orbits look spotless from every angle. |
| **P2 *(Optional)*** | **Close-Up Bronze Statue 3DGS Upgrade (*Justice* & *Reason*)** | If flyby trajectories include tight close-ups (`< 4 m`) on the North/South statues, handheld DJI frames only saw them at `~110 px`. | Sample dense bronze Gaussians directly from our Phase E.1B watertight `Hunyuan3D-2mv` meshes + `4K` delighted Highsmith textures (`W13 IoU = 0.854`, `W15 = 0.896`) onto both pedestals (`(-0.62, +14.82)` & `(-0.20, -16.33)`), keeping all other splats strictly frozen. |

---

## 2. Cinematic Flyby Camera & Video Rendering Plan (`Phase F.2`)

### 2.1 Live-Verified Built-In Viewer Capability (`nerfview.render_panel` in `examples/simready_viewer.py`)
Inspecting `/opt/venv`'s installed `nerfview/render_panel.py` (`1,407` lines) confirms that **`GsplatViewer` (already wired into [`examples/simready_viewer.py`](../../../examples/simready_viewer.py) and [`examples/simple_viewer.py`](../../../examples/simple_viewer.py)) natively supports interactive flyby camera-path authoring and MP4 video rendering out of the box**:
- **Interactive Spline Editor (`Render` tab on `:8080`)**: `Add Keyframe`, 3D draggable keyframe gizmos, `Tension` spline smoothness, `Loop`, `Transition Sec`, `FOV`, `Render Res`, `FPS`, `Preview Render`, `Play / Pause`.
- **JSON Camera Path Persistence**: `Load Camera Path` / `Save Camera Path` reads and writes `{output_dir}/camera_paths/*.json` (where each keyframe stores a flattened `4×4` **OpenGL camera-to-world matrix**, `fov` in degrees, `aspect`, `default_transition_sec`, and interpolated `camera_path` frames).
- **One-Click Browser MP4 Export**: Clicking `Render Video` renders every interpolated spline frame on `GPU1` and encodes `{output_dir}/videos/traj_<name>.mp4` via `imageio`.

### 2.2 Dual-Workflow Flyby Pipeline (Pre-Authored Viewer Paths + Ultra-Fast Headless 1080p60 / 4K60 Renderer)
To combine **interactive creative control** with **deterministic broadcast-quality output**:
1. **Pre-Author 3 Metric ENU Camera Paths (`results/dji_0492_phase_c_plus/camera_paths/*.json`)** in exact `nerfview` OpenGL `4×4` schema — loadable immediately via `Load Camera Path` in `examples/simready_viewer.py` (`:8080`) so you can inspect, drag any waypoint in 3D, or hit `Render Video`:
   - **`01_gtc26_hero_showcase.json`** (`24 s @ 60 fps = 1,440 frames`): Dramatic curb-level approach from 14th St NW (`[-16.5, -6.5, 2.2]`) → tight slow-pan across glossy green `GTC26` letters & carved `MEMORY OF OSCAR S. STRAUS` granite rim (`[-12.2, -2.5, 1.3] → [-11.5, +2.5, 1.4]`) → sweeping arc around the 3-tier fountain & Ronald Reagan Building entrance archway (`[-4.0, +8.0, 2.4] → [+7.0, +4.5, 2.6]`) → rising 35° crane pullback reveal (`[-24.0, -16.0, 14.0]`).
   - **`02_straus_architectural_flyby.json`** (`30 s @ 60 fps = 1,800 frames`): Full site showcase spanning car-free 14th St NW, North Statue (*Justice*), behind-fountain granite corridor, South Statue (*Reason*), curved Reagan Building facade, and elevated 45° bird's-eye arc (`Z = 22 m`, showcasing zero `D1` sky plume and zero `D2` traffic!).
   - **`03_microduck_ego_parade.json`** (`18 s @ 60 fps = 1,080 frames`): Eye-level **`Z = Z_gnd + 0.30 m`** (`Z_enu ≈ -0.15 m`) Microduck-height cruise around the granite walking apron & `GTC26` plinth, verifying exact robot ego-camera framing before Isaac Lab-Arena integration.
2. **Author Headless High-Bitrate GPU Flyby Renderer (`examples/render_flyby_video.py`)**:
   - Consumes **any** `nerfview` `camera_paths/*.json` (either our 3 pre-authored trajectories or any custom path you save from the `:8080` viewer!).
   - Evaluates smooth Catmull-Rom / centripetal cubic spline + SLERP camera orientations (`far_plane = 500.0`, `rasterize_mode = "antialiased"`, `sh_degree = 3`), optionally supporting **motion-safe anti-jitter easing** and **split-screen RGB + Expected Depth (`ED`) / `5 cm` ESDF diagnostic reel**.
   - Pipes raw RGB frames directly into `ffmpeg` (`libx264` CRF 16 `yuv420p` for universal playback, plus optional `4K 3840×2160 @ 60 fps`). On `GPU1` (RTX 5090 @ `515 FPS` 1080p), a full `24 s` `1080p60` (`1,440`-frame) cinematic flyby renders in **`~3–5 seconds`** (`~14 s` at `4K60`)!
   - **Mandatory Visual Gate**: Extract an 8-frame storyboard contact sheet (`media/phase_f_flyby_storyboard_audit.jpg`) from every rendered MP4 and visually inspect for clipping, sky seams, or horizon floaters before final delivery.

---

## 3. Isaac Lab-Arena + Multi-Microduck Integration Plan (`Phase F.3` — Host Workstation)

### 3.1 Critical Stage Choice: Clean Hybrid Phase C+ 3DGS + Microduck-Safe PhysX (NOT the Parked MVP PBR Mesh!)
- Do **not** load the parked Phase E.2 MVP PBR stage (`results/dji_0492_phase_e_simready/usd/straus_memorial_simready.usdc`) as the primary visual backdrop — our forensic audit ([`phase-e-mesh-pbr-visual-postmortem.md`](../notes/phase-e-mesh-pbr-visual-postmortem.md)) proved its `xatlas` confetti UVs degrade visual fidelity relative to 3DGS.
- Instead, build the Isaac Lab-Arena scene directly on our **clean Phase E.5 Hybrid 3DGS + Invisible PhysX architecture** (`results/dji_0492_phase_c_plus/usd/`), upgraded with the **Microduck-Safe Planar Granite Apron Collider** and **zero duplicate `PhysicsScene` prim**!

### 3.2 Solving All 4 Isaac Lab-Arena + Microduck Gotchas Cleanly

| # | Gotcha | Concrete Deliverable in This Repo (`results/dji_0492_phase_c_plus/` & `gsplat_3dgs/tools/isaaclab_arena/`) |
| :---: | :--- | :--- |
| **1** | **Duplicate `/World/PhysicsScene` Prim** | Author dedicated Arena root stage **`results/dji_0492_phase_c_plus/usd/straus_memorial_arena_scene.usdc`** sublayering `./sublayers/visual_phase_c_plus_3dgs.usdc` + `./sublayers/physics_microduck_colliders.usdc` with **NO `/World/PhysicsScene` prim** so Isaac Lab-Arena's PhysX / Newton `PhysicsScene` remains the sole authoritative solver. Validate with `pxr.UsdValidation` (`0` errors, `0` warnings). |
| **2** | **Isaac Sim 5.x (NuRec `.usdz`) vs. Isaac Sim 6.x (Native `ParticleField3DGaussianSplat`)** | - **Isaac Sim 6.x / OpenUSD `25.11+`**: Loads `straus_memorial_arena_scene.usdc` directly (native `UsdVol.ParticleField3DGaussianSplat`, full `2.06M` `sh_degree=3` Hilbert-ordered splats + `ClassB_GTC26` VariantSet).<br>- **Isaac Sim 5.x**: Include host conversion script `gsplat_3dgs/tools/isaaclab_arena/convert_phase_c_plus_to_nurec_usdz.sh` converting `straus_gtc26_phase_c_plus_metric_enu.ply` → `straus_phase_c_plus_nurec.usdz` (and matching `straus_memorial_arena_scene_5x.usdc` referencing the `.usdz` alongside `physics_microduck_colliders.usdc`).<br>- **Headless RL Training (`num_envs = 1024+`)**: Provide physics-only stage **`straus_memorial_arena_physics_only.usdc`** (loads ONLY `physics_microduck_colliders.usdc`, zero splat VRAM overhead!). |
| **3** | **Tiny Bipedal Microduck Foot Contact (`25–35 cm` tall) & ESDF Obstacle Rewards** | - Replace decimated `1–2 cm` paver ripples on the flat granite walking apron with an exact smooth planar slab fitted to 10-year static LiDAR (`Z_enu ≈ -0.45 m`) inside `physics_microduck_colliders.usdc`, keeping exact mesh colliders on `GTC26`, fountain steps, pedestals, and 14th St curb.<br>- Spawn Microducks at **`Z = Z_gnd(x, y) + 0.03 m`** on verified `+0.31 m to +0.40 m` ESDF-clear apron coordinates (Section 3.3 below).<br>- Provide GPU-vectorized **`esdf_reward.py`** loading `results/dji_0492_phase_e_simready/physics/straus_esdf_5cm.npz` onto CUDA for `O(1)` batched trilinear signed-distance obstacle/curb avoidance rewards across `1,024+` envs! |
| **4** | **Multi-Duck Parade Flock vs. Large-Scale Parallel RL Cloning** | Author ready-to-drop Isaac Lab-Arena Python modules under `gsplat_3dgs/tools/isaaclab_arena/`:<br>- `straus_memorial_background.py`: Arena `Background` / `Scene` asset registration with toggleable `mode ∈ {"isaac6_3dgs", "isaac5_nurec", "physics_only_rl"}` and `ClassB_GTC26` VariantSet.<br>- `microduck_plaza_flock_env.py`: Single-plaza multi-Microduck showcase (`microduck_0 .. microduck_7` parading in front of `GTC26` and orbiting the Oscar Straus fountain with collision-free waypoints).<br>- `microduck_rl_training_cfg.py`: High-throughput `num_envs = 1024` shared-collider headless walking/navigation RL config + ESDF reward hook + camera-eval visual switch. |

### 3.3 Live-Verified Metric ENU Multi-Microduck Spawn Table (`10-Yr LiDAR Ground + 5 cm Signed ESDF`)

Every spawn pose below was probed live against `straus_permanent_static_10yr_enu.npz` (`cls == 2`) and `straus_esdf_5cm.npz` (at Microduck torso height `Z_gnd + 0.35 m`):

| Robot ID | Plaza Location | Exact Metric ENU `(X, Y)` (m) | Ground `Z_gnd` (m) | Spawn `Z` (`+3 cm`) | `5 cm` ESDF Clearance | Initial Yaw (Facing) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`microduck_0`** | Front-West Apron Center (Hero `GTC26`) | `(-10.20, -0.80)` | `-0.446` | `-0.416` | **`+0.354 m`** | `0°` (East, facing `GTC26`) |
| **`microduck_1`** | Front-West Apron South | `(-10.20, -3.50)` | `-0.471` | `-0.441` | **`+0.354 m`** | `+20°` (ENE toward `GTC26`) |
| **`microduck_2`** | Front-West Apron North | `(-10.20, +2.20)` | `-0.491` | `-0.461` | **`+0.308 m`** | `-20°` (ESE toward `GTC26`) |
| **`microduck_3`** | North Plaza Walkway | `(-5.50, +9.50)` | `-0.461` | `-0.431` | **`+0.350 m`** | `-90°` (South toward fountain) |
| **`microduck_4`** | Behind-Fountain Corridor (East-South) | `(+8.50, -2.50)` | `-0.416` | `-0.386` | **`+0.400 m`** | `180°` (West toward fountain) |
| **`microduck_5`** | Behind-Fountain Corridor (East-North) | `(+8.50, +2.50)` | `-0.431` | `-0.401` | **`+0.350 m`** | `180°` (West toward fountain) |
| **`microduck_6`** | Near North Statue (*Justice*) | `(-4.00, +13.50)` | `-0.461` | `-0.431` | **`+0.400 m`** | `-60°` (SE toward plaza) |
| **`microduck_7`** | Near South Statue (*Reason*) | `(-4.00, -14.00)` | `-0.426` | `-0.396` | **`+0.357 m`** | `+60°` (NE toward plaza) |

*(Note: `(-5.50, -9.50)` probed at only `+0.050 m` clearance near the south granite bench/step and was intentionally excluded from default spawn points!)*

---

## 4. Phased Execution Roadmap & Verification Gates

| Sub-Phase | Environment | Key Deliverables | Go / No-Go Gate |
| :--- | :--- | :--- | :--- |
| **F.1 — Viewer Fix, Microduck Planar Collider & Optional Curb Polish** | `/opt/venv` + `simready/.venv` | Update [`examples/simready_viewer.py`](../../../examples/simready_viewer.py) (`far_plane=500`, `antialiased`); build `physics_microduck_colliders.usdc` (smooth planar granite apron + exact obstacle/curb colliders); optional curb-edge floater cleanup | `lint/format-code.sh --check` PASS; planar apron Z-deviation `<= 1.5 cm` vs. 10-yr LiDAR; `0` USD validation errors |
| **F.2 — Cinematic Flyby Paths & Headless 1080p60 / 4K60 Video Renderer** | `/opt/venv` (`GPU1`) | Pre-author 3 `nerfview`-compatible `camera_paths/*.json` trajectories; author `examples/render_flyby_video.py`; render 1080p60 showcase MP4s (`results/dji_0492_phase_c_plus/videos/`) + storyboard audit | Loadable in `examples/simready_viewer.py` (`Load Camera Path`); `0` NaN/clipped frames; visual pass on `media/phase_f_flyby_storyboard_audit.jpg` |
| **F.3 — Isaac Lab-Arena USD Root & Multi-Microduck Drop-In Pack** | `simready/.venv` + Host Isaac Lab-Arena | Export zero-`PhysicsScene` `straus_memorial_arena_scene.usdc` + `straus_memorial_arena_physics_only.usdc`; author `gsplat_3dgs/tools/isaaclab_arena/{straus_memorial_background.py,microduck_plaza_flock_env.py,microduck_rl_training_cfg.py,esdf_reward.py,convert_phase_c_plus_to_nurec_usdz.sh}` | `pxr.UsdValidation` `0` errors / `0` warnings; zero `PhysicsScene` & zero `RigidBodyAPI` assertions PASS; `esdf_reward.py` unit test PASS on all 8 spawn poses |
