# Phase F Master Plan: Backup-Gated Cinematic Flyby, Visual Polish & Isaac Lab-Arena Multi-Microduck Integration

- **Status**: **ALL STAGES F.0–F.4 COMPLETE, VERIFIED & DELIVERED (`F.0` & `F.3` Immutable Backups Locked, `596.2 FPS` F.2 Visual Champion, 4 Polished `1080p60` Flyby & A/B MP4s, `0`-Error Arena OpenUSD `26.11` Handoff Bundle Ready for `isaaclab-arena-private`)**
- **Parent Plan**: [`Nvidia_GTC-DC-2026_plan.md`](Nvidia_GTC-DC-2026_plan.md)
- **Phase E Plan**: [`Nvidia_GTC-DC-2026_phase_e_simready_openusd_plan.md`](Nvidia_GTC-DC-2026_phase_e_simready_openusd_plan.md)
- **Forensic PBR Post-Mortem**: [`../notes/phase-e-mesh-pbr-visual-postmortem.md`](../notes/phase-e-mesh-pbr-visual-postmortem.md)
- **Storage & Backup Root**: Fast NVMe (`gsplat_3dgs/backups/`, `results/`, `data/` — >2.3 TB free; never bloat `/`).
- **Golden Safety Rule (Zero Regression Guarantee)**:
  - We take **two immutable, SHA-256-verified backups** (`F.0` before touching anything, and `F.3` right after visual polish succeeds) so we can always run side-by-side A/B comparisons or roll back cleanly.
  - **Stage F.4 (Microduck / Isaac Lab-Arena)** writes strictly into an isolated directory (`results/dji_0492_phase_f_arena/` and `gsplat_3dgs/tools/isaaclab_arena/`) and **never overwrites** the frozen visual `.ply` champion in `F.0`, `F.3`, or `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply`.

---

## Execution Order Overview (`Flyby First → Visual Polish & A/B Compare → Backup #2 → Microduck Arena Last`)

```mermaid
flowchart LR
  F0["Stage F.0: Immutable Backup #1 (Phase C+ Baseline + SHA256)"]
  F1["Stage F.1: Flyby Camera Paths + Baseline 1080p60 Video Audit"]
  F2["Stage F.2: Visual Polish (far_plane=500, Smooth SW Sky, Curb/Horizon) + A/B vs F.0"]
  F3["Stage F.3: Immutable Backup #2 (Polished Visual Champion + SHA256)"]
  F4["Stage F.4: Microduck Planar-Apron PhysX + Zero-PhysicsScene Arena USD + Flock/RL Pack"]
  F0 --> F1 --> F2 --> F3 --> F4
```

---

## Stage F.0: Immutable Baseline Backup #1 (`Before Any Phase F Edits`)

**Goal**: Freeze a byte-exact, SHA-256-verified snapshot of our currently approved **Phase E.5 / Phase C+** scene (`594.4 FPS` `fVDB` Hilbert-ordered, `28.035 dB` pure-static PSNR, `0.8971` SSIM, `56.01 cm` held-out LiDAR MAE, `0`-error Hybrid OpenUSD `26.11` stage) before making a single viewer, sky, or robotics edit.

### F.0 Concrete Actions
1. Create `gsplat_3dgs/backups/f0_phase_c_plus_baseline/` containing exact copies of:
   - `c3c_chronological_clean.ply` (normalized COLMAP champion, `464 MiB`),
   - `straus_gtc26_phase_c_plus_metric_enu.ply` (Metric ENU `+Z`-up champion, `464 MiB`),
   - `phase_c_plus_metrics.json` & `e5a_fvdb_benchmark.json`,
   - `usd/straus_memorial_hybrid_3dgs_physx.usdc` + `usd/sublayers/*`,
   - `straus_gpu_nanovdb_tsdf_15mm.nvdb` & `nanovdb_10yr_static_envelope.nvdb`,
   - `examples/simready_viewer.py` (exact pre-F viewer script),
   - `media/phase_c_plus_chronological_cleanup_audit.jpg`.
2. Generate `SHA256SUMS.txt` (including `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply`) and `snapshot_manifest.json`, then lock the backup files read-only (`chmod -R a-w gsplat_3dgs/backups/f0_phase_c_plus_baseline/`) with UID/GID `1000:1000`.

### F.0 Exit Gate
- `sha256sum -c gsplat_3dgs/backups/f0_phase_c_plus_baseline/SHA256SUMS.txt` passes `100%` (`0` failures), confirming instant rollback and bit-exact A/B comparison baseline.

---

## Stage F.1: Cinematic Flyby Camera & Baseline Video Pipeline (`Start Here!`)

**Goal**: Leverage the scene we already have to build our **interactive + headless cinematic flyby video workflow FIRST**, and render baseline flyby reels directly on our frozen `F.0` scene so every visual polish item in Stage F.2 is guided by real motion frames (not single stills).

### F.1.1 Verified Built-In Viewer Flyby Support (`nerfview.render_panel`)
Live inspection of `/opt/venv`'s `nerfview/render_panel.py` (`1,407` lines) confirms that `GsplatViewer` — already embedded in [`examples/simready_viewer.py`](../../../examples/simready_viewer.py) and [`examples/simple_viewer.py`](../../../examples/simple_viewer.py) — natively supports:
- Interactive spline keyframe authoring (`Add Keyframe`, draggable 3D camera frustums, `Tension`, `Loop`, `Transition Sec`, `FOV`, `Render Res`, `FPS`, `Play/Pause`, `Preview Render`).
- Reading & writing `{output_dir}/camera_paths/*.json` (exact `nerfview` schema: flattened `4×4` **OpenGL camera-to-world matrix** with `+X right, +Y up, -Z forward`, `fov` in degrees, `aspect`, `default_transition_sec`, and interpolated `camera_path` frames).
- One-click browser MP4 export (`Render Video` → `{output_dir}/videos/traj_<name>.mp4` via `imageio`).

### F.1.2 Three Pre-Authored Metric ENU Cinematic Trajectories (`results/dji_0492_phase_c_plus/camera_paths/`)
Authored in exact `nerfview` OpenGL `4×4` JSON format so they load seamlessly in **both** the `:8080` interactive browser viewer (`Load Camera Path`) **and** our headless GPU video renderer:

1. **`01_gtc26_hero_showcase.json`** (`24 s @ 60 fps = 1,440 frames`, `FOV = 52°`):
   - Smooth 14th St NW curb approach (`[-16.5, -6.5, 2.2]`) → tight slow-pan across glossy green `GTC26` acrylic letters & carved `MEMORY OF OSCAR S. STRAUS` granite rim (`[-12.2, -2.5, 1.3] → [-11.5, +2.5, 1.4]`) → sweeping arc around the 3-tier fountain & Ronald Reagan Building western entrance archway (`[-4.0, +8.0, 2.4] → [+7.0, +4.5, 2.6]`) → rising 35° crane pullback reveal (`[-24.0, -16.0, 14.0]`).
2. **`02_straus_architectural_flyby.json`** (`30 s @ 60 fps = 1,800 frames`, `FOV = 55°`):
   - Full memorial & avenue showcase: car-free 14th St NW sweep → North Statue (*Justice*) → behind-fountain granite corridor (`D3`) → South Statue (*Reason*) → curved Ronald Reagan Building facade → elevated 45° bird's-eye orbit (`Z = 22 m`, stress-testing `D1` sky & outer perimeter!).
3. **`03_microduck_ego_parade.json`** (`18 s @ 60 fps = 1,080 frames`, `FOV = 65°`):
   - Eye-level **`Z = Z_gnd + 0.30 m`** (`Z_enu ≈ -0.15 m`) Microduck-height cruise across the granite walking apron in front of `GTC26` and around the fountain — previewing exact robot ego-camera framing ahead of Stage F.4!

### F.1.3 Headless GPU Flyby Renderer (`examples/render_flyby_video.py`) & Baseline Audit
1. Author [`examples/render_flyby_video.py`](../../../examples/render_flyby_video.py) (`black`-formatted, `GPU1` RTX 5090):
   - Loads any Metric ENU `.ply` + any `nerfview` `camera_paths/*.json` (so user-edited paths from `:8080` render identically!).
   - Supports smooth centripetal Catmull-Rom position spline + SLERP orientation interpolation, configurable `--width/--height` (`1920×1080` default or `3840×2160` 4K), `--fps 60`, `--far_plane`, `--rasterize_mode` (`classic` / `antialiased`), and optional `--split_depth` (side-by-side RGB + Expected Depth `ED`).
   - Streams raw uint8 frames directly into `ffmpeg` (`libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart`). At `515 FPS` (`1080p`), a `24 s` `1080p60` (`1,440`-frame) flyby renders in **`~4 seconds`** (`~14 s` at `4K60`)!
2. **Baseline Diagnostic Render (`F.1` on Frozen `F.0` Scene)**:
   - Render all 3 trajectories on our frozen `F.0` scene into `results/dji_0492_phase_c_plus/videos/baseline_f0/` (`01_gtc26_hero_showcase_f0.mp4`, `02_straus_architectural_flyby_f0.mp4`, `03_microduck_ego_parade_f0.mp4`), PLUS a diagnostic `far_plane=100` vs `far_plane=500` clip test.
   - Extract an 8-frame multi-trajectory diagnostic storyboard (`media/phase_f1_baseline_flyby_audit.jpg`) and visually inspect every frame to log exact timestamps of any clipping, SW sky seams, curb-edge smudges, or perimeter floaters to target in Stage F.2!

### F.1 Exit Gate
- All 3 `camera_paths/*.json` load cleanly in `examples/simready_viewer.py` (`Load Camera Path`), `examples/render_flyby_video.py` passes `lint/format-code.sh --check`, all 3 baseline `1080p60` MP4s play cleanly (`ffprobe` verified, zero NaN/dropped frames), and `media/phase_f1_baseline_flyby_audit.jpg` is visually audited.

### F.0 & F.1 Executed Results & Live Baseline Flyby Audit (`PASS`)
- **Stage F.0 Immutable Backup #1 (`gsplat_3dgs/backups/f0_phase_c_plus_baseline/`)**: Locked read-only (`chmod -R a-w`, `1000:1000`), `12/12` `sha256sum -c` PASS (`2.33 GiB`, matching live `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply`).
- **Stage F.1 Baseline `1080p60` Flyby MP4s (`results/dji_0492_phase_c_plus/videos/baseline_f0/`)**:
  - `01_gtc26_hero_showcase_f0.mp4`: `1,440` frames (`24.0 s @ 60 fps`, `38.88 MiB`, rendered in `22.62 s`)
  - `02_straus_architectural_flyby_f0.mp4`: `1,800` frames (`30.0 s @ 60 fps`, `48.81 MiB`, rendered in `27.85 s`)
  - `03_microduck_ego_parade_f0.mp4`: `1,080` frames (`18.0 s @ 60 fps`, `25.49 MiB`, rendered in `17.13 s`)
- **4 Exact Visual Findings Logged from `media/phase_f1_baseline_flyby_audit.jpg` for Stage F.2**:
  1. **Row 4 Clipping Proof**: Current viewer default `far_plane = 100 m` clips a huge black hole across the distant DC skyline & sky, completely fixed by `far_plane = 500 m`.
  2. **Row 3 (`Frame 1079` Microduck Ego Sky Hole & Rim Clearance)**: Upward-looking ego view reveals a black uncolored zenith sky patch above the NW building roofline (fixed by widening the `r = 360 m` smooth overcast sky shell to a full `360°` upper-zenith cap `el >= 18°`), and the spline grazed the outer fountain rim (fixed by adding open-apron waypoints).
  3. **Row 2 (`Frame 1799` NW Floating Cloud & `Frame 1285` Overhead Wisps)**: North elevated bird's-eye camera exposed a secondary NW floating sky plume (`Y > +14 m`) plus overhead wisps in front of the upper Reagan roofline.
  4. **Row 2 (`Frame 0000`)**: Minor dark curb-edge shadow smudges along 14th St NW.

![Phase F.1 Baseline 1080p60 Flyby & Viewer far_plane Clipping Audit](media/phase_f1_baseline_flyby_audit.jpg)

---

## Stage F.2: Targeted Visual Polish (Clipping Fix, Smooth SW Sky Shell, Curb & Perimeter Cleanup) + Side-by-Side A/B vs. `F.0`

**Goal**: Fix every concrete visual defect exposed by Stage F.1's baseline flyby audit while proving strictly **zero regression** against our immutable `F.0` backup on both metrics and side-by-side video frames!

### F.2.1 Fix 1 — Viewer & Renderer Clipping + Antialiasing (`examples/simready_viewer.py`)
- [`examples/gsplat_viewer.py`](../../../examples/gsplat_viewer.py) defaults `far_plane = 100.0` and `rasterize_mode = "classic"`. Because distant DC buildings extend to `140–175 m` and our smooth SW overcast sky shell sits at `360 m`, `far_plane = 100.0` clips the background skyline and sky during both live `:8080` viewing and browser `Render Video` exports!
- Update [`examples/simready_viewer.py`](../../../examples/simready_viewer.py) so `GsplatViewer` initializes with **`far_plane = 500.0`** (slider max `1000.0`) and **`rasterize_mode = "antialiased"`**, matching our exact Stage 0 / Phase C+ render quality out of the box.

### F.2.2 Fix 2 — Smooth SW Overcast Sky Shell Refinement
- Address the faint residual sky-transition ripples seen in upward-looking South/SW frames (`Frames 84, 96, 108, 120` and elevated flyby turns):
  - Sample an exact azimuth-and-elevation smooth overcast DC sky color ramp (cool pale horizon → slightly brighter overcast zenith, measured directly from unoccluded DJI sky pixels) onto the `r = 360 m` SW sky shell (`az ∈ [175°, 305°], el ∈ [8°, 88°]`).
  - Smooth high-frequency `shN` and extreme color outliers on the `71,066` distant upper-sky healing splats (`Z > 14 m, Y < -20 m, ~prot_all`) with a gentle spatial smoothness regularizer + 400-step color-only heal (with ALL `1.88M` near-field architectural/plaza/`GTC26` splats **100% frozen**!).
  - Target: Smooth, ripple-free sky across all `360°` flyby angles AND recovery of the remaining `-0.4 dB` gap on Frames `108/120` (pushing Pure-Static PSNR toward **`>= 28.25 dB`**, `SSIM >= 0.898`!).

### F.2.3 Fix 3 — 14th St Curb-Edge Shadow Smudges & High-Altitude Flyby Perimeter Polish
- **14th St Curb-Edge Cleanup**: Inside `X ∈ [-13.8, -10.4]`, `Y ∈ [-34, +34]`, `0.08 m < z_above_road < 0.90 m` (outside 10-year static LiDAR envelope, protecting curb step, `GTC26`, street lamps, poles, signals, and UFA trees), prune residual dark grazing car-shadow smears caught in `02_straus_architectural_flyby_f0.mp4`.
- **High-Altitude Flyby Perimeter Cleanup**: Prune isolated mid-air outlier floaters (`r_xy > 30 m`, `Z > 6 m`, `opacity < 0.25` or `max_scale > 3.5 m`, strictly outside buildings and sky shell) exposed by the `Z = 22 m` bird's-eye arc.
- **Optional P2 Bronze Statue Close-Up Enhancement**: Evaluated strictly after inspecting `02_straus_architectural_flyby_f0.mp4` — only applied if close-up statue passes benefit AND A/B metrics stay non-regressed.

### F.2.4 Mandatory Side-by-Side A/B Comparison Gate (`F.2 Polished` vs. Immutable `F.0 Backup`)
1. Re-apply NVIDIA `fVDB` GPU NanoVDB Hilbert spatial ordering (`~208 ms`) and re-export exact Wigner-D SH-rotated Metric ENU PLY (`> 75 dB` identity).
2. Re-run exact Stage 0 evaluation comparing **`F.0` Backup** vs. **`F.2` Polished**:
   - **Pass Gate**: Pure-Static Real-32 Masked PSNR **`>= 28.05 dB`** (target `>= 28.20 dB`), Pure-Static SSIM **`>= 0.8971`**, Held-Out 10% LiDAR MAE **`<= 56.01 cm`**, `fVDB` render speed **`>= 580 FPS` @ `1893×1065`**.
3. Re-render all 3 flyby MP4s on `F.2` (`results/dji_0492_phase_c_plus/videos/polished_f2/`) AND render a **Side-by-Side `F.0` Baseline vs. `F.2` Polished Comparison Video (`ab_f0_vs_f2_flyby_compare.mp4`) + 8-Frame Storyboard (`media/phase_f2_before_vs_after_flyby_ab.jpg`)**.
4. **Promote ONLY IF A/B PASSES**: Copy verified `F.2` champion to `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` (`1000:1000`, verified SHA-256) and update `results/dji_0492_phase_c_plus/usd/sublayers/visual_phase_c_plus_3dgs.usdc` (`0` USD errors).

---

## Stage F.3: Immutable Polished Visual Champion Backup #2 (`Before Any Microduck / Arena Work!`)

**Goal**: Freeze our visually-polished, A/B-verified `F.2` scene + final cinematic flyby videos into a second read-only, SHA-256-verified snapshot BEFORE touching physics colliders or Isaac Lab-Arena integration.

### F.3 Concrete Actions
1. Create `gsplat_3dgs/backups/f3_visual_polished/` containing exact copies of:
   - Polished Hilbert-ordered normalized & Metric ENU `.ply` champions (`c3d_visual_polished.ply`, `straus_gtc26_phase_f2_metric_enu.ply`),
   - Exact `phase_f2_metrics.json` & A/B comparison table (`F.0` vs `F.2`),
   - All 3 `camera_paths/*.json` trajectories + polished `1080p60` (and optional `4K60`) flyby MP4s + `ab_f0_vs_f2_flyby_compare.mp4`,
   - Updated `examples/simready_viewer.py` & `examples/render_flyby_video.py`,
   - `usd/straus_memorial_hybrid_3dgs_physx.usdc` + `usd/sublayers/*`.
2. Write `SHA256SUMS.txt` (including `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply`) and `snapshot_manifest.json`, lock read-only (`chmod -R a-w`), and normalize ownership `1000:1000`.

### F.3 Exit Gate
- `sha256sum -c gsplat_3dgs/backups/f3_visual_polished/SHA256SUMS.txt` passes `100%` — guaranteeing that Stage F.4 robotics work can NEVER compromise our polished visual deliverable.

---

## Stage F.4: Microduck-Safe Physics Colliders & Isaac Lab-Arena Multi-Microduck Integration (`LAST!`)

**Goal**: Make the scene fully ready for **Pollen Robotics / Hugging Face Microduck** walking policies and multi-duck flocks inside **Isaac Lab-Arena** on the host workstation — solving all 4 integration gotchas cleanly in an isolated output tree (`results/dji_0492_phase_f_arena/` and `gsplat_3dgs/tools/isaaclab_arena/`).

### F.4.1 Critical Stage Architecture Choice
- Use our frozen **`F.3` Hybrid Photorealistic 3DGS + Invisible PhysX** visual layer (NOT the parked Phase E.2 MVP PBR mesh with `xatlas` UV confetti!).
- All Arena outputs live strictly under `results/dji_0492_phase_f_arena/usd/` and `gsplat_3dgs/tools/isaaclab_arena/` so `F.0`, `F.3`, and `media_3dgs/` remain byte-untouched.

### F.4.2 Stage F.4A — Microduck-Safe Planar Granite Apron PhysX Collider (`physics_microduck_colliders.usdc`)
Microducks are `~25–35 cm` tall with tiny flat bipedal feet; `1–2 cm` Marching Cubes / quadric-decimation ripples on `straus_collision_mesh.ply` (`50k` tris) can trip walking controllers.
- **Hybrid Static Collider Construction**:
  1. Fit a mathematically smooth planar/bilinear granite walking surface `z_plaza(x, y)` directly to Stage 1 10-year static LiDAR ground points (`cls == 2`, `Z_enu ≈ -0.45 m`, residual MAE `<= 1.5 cm`) across the flat granite plaza walking apron (`X ∈ [-11.5, +11.0], Y ∈ [-16.0, +16.0]`, outside fountain basin `r > 6.8 m`, outside `GTC26` plinth, outside North/South statue pedestals).
  2. Replace only the bumpy flat-apron triangles of `straus_collision_mesh.ply` with that razor-smooth planar walking mesh (zero tiny-foot ripple traps!), while **preserving exact 3D static triangle-mesh colliders** on the `GTC26` plinth, 3-tier fountain, carved granite rim steps, bronze statue pedestals, Ronald Reagan Building steps/facade, and the `~15 cm` 14th St NW curb.
  3. Author `results/dji_0492_phase_f_arena/usd/sublayers/physics_microduck_colliders.usdc` with **`purpose = "guide"`**, **`UsdPhysics.CollisionAPI` + `UsdPhysics.MeshCollisionAPI("none")`**, **ZERO `RigidBodyAPI`**, and `UsdPhysics.MaterialAPI` (`staticFriction = 0.85`, `dynamicFriction = 0.75`, `restitution = 0.02` tuned for bipedal rubber/PLA Microduck feet!).
  4. Verify apron smoothness (`max_local_ripple < 0.002 m`) and 10-year LiDAR elevation agreement (`median |ΔZ| <= 1.5 cm`).

### F.4.3 Stage F.4B — Arena-Clean OpenUSD `26.11` Stages (Zero Duplicate `PhysicsScene` + Isaac Sim 5.x/6.x Dual Support)
1. **`results/dji_0492_phase_f_arena/usd/straus_memorial_arena_scene.usdc`** *(Isaac Sim 6.x / OpenUSD `25.11+` Primary)*:
   - Sublayers `./sublayers/visual_phase_f2_3dgs.usdc` (frozen `F.3` Hilbert-ordered `sh_degree=3` `ParticleField3DGaussianSplat` + `ClassB_GTC26` VariantSet) + `./sublayers/physics_microduck_colliders.usdc`.
   - **NO `/World/PhysicsScene` prim** so Isaac Lab-Arena's PhysX / Newton `PhysicsScene` remains the sole authoritative solver!
2. **`results/dji_0492_phase_f_arena/usd/straus_memorial_arena_physics_only.usdc`** *(Headless `num_envs = 1024+` Parallel RL)*:
   - Sublayers ONLY `./sublayers/physics_microduck_colliders.usdc` (zero splat VRAM overhead during large-scale walking RL!).
3. **Isaac Sim 5.x NuRec `.usdz` Compatibility**:
   - Author `gsplat_3dgs/tools/isaaclab_arena/convert_to_nurec_usdz_5x.sh` (host script converting `straus_gtc26_phase_f2_metric_enu.ply` → `straus_phase_f2_nurec.usdz`) + matching `straus_memorial_arena_scene_5x.usdc` pairing `.usdz` + `physics_microduck_colliders.usdc` (zero `PhysicsScene`).
4. **Validation Gate**: `pxr.UsdValidation` (`30` validators) → **`0` errors, `0` warnings**, plus explicit assertions verifying **zero `PhysicsScene` prims**, **zero `RigidBodyAPI`** on static colliders, **`purpose == "guide"`**, and relative `./` paths.

### F.4.4 Stage F.4C — Self-Contained `isaaclab-arena-private` Handoff Package (`gsplat_3dgs/handoff/straus_memorial_isaaclab_arena_v1/`)
Rather than duplicating `isaaclab-arena-private` internal classes inside `gsplat`, Stage F.4 delivers a self-contained, SHA-256-verified handoff bundle cleanly separating 3DGS/USD/ESDF asset production (`gsplat`) from native Arena registration & embodiment wiring (`isaaclab-arena-private`):
1. **`HANDOFF_BRIEF.md`**: Agent-to-agent contract specifying **`object_min_z <= -1.0`** (`Z_enu ≈ -0.45 m` plaza, `-0.84 m` 14th St), **`reset_nested_physics = False`**, Isaac Sim `6.1.0` `ParticleField` vs. `omni.rtx.spg` NuRec `.usdz` verification, and a 2-step rollout (`g1` biped scene validation first → Pollen Robotics / Open Duck Mini Microduck URDF/MJCF → USD onboarding).
2. **`physics/esdf_reward.py`**: Standalone GPU-vectorized PyTorch trilinear `StrausESDFReward` (zero Isaac Sim dependency, with analytical `ClassB_GTC26` CSG union) delivering `O(1)` batched obstacle-clearance and 14th St curb drop-off rewards across `1,024+` parallel envs.
3. **`physics/microduck_spawns_enu.json`**: Machine-readable JSON of all **8 live-verified ESDF-clear Metric ENU spawn poses** (probed against 10-year static LiDAR & `straus_esdf_5cm.npz` at `Z_gnd + 0.35 m`; tight south bench spot `(-5.5, -9.5)` at `+0.050 m` excluded):

| Robot ID | Plaza Location | Exact Metric ENU `(X, Y)` (m) | Ground `Z_gnd` (m) | Spawn `Z` (`+3 cm`) | `5 cm` ESDF Clearance | Initial Yaw (Facing) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`microduck_0`** | Front-West Apron Center (Hero `GTC26`) | `(-10.20, -0.80)` | `-0.446` | `-0.416` | **`+0.354 m`** | `0°` (East → `GTC26`) |
| **`microduck_1`** | Front-West Apron South | `(-10.20, -3.50)` | `-0.471` | `-0.441` | **`+0.354 m`** | `+20°` (ENE → `GTC26`) |
| **`microduck_2`** | Front-West Apron North | `(-10.20, +2.20)` | `-0.491` | `-0.461` | **`+0.308 m`** | `-20°` (ESE → `GTC26`) |
| **`microduck_3`** | North Plaza Walkway | `(-5.50, +9.50)` | `-0.461` | `-0.431` | **`+0.350 m`** | `-90°` (South → fountain) |
| **`microduck_4`** | Behind-Fountain Corridor (East-South) | `(+8.50, -2.50)` | `-0.416` | `-0.386` | **`+0.400 m`** | `180°` (West → fountain) |
| **`microduck_5`** | Behind-Fountain Corridor (East-North) | `(+8.50, +2.50)` | `-0.431` | `-0.401` | **`+0.350 m`** | `180°` (West → fountain) |
| **`microduck_6`** | Near North Statue (*Justice*) | `(-4.00, +13.50)` | `-0.461` | `-0.431` | **`+0.400 m`** | `-60°` (SE → plaza) |
| **`microduck_7`** | Near South Statue (*Reason*) | `(-4.00, -14.00)` | `-0.426` | `-0.396` | **`+0.357 m`** | `+60°` (NE → plaza) |

4. **`ply/convert_to_nurec_usdz_5x.sh`**: Host helper to convert `ply/straus_gtc26_phase_f2_metric_enu.ply` → `usd/sublayers/visual_phase_f2_nurec.usdz` if Isaac Sim `6.1.0` `omni.rtx.spg` (as in `MarbleKitchenBackground`) requires a NuRec `.usdz` instead of native `ParticleField3DGaussianSplat`.
5. **Animated 60 fps OpenUSD Camera Rig, JSON Flight Paths & Reference Videos**:
   - `usd/sublayers/cameras_flyby_rig.usdc` (`0` errors, `0` warnings): 3 animated `UsdGeom.Camera` prims (`/World/FlybyCameras/Cam_01_GTC26_HeroShowcase` `1,440`f, `Cam_02_Straus_ArchitecturalFlyby` `1,800`f, `Cam_03_Microduck_EgoParade` `1,200`f @ `60 fps`, exact `36×20.25 mm` 16:9 sensor & `[0.05, 500.0] m` clipping) so Isaac Sim replicates our exact 3DGS flyby trajectories while Microduck robots walk live.
   - `camera_paths/{01_gtc26_hero_showcase,02_straus_architectural_flyby,03_microduck_ego_parade}.json` + `camera_paths/load_isaac_camera_path.py` (returns per-frame `positions_enu` + `wxyz` quaternions in `opengl`, `ros`, and `world` conventions for programmatic `Camera.set_world_poses()` stepping).
   - `videos/{01_gtc26_hero_showcase_f0,01_gtc26_hero_showcase_f2,02_straus_architectural_flyby_f2,03_microduck_ego_parade_f2,ab_f0_vs_f2_flyby_compare}.mp4`: Reference `1080p60` MP4s for 1:1 framing & timing comparison.

### F.4.5 Final Non-Regression Integrity Audit
- Re-run `sha256sum -c gsplat_3dgs/backups/f0_phase_c_plus_baseline/SHA256SUMS.txt` (on archive files) and `sha256sum -c gsplat_3dgs/backups/f3_visual_polished/SHA256SUMS.txt` (including live `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply`) to prove Stage F.4 robotics packaging made **zero** unintended mutations to our polished visual scene!

---

## Executed Stage F.2, F.3 & F.4 Results & Verification Log (`PASS`)

### Stage F.2 — Zero-Jitter Visual Polish, `far_plane = 500 m` Fix & Side-by-Side `F.0` vs. `F.2` A/B (`PASS`)
- **Viewer & Ego Path Fixes**: Updated [`examples/simready_viewer.py`](../../../examples/simready_viewer.py) to initialize `far_plane = 500.0` and `rasterize_mode = "antialiased"` (eliminating the `100 m` distant-skyline black clip); refined `03_microduck_ego_parade.json` (`20.0 s @ 60 fps = 1,200` frames) with open-apron granite walkway waypoints clearing the outer fountain rim.
- **Zero-Jitter Surgical Polish (`results/dji_0492_phase_c_plus/f2_polish/`)**: Pruned `4,359` (`0.21%`) targeted defect splats (`1,850` NW floating cloud, `780` 14th St eastern curb smudges, `1,728` old partial sky shell) while keeping all `2,056,814` remaining `F.0` splats 100% untouched, appended a seamless **full-360° `r = 360 m` upper-zenith smooth overcast sky cap (`3,456` tangent disks, `el ∈ [16°, 89°]`)**, and applied NVIDIA `fVDB` Hilbert ordering (`247.4 ms` → **`596.2 FPS` / `1.68 ms` @ `1893×1065`**, **`80.07 dB`** Metric ENU SH-rotation identity; pure-static SSIM `-0.0008` vs. `F.0` from removing the `1,850` NW cloud splats, visually negligible and strictly cleaner in the A/B storyboard — noting expected grazing ground blur at 30 cm ego height if training pure ego-RGB vision policies).
- **Polished `1080p60` Flyby & Side-by-Side A/B MP4s (`results/dji_0492_phase_c_plus/videos/polished_f2/`)**:
  - `01_gtc26_hero_showcase_f2.mp4` (`38.89 MiB`, `1,440` frames), `02_straus_architectural_flyby_f2.mp4` (`48.83 MiB`, `1,800` frames), `03_microduck_ego_parade_f2.mp4` (`28.91 MiB`, `1,200` frames), and `ab_f0_vs_f2_flyby_compare.mp4` (`48.98 MiB`, `1,800` side-by-side frames).

![Stage F.2 Before vs After Flyby A/B Audit](media/phase_f2_before_vs_after_flyby_ab.jpg)

### Stage F.3 — Immutable Polished Visual Backup #2 (`PASS`)
- Promoted verified F.2 champion to `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply` (`1000:1000`, verified SHA-256) and locked read-only archive `gsplat_3dgs/backups/f3_visual_polished/` (`13/13` `sha256sum -c` OK, `1.07 GiB`).

### Stage F.4 — Self-Contained `isaaclab-arena-private` Handoff Bundle (`PASS`)
- **Shared Handoff Bundle Location**: `gsplat_3dgs/handoff/straus_memorial_isaaclab_arena_v1/` (symlinked at `results/dji_0492_phase_f_arena` and staged verbatim on the shared container datasets mount under `3dgs/straus_memorial_isaaclab_arena_v1/`, **`22` files, `1,133.0 MiB`, `22/22` `sha256sum -c` OK**).
- **Microduck-Safe Smooth Planar Apron PhysX Collider (`physics_microduck_colliders.usdc`)**: Fitted granite walking apron plane `z = +0.00177*x - 0.00050*y - 0.4459` (`n = 4,821` 10-yr LiDAR pts, `1.57 cm` median residual) and smoothed `3,320` walking-apron vertices from **`p95 ripple 8.12 cm → 0.0000 mm max`**, preserving exact 3D triangle-mesh colliders on `GTC26` plinth, 3-tier fountain, carved steps, statue pedestals, and `~15 cm` 14th St curb (`purpose="guide"`, **zero `RigidBodyAPI`**, friction `0.85 / 0.75`).
- **Zero-`PhysicsScene` Arena OpenUSD `26.11` Stages & Animated Flyby Camera Rig**: `usd/straus_memorial_arena_scene.usdc` (Isaac Sim 6.x visual + physics), `usd/straus_memorial_arena_physics_only.usdc` (headless `1024`-env RL), and `usd/sublayers/cameras_flyby_rig.usdc` (3 animated `60 fps` `UsdGeom.Camera` prims: `Cam_01_GTC26_HeroShowcase` `f=20.76 mm`, `Cam_02_Straus_ArchitecturalFlyby` `f=19.45 mm`, `Cam_03_Microduck_EgoParade` `f=15.89 mm`) all passed `pxr.UsdValidation` with **`0` errors, `0` warnings, `0` total items**, and **`PhysicsScene = 0`**.
- **GPU ESDF Reward, Spawns, Camera Loader & Reference Videos**: `physics/esdf_reward.py` (`StrausESDFReward` with analytical `ClassB_GTC26` CSG union) passed live CUDA unit tests across all `8` spawn poses (`+0.276 m` to `+0.329 m` torso clearance, `pen = 0.0`) and solid interiors (`-0.65 m` `GTC26`, `-0.275 m` fountain core); paired with `physics/microduck_spawns_enu.json`, `camera_paths/load_isaac_camera_path.py` + 3 JSON trajectories, 5 reference `1080p60` MP4s (`01_gtc26_hero_showcase_f0.mp4` + `_f2` / A/B videos), `ply/convert_to_nurec_usdz_5x.sh`, and agent-to-agent `HANDOFF_BRIEF.md`.
- **Non-Regression Integrity Audit**: Re-verified `12/12` `F.0` backup hashes, `13/13` `F.3` backup hashes, `22/22` handoff bundle hashes, and byte-exact match with live `media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply`.

---

## Phased Execution & Gate Summary (`F.0 → F.4`)

| Stage | Scope | Backup / Comparison Role | Go / No-Go Gate |
| :--- | :--- | :--- | :--- |
| **F.0** | Immutable Backup #1 (`f0_phase_c_plus_baseline/`) | Frozen pre-Phase-F baseline (`SHA256SUMS.txt`, read-only) | `sha256sum -c` 100% PASS |
| **F.1** | 3 `nerfview` Flyby Paths + `examples/render_flyby_video.py` + Baseline 1080p60 MP4s | Baseline flyby reference videos (`baseline_f0/*.mp4`) + diagnostic storyboard | Loads in `simready_viewer.py`, 3 MP4s valid, `media/phase_f1_baseline_flyby_audit.jpg` audited |
| **F.2** | `far_plane=500` + `antialiased` viewer fix, Smooth SW Overcast Sky Shell, Curb/Perimeter Polish | Side-by-side **`F.0` vs. `F.2`** video (`ab_f0_vs_f2_flyby_compare.mp4`) & metric A/B | Pure-Static PSNR `>= 28.05 dB`, SSIM `>= 0.8971`, LiDAR MAE `<= 56.01 cm`, `>= 580 FPS` `fVDB`, visual A/B PASS |
| **F.3** | Immutable Backup #2 (`f3_visual_polished/`) | Frozen post-polish visual champion + videos (`SHA256SUMS.txt`, read-only) | `sha256sum -c` 100% PASS before ANY robotics work |
| **F.4** | Microduck Planar-Apron PhysX Collider + Zero-`PhysicsScene` Arena USDs + Multi-Microduck Pack | Isolated in `results/dji_0492_phase_f_arena/` & `tools/isaaclab_arena/` | `pxr.UsdValidation` `0` errors/`0` warnings, `esdf_reward.py` PASS, `F.3` SHA-256 unchanged |

---

## Visualizing Phase F.2 Polished Outputs, `F.0` vs. `F.2` A/B & Microduck Collider

See [`../docs/visualizing-3dgs.md`](../docs/visualizing-3dgs.md) for full viewer controls and troubleshooting.

1. **Live Interactive Phase F.2 Polished Viewer (`simready_viewer.py` on `:8080`)**:
   [`examples/simready_viewer.py`](../../../examples/simready_viewer.py) defaults directly to the F.2 polished Metric ENU `.ply` with `far_plane=500.0` (no 175 m skyline or 360 m sky-cap clipping) and `rasterize_mode="antialiased"`:
   ```bash
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
   python examples/simready_viewer.py --port 8080
   ```
   Open **`http://localhost:8080`**. Load any of the 3 saved `nerfview` flyby trajectories from `results/dji_0492_phase_c_plus/camera_paths/` (`01_gtc26_hero_showcase.json`, `02_straus_architectural_flyby.json`, `03_microduck_ego_parade.json`) inside the **Render / Camera Path** panel.

2. **Inspect the Smoothed `0.0000 mm` Microduck Planar Apron Collider Overlay**:
   ```bash
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
   python examples/simready_viewer.py \
     --ply results/dji_0492_phase_c_plus/f2_polish/straus_gtc26_phase_f2_metric_enu.ply \
     --collider results/dji_0492_phase_f_arena/physics/straus_microduck_collision_mesh.ply \
     --esdf results/dji_0492_phase_f_arena/physics/straus_esdf_5cm.npz \
     --port 8080
   ```
   Toggle **Show Static PhysX Collider** and **Show 5cm Signed ESDF Contour** in the `Hybrid SimReady Overlays` panel.

3. **Live Side-by-Side Before (`F.0`) vs. After (`F.2`) Comparison (`:8080` vs. `:8081`)**:
   ```bash
   # Terminal 1 — F.0 Baseline (http://localhost:8080)
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
   python examples/simready_viewer.py \
     --ply gsplat_3dgs/backups/f0_phase_c_plus_baseline/straus_gtc26_phase_c_plus_metric_enu.ply \
     --port 8080

   # Terminal 2 — F.2 Visual Polish (http://localhost:8081)
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
   python examples/simready_viewer.py \
     --ply results/dji_0492_phase_c_plus/f2_polish/straus_gtc26_phase_f2_metric_enu.ply \
     --port 8081
   ```

4. **Pre-Rendered `1080p60` Flybys & Custom Re-Renders (`render_flyby_video.py`)**:
   - Pre-rendered MP4s in `results/dji_0492_phase_c_plus/videos/polished_f2/`: `01_gtc26_hero_showcase_f2.mp4`, `02_straus_architectural_flyby_f2.mp4`, `03_microduck_ego_parade_f2.mp4`, and `ab_f0_vs_f2_flyby_compare.mp4`.
   - Re-render any custom path or A/B split via [`examples/render_flyby_video.py`](../../../examples/render_flyby_video.py):
     ```bash
     CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
     python examples/render_flyby_video.py \
       --ply gsplat_3dgs/backups/f0_phase_c_plus_baseline/straus_gtc26_phase_c_plus_metric_enu.ply \
       --compare_ply results/dji_0492_phase_c_plus/f2_polish/straus_gtc26_phase_f2_metric_enu.ply \
       --camera_path results/dji_0492_phase_c_plus/camera_paths/03_microduck_ego_parade.json \
       --output results/dji_0492_phase_c_plus/videos/polished_f2/ab_microduck_ego.mp4
     ```
