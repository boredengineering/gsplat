# Phase E Mesh & PBR Visual Post-Mortem: Why the MVP Mesh Looked Worse Than Phase C 3DGS (and the Exact Fix)

- **Date**: `2026-12-07`
- **Audited Artifact**: `results/dji_0492_phase_e_simready/straus_memorial_pbr_viser_preview.glb` (`17.41 MiB`) & `results/dji_0492_phase_e_simready/usd/textures/*.png` inspected live in `examples/simready_viewer.py` (`viser 1.1.1`, `:8080`)
- **Comparison Baseline**: Phase C 3DGS Champion (`media_3dgs/Nvidia_GTC-DC-2026_sign_3dgs.ply`, `28.139 dB` Real-32 Masked PSNR, `0.8893` SSIM) & Phase D.1 2DGS (`25.720 dB`)
- **Parent Plan**: [`Nvidia_GTC-DC-2026_phase_e_simready_openusd_plan.md`](../plans/Nvidia_GTC-DC-2026_phase_e_simready_openusd_plan.md)
- **Status**: **Forensic Root Causes Verified — Phase E.2-v2 Mesh Rebuild Parked; Active Execution Pivoted to Option B (Phase C+ Chronological 3DGS + Invisible Phase E.1A PhysX/ESDF + NVIDIA Stack)**

---

## 1. Executive Summary

Although the Phase E 3-venv MVP succeeded structurally and geometrically — achieving **`0` core OpenUSD `26.11` validation errors**, **`99.7%` hero completeness / `6.34 cm` median accuracy** against 10-year static LiDAR, a true **signed `5 cm` 3D ESDF** (`physics/straus_esdf_5cm.npz`), and watertight **`Hunyuan3D-2mv` bronze statue meshes** (`W13 0.854`, `W15 0.896` IoU) — live interactive inspection in `viser` (`:8080`) revealed that the textured PBR mesh looked **substantially worse than Phase C 3DGS (and even Phase D.1)**, and the stock `viser` HDR skybox compounded the visual regression.

Inspecting the raw exported `4K` UV texture atlases (`granite_fountain_plaza`, `gtc26_acrylic`, `road_curb_facade`, `bronze_statues`) and the `.glb` vertex stream immediately isolated **5 concrete, deterministic engineering causes**.

![Forensic UV Atlas & Texture Autopsy of Phase E.2 MVP]( ../plans/media/phase_e_forensic_uv_postmortem.jpg )

---

## 2. Five Verified Root Causes

| # | Root Cause | Forensic Evidence on Disk | Visible Failure in `viser` |
| :---: | :--- | :--- | :--- |
| **1** | **Bumpy TSDF → `xatlas` Confetti UV Fragmentation** | Feeding high-frequency Marching Cubes TSDF triangles (`2.0 cm` plaza, `1.0 cm` `GTC26`) straight into `xatlas` (`padding=16`) shattered flat granite pavers, asphalt, and facade walls into tens of thousands of `2–6 px` disconnected UV micro-islands. Over **`65%` of the `4K` atlas area was wasted on black gutter padding**. | Downscaling `4K → 1024×1024` for the `< 25 MB` preview `.glb` compressed `16 px` gutters to `4 px` and micro-islands to `1–2 px`, causing mipmap/bilinear gutter bleeding across nearly every triangle into speckled confetti mush. |
| **2** | **Unconstrained Scratch-Adam Chromatic Noise + Unhit Flat-Grey Plastic** | Phase E.2C optimized `4K` raw per-texel albedo from a constant `0.50` initialization using Adam (`lr=0.12`) with **zero albedo total-variation (TV) smoothness** and no multi-view photo warm-start. | Where Marching Cubes mesh normals/silhouette disagreed slightly with handheld DJI frames, Adam baked vivid **purple/magenta/green chromatic noise** into adjacent texels. Meanwhile, every UV island unseen by handheld DJI cameras (upper Reagan Building `Z = 10–42.7 m`, statue sides/tops, back-facing bevels) stayed stuck at `sigmoid(0) = 0.50` linear (`~0.73` sRGB) — rendering as bright **flat grey clay/plastic patches**. |
| **3** | **Missing `TANGENT` Vertex Attribute in `.glb` Export** | `straus_memorial_pbr_viser_preview.glb` exported `POSITION`, `NORMAL`, and `TEXCOORD_0`, but **omitted `TANGENT`**. | When a glTF 2.0 material binds a `normalTexture` without `TANGENT`, Three.js (`viser`) falls back to per-fragment screen-space `dFdx/dFdy` tangent estimation. Across tens of thousands of disconnected `xatlas` confetti seams, UV derivatives explode and flip tangent handedness on neighboring triangles — turning flat granite pavers and smooth `GTC26` acrylic into **crumpled metallic foil**. |
| **4** | **Stock `viser` HDR Skybox (`background=True`) Framing a Floating `25 m` Island** | `examples/simready_viewer.py` called `configure_environment_map(hdri="city", background=True)`. | Wrapping a blurry, unrelated city HDR panorama right around a truncated `25 m` mesh island accentuated the jagged boundary silhouette, clashed visually with the DC memorial, and cast harsh fake specular glare across the noisy `dFdx/dFdy` normals. |
| **5** | **Architectural Surfaces Were Never Planarized Before UV Mapping** | Raw TSDF iso-surfaces carry `1–3 cm` Marching Cubes stair-stepping across planes that are geometrically flat (granite plaza pavers, 14th St asphalt, fountain rim, Reagan Building masonry). | Even before UV baking, bumpy decimated normals broke specular coherence across flat stonework and amplified `xatlas` chart splitting. |

---

## 3. Corrected Recipe for Future Mesh Rebuild (**Phase E.2-v2 — Parked**)

When we return to building a relightable PBR mesh (after completing Option B's upgraded 3DGS + NVIDIA stack work), we **must NOT repeat** `raw Marching Cubes → xatlas → scratch-Adam`. Instead, follow this deterministic 5-step pipeline:

1. **Planarize & Simplify Architectural Primitives First**:
   - Replace bumpy TSDF road/plaza/sidewalk patches with clean planar/breakline Delaunay surfaces fitted to Stage 1 10-year static LiDAR + `Planimetrics_2023` polygons (`curbs`, `roads`, `sidewalks`), keeping Marching Cubes only for organic/curved relief (fountain tiers, `GTC26` bevels, pedestals) and `Hunyuan3D-2mv` for bronze statues.
2. **Semantic Continuous UV Projection (Zero `xatlas` Confetti)**:
   - **Plaza, fountain rim, pavers & 14th St NW roadway**: Top-down **planar `(X, Y)` orthographic UVs** (`1–2` contiguous charts covering `> 90%` of the `4K` sheet, zero micro-islands).
   - **Reagan Building curved facade & `GTC26` sign faces**: **Cylindrical / box-projected** continuous UVs aligned to dominant surface normals.
   - **Organic bronze statues (*Justice* & *Reason*)**: Clean low-chart-count UV unwrap on smooth `25k`-tri retopologized `Hunyuan3D-2mv` meshes (`<= 40` large charts, never thousands of fragments).
3. **Direct Multi-View Photo / 3DGS Projection First (Warm-Start + Seamless Blending)**:
   - Bake base diffuse color directly by **angle- and distance-weighted multi-view projection** from masked DJI frames + delighted Highsmith bronze stills + 5-epoch car-free `8 cm` DC ortho + rendered Phase C+ 3DGS fallback views for any grazing/occluded texel (`0%` unhit `0.50` grey plastic!).
   - Run **lightweight residual refinement only** (`lr <= 0.01`, strong albedo TV + `Marigold-IID` reflectance regularization, `<= 300` steps) instead of unconstrained scratch-Adam.
4. **Explicit MikkTSpace `TANGENT` Export in `.glb` & Smooth Base Normals**:
   - Always compute and write the `VEC4` **`TANGENT`** attribute into `.glb` (or omit noisy normal maps on flat architectural meshes where clean vertex normals outperform tangent maps).
5. **Clean Viewer Environment (`background=False`)**:
   - Keep `viser` IBL lighting strictly decoupled from the backdrop (`background=False` with clean sky-blue/neutral studio gradient or full far-field 3DGS context — never a blurry unrelated stock city panorama).

---

## 4. Strategic Takeaway: Why We Pivot Now to Option B (Phase C+ 3DGS + Invisible PhysX/ESDF + NVIDIA Stack)

For an outdoor architectural & urban digital twin like the Oscar Straus Memorial:
- **Photorealistic Visual Layer**: Upgraded **Phase C+ 3DGS** (`>= 28.1 dB` Real-32 Masked PSNR, `0.889+` SSIM, `245 FPS`, razor-sharp carved text, `GTC26` acrylic, foliage, and full Reagan Building horizon) is already dramatically sharper and more faithful than any real-time WebGL mesh.
- **Physics & Robotics Layer (Already Built & Verified in Phase E.1A!)**: Our **`50k`-tri static PhysX triangle-mesh collider (`purpose="guide"`, zero `RigidBodyAPI`)** + **true signed `5 cm` 3D ESDF (`6.34 cm` median accuracy vs. 10-year static truth)** requires **zero visible PBR mesh** to deliver exact PhysX 5 robot wheel/foot contact, Nav2/cuMotion obstacle avoidance, and OpenUSD `26.11` Isaac Sim / `NuRec` compatibility!

Therefore, the highest-leverage path is:
1. Keep **Phase E.2-v2** documented and parked here (do not waste GPU time rebuilding the mesh yet).
2. Immediately execute **Option B**: surgically upgrade Phase C 3DGS using our Stage 1 10-year static-truth archive + 5-epoch car-free ortho (`D1–D3` + residual pedestrians/vehicles cleanup), probe/integrate **NVIDIA `fVDB` / `3DGUT` / `NuRec` Hybrid OpenUSD**, and pair the upgraded Phase C+ 3DGS directly with our invisible Phase E.1A PhysX collider + `5 cm` ESDF!
