#!/usr/bin/env python3
"""Interactive Hybrid SimReady 3DGS + Signed 5 cm ESDF + Static PhysX Collider Viewer on viser (:8080).

Renders our upgraded, NVIDIA-fVDB Hilbert-ordered Phase C+ Metric ENU 3DGS on GPU via gsplat
with clean background=False (zero unrelated stock HDR skybox), co-registered 1:1 in Metric ENU
+Z-up with toggleable 5 cm signed 3D ESDF obstacle contours (adjustable Z height) and our
verified 50k-tri static PhysX collision mesh."""

import argparse
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
import viser
from nerfview import CameraState, RenderTabState, apply_float_colormap

from gsplat.exporter import load_ply_to_splats
from gsplat.rendering import rasterization
from gsplat_viewer import GsplatRenderTabState, GsplatViewer


def build_esdf_contour_points(
    esdf: np.ndarray, orig: np.ndarray, vox: float, z_m: float
) -> np.ndarray:
    kz = int(np.clip(round((z_m - orig[2]) / vox), 0, esdf.shape[2] - 1))
    sl = esdf[:, :, kz]
    boundary = np.argwhere((sl >= -0.06) & (sl <= 0.06))
    if len(boundary) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    return np.stack(
        [
            orig[0] + (boundary[:, 0] + 0.5) * vox,
            orig[1] + (boundary[:, 1] + 0.5) * vox,
            np.full(len(boundary), orig[2] + (kz + 0.5) * vox, dtype=np.float32),
        ],
        axis=1,
    ).astype(np.float32)


def main():
    p = argparse.ArgumentParser(
        description="Hybrid SimReady Metric-ENU 3DGS + Signed ESDF + PhysX Viewer"
    )
    p.add_argument(
        "--ply",
        type=str,
        default="results/dji_0492_phase_c_plus/straus_gtc26_phase_c_plus_metric_enu.ply",
        help="Metric ENU (+Z up) 3DGS PLY path",
    )
    p.add_argument(
        "--esdf",
        type=str,
        default="results/dji_0492_phase_e_simready/physics/straus_esdf_5cm.npz",
        help="True signed 5 cm 3D ESDF .npz path",
    )
    p.add_argument(
        "--collider",
        type=str,
        default="results/dji_0492_phase_e_simready/physics/straus_collision_mesh.ply",
        help="Static PhysX collision mesh .ply path (Metric ENU)",
    )
    p.add_argument(
        "--glb",
        type=str,
        default="results/dji_0492_phase_e_simready/straus_memorial_pbr_viser_preview.glb",
        help="Optional parked Phase E.2 preview .glb (hidden by default)",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default="results/dji_0492_phase_c_plus",
    )
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ply_path = Path(args.ply)
    assert ply_path.exists(), f"Missing Metric ENU 3DGS PLY: {ply_path}"

    splats = load_ply_to_splats(str(ply_path))
    means = splats["means"].to(device)
    quats = F.normalize(splats["quats"].to(device), p=2, dim=-1)
    scales = splats["scales"].to(device).exp()
    opacities = splats["opacities"].to(device).sigmoid()
    colors = torch.cat([splats["sh0"].to(device), splats["shN"].to(device)], dim=-2)
    sh_degree = int(math.sqrt(colors.shape[-2]) - 1)
    print(
        f"Loaded {len(means):,} Metric ENU Gaussians (sh_degree={sh_degree}) on {device}"
    )

    RENDER_MODE_MAP = {
        "rgb": "RGB",
        "depth(accumulated)": "D",
        "depth(expected)": "ED",
        "alpha": "RGB",
    }

    @torch.no_grad()
    def viewer_render_fn(
        camera_state: CameraState, render_tab_state: RenderTabState
    ) -> np.ndarray:
        assert isinstance(render_tab_state, GsplatRenderTabState)
        if render_tab_state.preview_render:
            width = render_tab_state.render_width
            height = render_tab_state.render_height
        else:
            width = render_tab_state.viewer_width
            height = render_tab_state.viewer_height
        c2w = torch.from_numpy(camera_state.c2w).float().to(device)
        K = torch.from_numpy(camera_state.get_K((width, height))).float().to(device)
        viewmat = torch.linalg.inv(c2w)

        render_colors_out, render_alphas_out, render_info = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmat[None],
            Ks=K[None],
            width=width,
            height=height,
            sh_degree=min(render_tab_state.max_sh_degree, sh_degree),
            near_plane=render_tab_state.near_plane,
            far_plane=render_tab_state.far_plane,
            radius_clip=render_tab_state.radius_clip,
            eps2d=render_tab_state.eps2d,
            backgrounds=torch.tensor([render_tab_state.backgrounds], device=device)
            / 255.0,
            render_mode=RENDER_MODE_MAP[render_tab_state.render_mode],
            rasterize_mode=render_tab_state.rasterize_mode,
            camera_model=render_tab_state.camera_model,
            packed=False,
        )
        render_tab_state.total_gs_count = len(means)
        radii = render_info.get("radii")
        render_tab_state.rendered_gs_count = (
            int((radii > 0).all(-1).sum().item()) if radii is not None else 0
        )

        if render_tab_state.render_mode == "rgb":
            return render_colors_out[0, ..., :3].clamp(0.0, 1.0).cpu().numpy()
        if render_tab_state.render_mode in ("depth(accumulated)", "depth(expected)"):
            depth = render_colors_out[0, ..., 0:1]
            near = (
                render_tab_state.near_plane
                if render_tab_state.normalize_nearfar
                else depth.min()
            )
            far = (
                render_tab_state.far_plane
                if render_tab_state.normalize_nearfar
                else depth.max()
            )
            depth_norm = ((depth - near) / (far - near + 1e-10)).clamp(0.0, 1.0)
            if render_tab_state.inverse:
                depth_norm = 1.0 - depth_norm
            return (
                apply_float_colormap(depth_norm, render_tab_state.colormap)
                .cpu()
                .numpy()
            )
        return (
            apply_float_colormap(
                render_alphas_out[0, ..., 0:1], render_tab_state.colormap
            )
            .cpu()
            .numpy()
        )

    server = viser.ViserServer(port=args.port, verbose=False)
    server.scene.set_up_direction("+z")
    # Clean neutral IBL with background=False (NEVER wrap an unrelated stock city HDR panorama!)
    server.scene.configure_environment_map(
        hdri="studio", background=False, environment_intensity=0.8
    )

    _viewer = GsplatViewer(
        server=server,
        render_fn=viewer_render_fn,
        output_dir=Path(args.output_dir),
        mode="rendering",
    )
    # Stage F.2 clipping & antialiasing fix: Metric ENU skyline extends to 175m and sky cap to 360m
    _viewer.render_tab_state.far_plane = 500.0
    _viewer.render_tab_state.rasterize_mode = "antialiased"
    _viewer._rendering_tab_handles["near_far_plane_vec2"].value = (
        _viewer.render_tab_state.near_plane,
        500.0,
    )
    _viewer._rendering_tab_handles["rasterize_mode_dropdown"].value = "antialiased"

    # Optional co-registered Metric ENU overlays (all hidden by default for pure photorealistic 3DGS!)
    esdf_data = None
    esdf_handle = None
    esdf_path = Path(args.esdf)
    if esdf_path.exists():
        ed = np.load(esdf_path)
        esdf_data = (ed["esdf_m"], ed["origin_enu_m"], float(ed["voxel_size_m"]))
        pts = build_esdf_contour_points(*esdf_data, z_m=0.50)
        if len(pts) > 0:
            cols = np.full((len(pts), 3), (40, 240, 120), dtype=np.uint8)
            esdf_handle = server.scene.add_point_cloud(
                "/simready_overlays/esdf_contour",
                points=pts,
                colors=cols,
                point_size=0.06,
            )
            esdf_handle.visible = False

    collider_handle = None
    col_path = Path(args.collider)
    if col_path.exists():
        cmesh = trimesh.load(str(col_path), force="mesh")
        collider_handle = server.scene.add_mesh_simple(
            "/simready_overlays/static_physx_collider",
            vertices=np.asarray(cmesh.vertices, dtype=np.float32),
            faces=np.asarray(cmesh.faces, dtype=np.uint32),
            color=(60, 200, 255),
            wireframe=True,
            opacity=0.35,
        )
        collider_handle.visible = False

    glb_handle = None
    glb_path = Path(args.glb)
    if glb_path.exists():
        rx_pos90_wxyz = (0.70710678, 0.70710678, 0.0, 0.0)
        glb_handle = server.scene.add_glb(
            "/simready_overlays/parked_e2_pbr_mesh",
            glb_data=glb_path.read_bytes(),
            wxyz=rx_pos90_wxyz,
            position=(0.0, 0.0, 0.0),
        )
        glb_handle.visible = False

    with server.gui.add_folder("Hybrid SimReady Overlays"):
        show_esdf = server.gui.add_checkbox("Show 5cm Signed ESDF Contour", False)
        esdf_z = server.gui.add_slider("ESDF Slice Z (m)", -0.2, 4.0, 0.1, 0.5)
        show_col = server.gui.add_checkbox(
            "Show Static PhysX Collider (50k Wireframe)", False
        )
        show_glb = server.gui.add_checkbox("Show Parked E.2 PBR Mesh (Opt-In)", False)

    @show_esdf.on_update
    def _toggle_esdf(_):
        if esdf_handle is not None:
            esdf_handle.visible = show_esdf.value

    @esdf_z.on_update
    def _update_esdf_z(_):
        nonlocal esdf_handle
        if esdf_data is None:
            return
        pts = build_esdf_contour_points(*esdf_data, z_m=float(esdf_z.value))
        if len(pts) > 0:
            cols = np.full((len(pts), 3), (40, 240, 120), dtype=np.uint8)
            esdf_handle = server.scene.add_point_cloud(
                "/simready_overlays/esdf_contour",
                points=pts,
                colors=cols,
                point_size=0.06,
            )
            esdf_handle.visible = show_esdf.value

    @show_col.on_update
    def _toggle_col(_):
        if collider_handle is not None:
            collider_handle.visible = show_col.value

    @show_glb.on_update
    def _toggle_glb(_):
        if glb_handle is not None:
            glb_handle.visible = show_glb.value

    print(
        f"Hybrid SimReady 3DGS + PhysX/ESDF viewer listening on http://localhost:{args.port}"
    )
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
