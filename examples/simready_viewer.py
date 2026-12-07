#!/usr/bin/env python3
"""Interactive Tier A SimReady PBR + 3DGS + Signed ESDF Viewer on viser (:8080).

Loads our < 25 MB glTF 2.0 Y-up preview mesh with exact Rx(+90°) wxyz=(0.70710678, 0.70710678, 0, 0)
so it stands upright and co-registers 1:1 with Metric ENU +Z-up 3DGS splats and 5 cm signed ESDF slices,
with live HDR preset switching (viser 1.1.1 configure_environment_map) and a movable robot headlight."""

import argparse
import time
from pathlib import Path

import numpy as np
import viser


def main():
    p = argparse.ArgumentParser(description="Phase E SimReady PBR + ESDF viser viewer")
    p.add_argument(
        "--glb",
        type=str,
        default="results/dji_0492_phase_e_simready/straus_memorial_pbr_viser_preview.glb",
    )
    p.add_argument(
        "--esdf",
        type=str,
        default="results/dji_0492_phase_e_simready/physics/straus_esdf_5cm.npz",
    )
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args()

    server = viser.ViserServer(port=args.port, verbose=False)
    server.scene.set_up_direction("+z")
    server.scene.configure_environment_map(
        hdri="city", background=True, environment_intensity=1.0
    )

    glb_path = Path(args.glb)
    assert glb_path.exists(), f"Missing preview GLB: {glb_path}"
    # CRITICAL: glTF 2.0 is Y-up (exported via Rx(-90°) from ENU Z-up); apply Rx(+90°) so it stands upright in viser +Z-up!
    rx_pos90_wxyz = (0.70710678, 0.70710678, 0.0, 0.0)
    mesh_handle = server.scene.add_glb(
        "/memorial_pbr",
        glb_data=glb_path.read_bytes(),
        wxyz=rx_pos90_wxyz,
        position=(0.0, 0.0, 0.0),
    )

    headlight = server.scene.add_light_point(
        "/robot_headlight",
        color=(245, 248, 255),
        intensity=0.0,
        distance=30.0,
        position=(-12.5, -1.0, 1.4),
    )

    # Optional 5 cm ESDF obstacle boundary point cloud at Z = +0.5 m
    esdf_handle = None
    esdf_path = Path(args.esdf)
    if esdf_path.exists():
        ed = np.load(esdf_path)
        esdf = ed["esdf_m"]
        orig = ed["origin_enu_m"]
        vox = float(ed["voxel_size_m"])
        kz = int(round((0.50 - orig[2]) / vox))
        sl = esdf[:, :, kz]
        boundary = np.argwhere((sl >= -0.06) & (sl <= 0.06))
        if len(boundary) > 0:
            pts = np.stack(
                [
                    orig[0] + (boundary[:, 0] + 0.5) * vox,
                    orig[1] + (boundary[:, 1] + 0.5) * vox,
                    np.full(len(boundary), 0.55, dtype=np.float32),
                ],
                axis=1,
            ).astype(np.float32)
            cols = np.full((len(pts), 3), (40, 240, 120), dtype=np.uint8)
            esdf_handle = server.scene.add_point_cloud(
                "/esdf_contour_z05m", points=pts, colors=cols, point_size=0.06
            )
            esdf_handle.visible = False

    with server.gui.add_folder("SimReady Lighting & Overlays"):
        hdri_dd = server.gui.add_dropdown(
            "HDR Preset",
            options=(
                "city",
                "dawn",
                "sunset",
                "night",
                "park",
                "studio",
                "warehouse",
            ),
            initial_value="city",
        )
        env_int = server.gui.add_slider("Env Intensity", 0.05, 2.5, 0.05, 1.0)
        head_int = server.gui.add_slider("Robot Headlight", 0.0, 250.0, 5.0, 0.0)
        show_mesh = server.gui.add_checkbox("Show PBR Mesh", True)
        show_esdf = server.gui.add_checkbox("Show 5cm ESDF Contour (Z=0.5m)", False)

    @hdri_dd.on_update
    @env_int.on_update
    def _update_env(_):
        server.scene.configure_environment_map(
            hdri=hdri_dd.value,
            background=True,
            environment_intensity=env_int.value,
        )

    @head_int.on_update
    def _update_head(_):
        headlight.intensity = head_int.value

    @show_mesh.on_update
    def _toggle_mesh(_):
        mesh_handle.visible = show_mesh.value

    @show_esdf.on_update
    def _toggle_esdf(_):
        if esdf_handle is not None:
            esdf_handle.visible = show_esdf.value

    print(
        f"SimReady viser viewer listening on http://localhost:{args.port} (loaded {glb_path.name})"
    )
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
