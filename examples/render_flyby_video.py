#!/usr/bin/env python3
"""Headless GPU Cinematic Flyby Video Renderer for gsplat 3DGS PLYs.

Consumes any nerfview/render_panel.py JSON camera path (from examples/simready_viewer.py
or pre-authored trajectories under camera_paths/*.json), renders frames on GPU via
gsplat.rasterization at 1080p60 or 4K60, and pipes directly into ffmpeg (H.264 CRF 16).
Supports optional side-by-side A/B PLY comparison (--compare_ply) and RGB+Depth split view."""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gsplat.exporter import load_ply_to_splats
from gsplat.rendering import rasterization


def load_splat_tensors(ply_path: Path, device: torch.device) -> dict:
    raw = load_ply_to_splats(str(ply_path))
    means = raw["means"].to(device=device, dtype=torch.float32)
    quats = F.normalize(raw["quats"].to(device=device, dtype=torch.float32), dim=-1)
    scales = raw["scales"].to(device=device, dtype=torch.float32).exp()
    opacities = raw["opacities"].to(device=device, dtype=torch.float32).sigmoid()
    colors = torch.cat(
        [
            raw["sh0"].to(device=device, dtype=torch.float32),
            raw["shN"].to(device=device, dtype=torch.float32),
        ],
        dim=-2,
    )
    sh_degree = int(math.sqrt(colors.shape[-2]) - 1)
    return {
        "means": means,
        "quats": quats,
        "scales": scales,
        "opacities": opacities,
        "colors": colors,
        "sh_degree": sh_degree,
    }


def extract_c2w_cv_and_fov(
    path_data: dict, fps_override: int | None
) -> tuple[list[np.ndarray], list[float], int]:
    """Read nerfview camera_path JSON (OpenGL c2w) and convert each frame to OpenCV c2w."""
    fps = int(fps_override if fps_override is not None else path_data.get("fps", 60))
    rx_pi = np.diag([1.0, -1.0, -1.0])

    # If exact pre-interpolated frames exist and fps matches, use them directly
    cam_path = path_data.get("camera_path", [])
    if cam_path and (fps_override is None or int(path_data.get("fps", fps)) == fps):
        c2ws_cv, fovs = [], []
        for fr in cam_path:
            T_gl = np.asarray(fr["camera_to_world"], dtype=np.float64).reshape(4, 4)
            T_cv = np.eye(4, dtype=np.float32)
            T_cv[:3, :3] = (T_gl[:3, :3] @ rx_pi).astype(np.float32)
            T_cv[:3, 3] = T_gl[:3, 3].astype(np.float32)
            c2ws_cv.append(T_cv)
            fovs.append(float(fr.get("fov", path_data.get("default_fov", 52.0))))
        return c2ws_cv, fovs, fps

    # Otherwise smoothly interpolate from keyframes
    kfs = path_data["keyframes"]
    default_tr = float(path_data.get("default_transition_sec", 2.0))
    is_cycle = bool(path_data.get("is_cycle", False))
    poses_gl = [np.asarray(k["matrix"], dtype=np.float64).reshape(4, 4) for k in kfs]
    fov_kfs = [float(k.get("fov", path_data.get("default_fov", 52.0))) for k in kfs]
    t_kf = [0.0]
    for i in range(len(kfs) - 1):
        tr = kfs[i].get("override_transition_sec")
        t_kf.append(t_kf[-1] + float(tr if tr is not None else default_tr))
    if is_cycle:
        tr = kfs[-1].get("override_transition_sec")
        t_kf.append(t_kf[-1] + float(tr if tr is not None else default_tr))
        poses_gl.append(poses_gl[0])
        fov_kfs.append(fov_kfs[0])
    t_kf_arr = np.asarray(t_kf, dtype=np.float64)
    total_sec = float(t_kf_arr[-1])
    num_frames = max(2, int(round(total_sec * fps)))

    bc = "periodic" if is_cycle else "clamped"
    cs_pos = CubicSpline(t_kf_arr, np.stack([T[:3, 3] for T in poses_gl]), bc_type=bc)
    cs_fov = CubicSpline(
        t_kf_arr, np.asarray(fov_kfs, dtype=np.float64), bc_type="natural"
    )
    slerp = Slerp(
        t_kf_arr, Rotation.from_matrix(np.stack([T[:3, :3] for T in poses_gl]))
    )

    t_eval = np.linspace(0.0, total_sec, num_frames, endpoint=not is_cycle)
    pos_e = cs_pos(t_eval)
    rot_e = slerp(t_eval).as_matrix()
    fov_e = cs_fov(t_eval)

    c2ws_cv, fovs = [], []
    for k in range(num_frames):
        T_cv = np.eye(4, dtype=np.float32)
        T_cv[:3, :3] = (rot_e[k] @ rx_pi).astype(np.float32)
        T_cv[:3, 3] = pos_e[k].astype(np.float32)
        c2ws_cv.append(T_cv)
        fovs.append(float(fov_e[k]))
    return c2ws_cv, fovs, fps


def fov_y_to_K(fov_y_deg: float, width: int, height: int) -> np.ndarray:
    fy = 0.5 * height / math.tan(0.5 * math.radians(fov_y_deg))
    return np.array(
        [[fy, 0.0, width * 0.5], [0.0, fy, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def render_frame(
    sp: dict,
    c2w_cv: np.ndarray,
    K_np: np.ndarray,
    width: int,
    height: int,
    near_plane: float,
    far_plane: float,
    rasterize_mode: str,
    device: torch.device,
    with_depth: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    vm = torch.linalg.inv(torch.from_numpy(c2w_cv).to(device))[None]
    K_t = torch.from_numpy(K_np).to(device)[None]
    r, a, _ = rasterization(
        means=sp["means"],
        quats=sp["quats"],
        scales=sp["scales"],
        opacities=sp["opacities"],
        colors=sp["colors"],
        viewmats=vm,
        Ks=K_t,
        width=width,
        height=height,
        sh_degree=sp["sh_degree"],
        near_plane=near_plane,
        far_plane=far_plane,
        render_mode="RGB+ED" if with_depth else "RGB",
        rasterize_mode=rasterize_mode,
        packed=False,
    )
    rgb_u8 = (r[0, ..., :3].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
    if not with_depth:
        return rgb_u8, None
    dep = r[0, ..., 3].cpu().numpy()
    alp = a[0, ..., 0].cpu().numpy()
    d_u8 = np.clip(dep / 45.0 * 255.0, 0, 255).astype(np.uint8)
    d_bgr = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
    d_bgr[alp < 0.2] = 0
    d_rgb = cv2.cvtColor(d_bgr, cv2.COLOR_BGR2RGB)
    return rgb_u8, d_rgb


def main() -> None:
    p = argparse.ArgumentParser(
        description="Headless GPU Cinematic Flyby Renderer for gsplat"
    )
    p.add_argument(
        "--ply",
        type=str,
        default="results/dji_0492_phase_c_plus/straus_gtc26_phase_c_plus_metric_enu.ply",
        help="Primary 3DGS PLY path (Metric ENU)",
    )
    p.add_argument(
        "--compare_ply",
        type=str,
        default=None,
        help="Optional second PLY for side-by-side left/right A/B video comparison",
    )
    p.add_argument("--left_label", type=str, default="BEFORE (F.0 Baseline)")
    p.add_argument("--right_label", type=str, default="AFTER (F.2 Polished)")
    p.add_argument(
        "--camera_path", type=str, required=True, help="nerfview camera_path JSON"
    )
    p.add_argument("--output", type=str, required=True, help="Output .mp4 file path")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--fps", type=int, default=None)
    p.add_argument("--near_plane", type=float, default=0.05)
    p.add_argument("--far_plane", type=float, default=500.0)
    p.add_argument(
        "--rasterize_mode",
        type=str,
        default="antialiased",
        choices=("classic", "antialiased"),
    )
    p.add_argument(
        "--split_depth",
        action="store_true",
        help="Split-screen RGB (left) + Depth (right)",
    )
    p.add_argument(
        "--crf", type=int, default=16, help="ffmpeg libx264 CRF quality (lower=sharper)"
    )
    p.add_argument(
        "--storyboard_out",
        type=str,
        default=None,
        help="Optional 8-frame JPG storyboard path",
    )
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    path_data = json.loads(Path(args.camera_path).read_text())
    c2ws_cv, fovs, fps = extract_c2w_cv_and_fov(path_data, args.fps)
    n_frames = len(c2ws_cv)

    sp_main = load_splat_tensors(Path(args.ply), device)
    sp_cmp = (
        load_splat_tensors(Path(args.compare_ply), device) if args.compare_ply else None
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    render_w = (
        args.width // 2 if (sp_cmp is not None or args.split_depth) else args.width
    )
    out_w = render_w * 2 if (sp_cmp is not None or args.split_depth) else render_w
    out_h = args.height

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{out_w}x{out_h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(args.crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(
        ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    assert proc.stdin is not None

    sb_indices = set(np.linspace(0, n_frames - 1, 8, dtype=int).tolist())
    sb_frames = []

    t_render = time.time()
    with torch.inference_mode():
        for i, (c2w_cv, fov_deg) in enumerate(zip(c2ws_cv, fovs)):
            K = fov_y_to_K(fov_deg, render_w, out_h)
            rgb, dep_rgb = render_frame(
                sp_main,
                c2w_cv,
                K,
                render_w,
                out_h,
                args.near_plane,
                args.far_plane,
                args.rasterize_mode,
                device,
                with_depth=args.split_depth,
            )
            if sp_cmp is not None:
                rgb_r, _ = render_frame(
                    sp_cmp,
                    c2w_cv,
                    K,
                    render_w,
                    out_h,
                    args.near_plane,
                    args.far_plane,
                    args.rasterize_mode,
                    device,
                    with_depth=False,
                )
                frame = np.hstack([rgb, rgb_r])
                cv2.rectangle(frame, (0, 0), (out_w, 34), (0, 0, 0), -1)
                cv2.putText(
                    frame,
                    args.left_label,
                    (14, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (230, 230, 230),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    args.right_label,
                    (render_w + 14, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (90, 255, 140),
                    2,
                    cv2.LINE_AA,
                )
            elif args.split_depth and dep_rgb is not None:
                frame = np.hstack([rgb, dep_rgb])
            else:
                frame = rgb

            proc.stdin.write(frame.tobytes())
            if args.storyboard_out and i in sb_indices:
                thumb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), (480, 270))
                cv2.rectangle(thumb, (0, 0), (480, 24), (0, 0, 0), -1)
                cv2.putText(
                    thumb,
                    f"Frame {i:04d}/{n_frames} (t={i/fps:.1f}s) | far={args.far_plane:.0f}m",
                    (8, 17),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                sb_frames.append(thumb)

    proc.stdin.close()
    ret = proc.wait()
    assert ret == 0, f"ffmpeg failed with exit code {ret}"
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    render_sec = time.time() - t_render

    if args.storyboard_out and len(sb_frames) == 8:
        grid = np.vstack([np.hstack(sb_frames[r : r + 4]) for r in (0, 4)])
        sb_path = Path(args.storyboard_out)
        sb_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(sb_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    mb = out_path.stat().st_size / (1024**2)
    print(
        f"Rendered {out_path.name}: {n_frames} frames ({out_w}x{out_h} @ {fps}fps, "
        f"far={args.far_plane:.0f}m, {args.rasterize_mode}) in {render_sec:.2f}s "
        f"({n_frames/render_sec:.1f} FPS incl. H.264 encode), {mb:.2f} MiB (total {time.time()-t0:.2f}s)"
    )


if __name__ == "__main__":
    main()
