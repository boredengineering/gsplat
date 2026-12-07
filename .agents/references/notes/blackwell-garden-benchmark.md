# Empirical Benchmark Note: Blackwell (`sm_120`) Mip-NeRF 360 `garden` Validation

- **Date (UTC)**: `2026-12-07`
- **Plan Reference**: [`blackwell-benchmark-and-media-3dgs-plan.md`](../plans/blackwell-benchmark-and-media-3dgs-plan.md)
- **Extension Build Reference**: [`blackwell-sm120-cuda-extensions.md`](blackwell-sm120-cuda-extensions.md)
- **Primary Reference Baseline**: [`EXPLORATION.md`](../../../EXPLORATION.md) (`garden`, `data_factor=4`, `default` strategy)
- **Toolchain**: PyTorch `2.9.1+cu128`, CUDA `12.8`, `TORCH_CUDA_ARCH_LIST="12.0"`, `CUDA_ARCHITECTURES="120"`, `fused_ssim`, `fused_bilagrid`, `ppisp`
- **Storage Topology**: `/mnt/models_fast/gsplat/{data,results}` (2.5 TB free NVMe) symlinked at repo root via `gsplat_3dgs`, `data`, and `results` (total footprint for `garden` dataset + 5 benchmark runs: `9.2 GB`).

---

## Hardware

| Device | GPU | VRAM | Architecture |
| :--- | :--- | ---: | :--- |
| `cuda:0` | NVIDIA RTX PRO 6000 Blackwell Workstation Edition | 97,887 MiB | `sm_120` |
| `cuda:1` | NVIDIA GeForce RTX 5090 | 32,607 MiB | `sm_120` |

---

## Results Matrix (`Mip-NeRF 360 / garden`, `data_factor=4`, `--cache_images`)

| Run ID | GPU | Step | Train Time | ms/step | Render (ms/img) | Peak VRAM | #GS | PSNR (dB) | SSIM | LPIPS | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `garden_default_7k` | RTX PRO 6000 (`cuda:0`) | 7,000 / 7,000 | 62.76 s | 8.97 | 3.75 (~266 FPS) | 3.91 GB | 2.60M | 26.24 | 0.8133 | 0.146 | PASS |
| `garden_5090_7k` | RTX 5090 (`cuda:1`) | 7,000 / 7,000 | 67.16 s | 9.59 | 3.53 (~284 FPS) | 3.89 GB | 2.59M | 26.21 | 0.8129 | 0.147 | PASS |
| `garden_default_30k` *(mid)* | RTX PRO 6000 (`cuda:0`) | 7,000 / 30,000 | 80.20 s | 11.46 | 5.78 (~173 FPS) | 5.89 GB | 3.98M | 26.59 | 0.8383 | 0.118 | PASS |
| `garden_default_30k` *(final)* | RTX PRO 6000 (`cuda:0`) | 30,000 / 30,000 | 581.63 s | 19.39 | 6.91 (~145 FPS) | 7.46 GB | 5.05M | **27.72** | **0.8714** | **0.071** | PASS |
| `garden_bilagrid_7k` | RTX PRO 6000 (`cuda:0`) | 7,000 / 7,000 | 76.47 s | 10.92 | 3.96 (~252 FPS) | 4.07 GB | 2.67M | 24.97* | 0.8153 | 0.145 | PASS |
| `garden_ppisp_7k` | RTX PRO 6000 (`cuda:0`) | 7,000 / 7,000 | 53.45 s | 7.64 | 4.06 (~246 FPS) | 3.47 GB | 2.33M | 26.18 | 0.8049 | 0.160 | PASS |
| *Reference (`EXPLORATION.md`)* | *TITAN RTX* | *7,000 / 30,000* | *427 s* | *61.0* | *21.0 (~48 FPS)* | *7.54 GB* | *4.46M* | *26.29* | *0.8332* | *0.123* | *Ref* |

*\*Note on `garden_bilagrid_7k` raw PSNR: per-image bilateral grids are fit only to training cameras (`test_every=8` held-out cameras have no per-view bilateral grid), so raw uncorrected eval PSNR drops slightly while SSIM (`0.8153`) and LPIPS (`0.145`) remain strong. Pass `--use_color_correction_metric` if evaluating color-corrected `cc_*` metrics.*

---

## Key Observations

1. **Speedup & Stability on Blackwell `sm_120`**:
   - Zero CUDA errors, zero `NaN` losses/gradients across all 5 runs (`gsplat` core rasterizer, `fused_ssim`, `fused_bilagrid`, and `ppisp`).
   - At the apples-to-apples 7k checkpoint of a 30k schedule (`garden_default_30k` @ 7k), the RTX PRO 6000 Blackwell trains in **80.2 s** vs. **427 s** on TITAN RTX (~**5.3× faster**) while exceeding the `EXPLORATION.md` reference on every metric (`PSNR 26.59` vs. `26.29`, `SSIM 0.8383` vs. `0.8332`, `LPIPS 0.118` vs. `0.123`).
   - Full 30k convergence completes in **9m 42s** (`581.6 s`), reaching **27.72 dB PSNR / 0.8714 SSIM / 0.071 LPIPS** at **5.05M Gaussians** and **7.46 GB** peak VRAM (~145 FPS render).
2. **`max_steps=7000` vs. `max_steps=30000` LR Decay Effect**:
   - In [`examples/simple_trainer.py`](../../../examples/simple_trainer.py), `means` learning rate decays exponentially over `max_steps`. Setting `--max_steps 7000` decays the LR 4.3× faster than a 30k run, producing fewer Gaussians (2.60M vs. 3.98M) and slightly lower SSIM (`0.8133` vs. `0.8383`) at step 7k.
3. **Cross-GPU Blackwell Comparison (`RTX PRO 6000` vs. `RTX 5090`)**:
   - Both GPUs matched quantitatively within noise (`26.24` vs. `26.21` dB PSNR, `0.8133` vs. `0.8129` SSIM). Training throughput was 62.76 s on RTX PRO 6000 vs. 67.16 s on RTX 5090 (7% delta, with RTX 5090 running concurrently alongside `garden_default_30k`), and eval render speed was 3.53 ms/img (~284 FPS) on RTX 5090 vs. 3.75 ms/img (~266 FPS) on RTX PRO 6000.
4. **Post-Processing Extensions (`fused_bilagrid` & `ppisp`)**:
   - `fused_bilagrid` (`--post_processing bilateral_grid --bilateral_grid_fused`) trained cleanly in `76.5 s` (`4.07 GB` VRAM) with zero kernel issues.
   - `ppisp` (`--post_processing ppisp --ppisp_controller_activation_num_steps 5000`) trained cleanly in `53.5 s` (`3.47 GB` VRAM), generalized to held-out views (`26.18 dB` PSNR), and exported `results/bench_garden_ppisp_7k/ppisp_reports/camera_1_ppisp_report.pdf`.
5. **PLY Export & Viewer Path Verification**:
   - `results/bench_garden_default_30k/ply/point_cloud_29999.ply` (`1.11 GiB`, `5,046,712` vertices, `59` float32 properties, exact byte length) passed finite-value verification across `xyz`, `opacity`, `scales`, and `rots`.
   - Loaded and rendered cleanly via [`examples/simple_viewer.py`](../../../examples/simple_viewer.py)'s exact `load_ply_to_splats` + `GaussianScene.from_splats` + `rasterization` path (`N=5,046,712`, `sh_degree=3`, finite `640×480` RGB output).
