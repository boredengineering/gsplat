# Multi-GPU Distributed vs. Single-GPU 3DGS Training Analysis

- **Date**: `2026-12-07`
- **Hardware Observed**:
  - **GPU 0**: NVIDIA RTX PRO 6000 Blackwell (~96 GB VRAM, 600 W TDP, `sm_120`, driving host display `Disp.A: On`)
  - **GPU 1**: NVIDIA GeForce RTX 5090 (~32 GB VRAM, 575 W TDP, `sm_120`, headless `Disp.A: Off` — **configured container default** via `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=1` in [`.devcontainer/devcontainer.json`](../../../.devcontainer/devcontainer.json))
  - **Interconnect (`nvidia-smi topo -m`)**: `PHB` (PCIe traversing the CPU host bridge; no NVLink)
- **Related Repo Files**:
  - [`gsplat/distributed.py`](../../../gsplat/distributed.py)
  - [`gsplat/rendering.py`](../../../gsplat/rendering.py)
  - [`gsplat/cuda/csrc/DistributedCollectives.cpp`](../../../gsplat/cuda/csrc/DistributedCollectives.cpp)
  - [`gsplat/cuda/csrc/Rendering.cpp`](../../../gsplat/cuda/csrc/Rendering.cpp)
  - [`examples/simple_trainer.py`](../../../examples/simple_trainer.py)
  - [`examples/benchmarks/basic_4gpus.sh`](../../../examples/benchmarks/basic_4gpus.sh)
  - [`examples/benchmarks/mcmc_4gpus.sh`](../../../examples/benchmarks/mcmc_4gpus.sh)

---

## 1. How `gsplat` Multi-GPU Training Works

[`examples/simple_trainer.py`](../../../examples/simple_trainer.py) launches through [`gsplat.distributed.cli`](../../../gsplat/distributed.py), which automatically inspects `torch.cuda.device_count()`:

- **Single-GPU**: When only one GPU is visible (e.g., `CUDA_VISIBLE_DEVICES=0` or `CUDA_VISIBLE_DEVICES=1`), `world_size = 1` and distributed collectives are bypassed.
- **Multi-GPU (NCCL)**: When multiple GPUs are visible (e.g., `CUDA_VISIBLE_DEVICES=0,1` or unset with `NVIDIA_VISIBLE_DEVICES=all`), `cli()` spawns one worker process per GPU with an NCCL default process group.

Training uses a hybrid **model-parallel (Gaussians) + data-parallel (cameras)** strategy:

1. **50/50 Gaussian Sharding**: Initial points are sliced evenly across ranks (`points[world_rank::world_size]` in [`examples/simple_trainer.py`](../../../examples/simple_trainer.py)), and each rank owns its own optimizer and densification state for its shard.
2. **Scaled Batch Size & Steps**: Each rank renders `batch_size` cameras per step (effective batch size `BS = batch_size * world_size`), scaling Adam learning rates by `sqrt(BS)`. Standard multi-GPU recipes pass `--steps_scaler 0.5` for 2 GPUs (or `0.25` for 4 GPUs, as in [`examples/benchmarks/basic_4gpus.sh`](../../../examples/benchmarks/basic_4gpus.sh)).
3. **Per-Step NCCL Collectives**: Inside [`gsplat/cuda/csrc/Rendering.cpp`](../../../gsplat/cuda/csrc/Rendering.cpp) and [`gsplat/cuda/csrc/DistributedCollectives.cpp`](../../../gsplat/cuda/csrc/DistributedCollectives.cpp):
   - **Seam A**: `all_gather` camera poses/intrinsics so each GPU projects its local Gaussians into all cameras.
   - **Seam B**: `all_to_all` projected 2D Gaussians across GPUs so each GPU rasterizes its own cameras against all Gaussians, with gradients scattered back during backward.

### Example 2-GPU Launch Command

```bash
CUDA_VISIBLE_DEVICES=0,1 python examples/simple_trainer.py default \
  --data_dir data/360_v2/garden \
  --data_factor 4 \
  --result_dir results/garden_2gpu \
  --steps_scaler 0.5 \
  --packed \
  --disable_viewer
```

> **Important**: Always pass `--packed` in multi-GPU runs so `all_to_all` only transfers visible projected Gaussians instead of full dense `[C, N]` tensors.

---

## 2. Constraints & Tradeoffs on This Dual-GPU Workstation

### 2.1 Hardware & Topology Constraints

| Factor | Impact on 2-GPU Distributed Training | Impact on 2× Independent Single-GPU Runs |
| :--- | :--- | :--- |
| **PCIe `PHB` Interconnect (no NVLink)** | Every forward + backward step pays PCIe/host-bridge latency for NCCL `all_to_all`. On small/medium scenes, comm overhead can offset compute speedup. | Zero cross-GPU traffic. |
| **Heterogeneous VRAM (96 GB vs. 32 GB)** | Equal 50/50 sharding means GPU 1 (32 GB) caps total scene capacity to ~64 GB combined — **less** than GPU 0 alone (96 GB). | GPU 0 can use the full 96 GB for massive scenes while GPU 1 concurrently runs up to 32 GB scenes. |
| **Heterogeneous Compute** | Synchronous per-step barriers pace training to the slower GPU on each iteration. | Each GPU runs independently at 100% utilization. |
| **Aggregate Throughput** | Speeds up one scene only if compute dominates PCIe transfer. | ~2× throughput across scenes, ablations, or hyperparameter sweeps. |

### 2.2 Software & Feature Restrictions in `distributed=True`

Enforced in [`gsplat/cuda/csrc/Rendering.cpp`](../../../gsplat/cuda/csrc/Rendering.cpp) and [`examples/simple_trainer.py`](../../../examples/simple_trainer.py):

- **Supported trainers**: Only [`examples/simple_trainer.py`](../../../examples/simple_trainer.py) (plus the `simple_viewer*.py` scripts) calls `gsplat.distributed.cli`. [`examples/simple_trainer_2dgs.py`](../../../examples/simple_trainer_2dgs.py), [`examples/av_trainer.py`](../../../examples/av_trainer.py), and [`examples/dynamic_surgical_trainer.py`](../../../examples/dynamic_surgical_trainer.py) are single-GPU only.
- **Unsupported rendering options when `distributed=True`**:
  - 3DGUT (`--with_ut`, `--with_eval3d`)
  - Non-pinhole camera models, lens distortion parameters, and rolling shutter
  - `--strategy.absgrad` (`absgrad=True`)
  - `--sparse_grad`
  - `--post_processing` (`bilateral_grid` and `ppisp`)
  - `return_normals=True`, `global_z_order=False`, `rays`, and `lidar_coeffs`
  - Interactive `viser` viewer (automatically disabled when `world_size > 1`)
- **`--save_ply` race/overwrite caveat**: In [`examples/simple_trainer.py`](../../../examples/simple_trainer.py), every rank exports its local half of the Gaussians to the same path (`point_cloud_{step}.ply`), overwriting each other and leaving only half the splats on disk. Checkpoints (`ckpt_{step}_rank0.pt`, `ckpt_{step}_rank1.pt`) *are* saved per rank and can be passed together to `--ckpt` for evaluation or merged into a complete `.ply`.

---

## 3. Empirical Benchmark Results (This Workstation)

Measured on `data/360_v2/garden` (`--data_factor 4`, `--cache_images`, 7k-equivalent camera views, ~2.6M total Gaussians):

| Configuration | Hardware / Transport | Train Time (`ellipse_time`) | Eval Frame Time | Peak VRAM / GPU | Total GS | PSNR / SSIM / LPIPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1-GPU (`bench_garden_default_7k`)** | GPU 0 (`RTX PRO 6000`) | **62.8 s** | **3.75 ms** | 3.91 GB | 2.60M | `26.24` / `0.813` / `0.146` |
| **1-GPU (`bench_garden_5090_7k`)** | GPU 1 (`RTX 5090`) | **67.2 s** | **3.53 ms** | 3.89 GB | 2.59M | `26.21` / `0.813` / `0.147` |
| **2-GPU Distributed (`bench_garden_2gpu_7keq`)** | GPU 0 + GPU 1 (`--steps_scaler 0.5 --packed`) | **91.6 s** (**1.46× slower**) | **20.5 ms** (**5.5× slower**) | 1.95 / 2.01 GB | 2.60M (1.28M + 1.32M) | `26.20` / `0.812` / `0.147` |

### Root Cause of the 2-GPU Slowdown (NCCL Probe)

Running `NCCL_DEBUG=INFO` with `torch.distributed.all_to_all_single` across GPU 0 and GPU 1 confirmed:

```text
NCCL INFO P2P is disabled between connected GPUs 0 and 1.
NCCL INFO Channel 00 : 0[0] -> 1[1] via SHM/direct/direct
```

| Transfer Size | `all_to_all_single` Latency | Effective Bandwidth |
| :---: | :---: | :---: |
| 4 MB | `1.21 ms` | `3.31 GB/s` |
| 16 MB | `4.66 ms` | `3.43 GB/s` |
| 64 MB | `18.67 ms` | `3.43 GB/s` |

Because direct GPU-to-GPU P2P is disabled between the RTX PRO 6000 and GeForce RTX 5090, NCCL routes every forward and backward `all_to_all` through host shared memory (`SHM`) at **~3.4 GB/s**. On Blackwell GPUs where a single rasterization step only takes ~9 ms of compute, ~17–20 ms of per-step SHM communication overhead makes 2-GPU distributed training **slower** than running on GPU 0 alone — even with `--packed` and `--steps_scaler 0.5`.

---

## 4. Decision Guide

- **Do NOT use 2-GPU distributed training for speed on this workstation**: With P2P disabled (`3.4 GB/s` SHM), distributed 3DGS is ~1.46× slower than GPU 0 alone and halves effective memory headroom to `2 × 32 GB = 64 GB` (vs. 96 GB on GPU 0).
- **Use Both GPUs via Independent Parallel Jobs (~2× real throughput)**:
  - GPU 0 (`62.8 s`) and GPU 1 (`67.2 s`) have nearly identical compute speed (~7% apart).
  - Run two scenes, two strategies (`default` vs. `mcmc`), or two post-processing/hyperparameter sweeps concurrently (`CUDA_VISIBLE_DEVICES=0` + `CUDA_VISIBLE_DEVICES=1`) with zero NCCL overhead and full feature support (3DGUT, PPISP, `bilateral_grid`, `absgrad`, `--save_ply`).
  - For very large multi-part captures, spatially split the scene into overlapping chunks, train one chunk per GPU independently, and merge `.ply` outputs.
- **Speed up a Single-Scene Run on 1 Blackwell GPU**:
  - Control Gaussian count with `mcmc --strategy.cap-max` (e.g., 1M–2M splats instead of letting `default` grow to 5M+ splats, where 30k steps on `garden` took `581.6 s`).
  - Use `--cache_images` and keep single-GPU native execution on GPU 0 (96 GB) or GPU 1 (32 GB).

