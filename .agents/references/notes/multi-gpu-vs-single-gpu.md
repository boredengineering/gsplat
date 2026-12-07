# Multi-GPU Distributed vs. Single-GPU 3DGS Training Analysis

- **Date**: `2026-12-07`
- **Hardware Observed**:
  - **GPU 0**: NVIDIA RTX PRO 6000 Blackwell (~96 GB VRAM, 600 W TDP, `sm_120`)
  - **GPU 1**: NVIDIA GeForce RTX 5090 (~32 GB VRAM, 575 W TDP, `sm_120`)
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

## 3. Decision Guide

- **Default to Single-GPU (or 2× Parallel Single-GPU Jobs)** for:
  - Standard scenes (<1–2M Gaussians), ablations, multi-scene benchmarks, or parameter sweeps.
  - Any workflow needing 3DGUT (`--with_ut`/`--with_eval3d`), distorted cameras, PPISP/bilateral-grid post-processing, `absgrad`, live `viser` viewing, or direct `--save_ply`.
  - Very large scenes (>64 GB VRAM) — run on GPU 0 (96 GB) alone.
- **Use 2-GPU Distributed (`CUDA_VISIBLE_DEVICES=0,1 --packed --steps_scaler 0.5`)** when:
  - You need faster wall-clock iteration on a **single**, compute-heavy **pinhole** 3DGS scene (high resolution / many views / millions of splats) whose per-rank memory fits comfortably within the 32 GB ceiling of GPU 1.
  - *(Open follow-up: run a controlled 1-GPU vs. 2-GPU wall-clock and PSNR benchmark on a high-res scene, and check whether NCCL P2P over `PHB` between RTX PRO 6000 and RTX 5090 works cleanly or needs `NCCL_P2P_DISABLE=1`.)*
