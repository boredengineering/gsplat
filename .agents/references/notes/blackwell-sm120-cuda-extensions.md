# Blackwell (`sm_120`) CUDA Extension Architecture Analysis & Fix Guide

- **Date**: `2026-12-06`
- **Hardware Verified**: NVIDIA RTX PRO 6000 Blackwell Workstation Edition (98 GB, `sm_120`), NVIDIA GeForce RTX 5090 (32 GB, `sm_120`)
- **Runtime Stack**: CUDA `12.8.1`, PyTorch `2.9.1+cu128`, `torchvision==0.24.1+cu128`, Python `3.11`
- **Related Repo Files**:
  - [`.devcontainer/Dockerfile`](../../../.devcontainer/Dockerfile)
  - [`.devcontainer/devcontainer.json`](../../../.devcontainer/devcontainer.json)
  - [`examples/requirements.txt`](../../../examples/requirements.txt)
  - [`gsplat/losses.py`](../../../gsplat/losses.py)
  - [`gsplat/cuda/csrc/RelocationCUDA.cu`](../../../gsplat/cuda/csrc/RelocationCUDA.cu)

---

## 1. Problem Summary

Although core `gsplat` CUDA extensions and `ppisp` compile and execute cleanly on Blackwell (`sm_120`), two third-party CUDA extensions installed in Layer 3 of [`.devcontainer/Dockerfile`](../../../.devcontainer/Dockerfile) — **`fused-ssim`** and **`fused-bilagrid`** — fail immediately at runtime with:

```text
torch.AcceleratorError: CUDA error: no kernel image is available for execution on the device
```

Because [`gsplat/losses.py`](../../../gsplat/losses.py) calls `fused_ssim` automatically whenever it is importable (and catches only `ImportError` and `NotImplementedError`, not `torch.AcceleratorError`), [`examples/simple_trainer.py`](../../../examples/simple_trainer.py) crashes on training step 0. Any run using `--post_processing bilateral_grid` hits the same crash in `fused_bilagrid`.

---

## 2. Empirical Evidence (`cuobjdump` & GPU Smoke Matrix)

Inspecting installed `.so` binaries with `cuobjdump --list-elf` / `--list-ptx` and running forward + backward passes under `CUDA_LAUNCH_BLOCKING=1` produced the following breakdown:

| Component | Compiled Targets (`cuobjdump`) | PTX Included? | GPU Fwd/Bwd (`sm_120`) | Build Mechanism |
| :--- | :--- | :---: | :---: | :--- |
| `gsplat_cuda.so` (+ `geometry`, `sensors`, `experimental`) | `sm_120` | No (native cubin) | PASS | Runtime JIT into `TORCH_EXTENSIONS_DIR` (`TORCH_CUDA_ARCH_LIST="12.0"`) |
| `nerfacc_cuda.so` | `sm_120` | No (native cubin) | PASS | Runtime JIT (`TORCH_CUDA_ARCH_LIST="12.0"`) |
| `ppisp_cuda.*.so` (`v1.2.1`) | `sm_120` | No (native cubin) | PASS | `docker build` honors `TORCH_CUDA_ARCH_LIST="12.0"` |
| `cupy` | Runtime NVRTC | N/A | PASS | NVRTC |
| `fused_ssim_cuda.*.so` (`a7c48d6d`) | `sm_75`, `sm_80`, `sm_89` | **No** | **FAIL** (`cudaErrorNoKernelImageForDevice`) | `docker build` (GPU absent) |
| `fused_bilagrid_cuda.*.so` (`49f0ef06`) | `sm_75`, `sm_80`, `sm_89` | **No** | **FAIL** (`cudaErrorNoKernelImageForDevice`) | `docker build` (GPU absent) |

> **Why preflight checks missed this**: Both Layer 3 of [`.devcontainer/Dockerfile`](../../../.devcontainer/Dockerfile) and `postStartCommand` in [`.devcontainer/devcontainer.json`](../../../.devcontainer/devcontainer.json) only executed `import fused_ssim, fused_bilagrid` on CPU, which succeeds even when the shared library contains zero `sm_120` or PTX device code.

---

## 3. Root Cause Analysis (Primary Source Inspection)

During `docker build`, no NVIDIA GPU is attached to the build container, so `torch.cuda.is_available()` is `False`. Both upstream `setup.py` scripts diverge from PyTorch's standard `TORCH_CUDA_ARCH_LIST` convention:

### 3.1 `rahul-goel/fused-ssim` (Pinned `a7c48d6d` & Current `main`)

In [`rahul-goel/fused-ssim/setup.py`](https://github.com/rahul-goel/fused-ssim/blob/a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38/setup.py):

1. It **completely ignores `TORCH_CUDA_ARCH_LIST`**.
2. Instead, it checks a non-standard environment variable **`CUDA_ARCHITECTURES`** (expecting semicolon-separated integer compute capabilities without dots, e.g., `CUDA_ARCHITECTURES="120"` → `-gencode=arch=compute_120,code=sm_120`).
3. If `CUDA_ARCHITECTURES` is unset, it attempts `torch.cuda.get_device_capability(torch.cuda.current_device())`.
4. When that fails (as in GPU-less `docker build`), it falls back to a hardcoded list lacking both `sm_120` and PTX:
   ```python
   fallback_archs = [
       "-gencode=arch=compute_75,code=sm_75",
       "-gencode=arch=compute_80,code=sm_80",
       "-gencode=arch=compute_89,code=sm_89",
   ]
   ```

### 3.2 `harry7557558/fused-bilagrid` (Pinned `49f0ef06` vs. Upstream `main` `3bd774b6`)

- **At pinned commit `49f0ef06`** (referenced in [`examples/requirements.txt`](../../../examples/requirements.txt)):
  - `setup.py` reads **neither** `TORCH_CUDA_ARCH_LIST` **nor** `CUDA_ARCHITECTURES`.
  - When `torch.cuda.is_available()` is `False` during `docker build`, it falls back to `[sm_75, sm_80, sm_89]` only (no `sm_120`, no PTX).
- **At upstream `main` (`3bd774b6`, Feb 2026)**:
  - Upstream added `-gencode=arch=compute_120,code=sm_120` directly to `fallback_archs` in [`harry7557558/fused-bilagrid/setup.py`](https://github.com/harry7557558/fused-bilagrid/blob/main/setup.py) alongside CUDA stream correctness and error checking (`9688e578`), while keeping `BilateralGrid`, `slice`, and `total_variation_loss` API-compatible.

---

## 4. What Other Developers & Upstream Are Doing

Survey of GitHub issues/PRs across `nerfstudio-project/gsplat`, `rahul-goel/fused-ssim`, and `harry7557558/fused-bilagrid`:

1. **Rebuilding from source on a GPU-attached host/container (`--no-build-isolation --no-deps --force-reinstall`)**:
   - The most common community workaround for RTX 50-series / Blackwell (`gsplat` issues `#779`, `#855`, `#1053`): running `pip install --no-build-isolation --no-deps` on the target GPU machine lets both `setup.py` scripts detect `torch.cuda.get_device_capability(0) == (12, 0)` and pass `-arch=sm_120`.
2. **Setting `CUDA_ARCHITECTURES="120"` during Docker/CI builds**:
   - Required specifically for `fused-ssim` whenever building inside a GPU-less `docker build` image, because `TORCH_CUDA_ARCH_LIST="12.0"` is ignored by `fused-ssim/setup.py`.
3. **Upgrading `fused-bilagrid` past `49f0ef06` (to `3bd774b6` / `main`)**:
   - Upstream `fused-bilagrid` fixed GPU-less Blackwell builds by adding `-gencode=arch=compute_120,code=sm_120` directly to `fallback_archs` (and fixing CUDA stream selection).
4. **Temporarily uninstalling `fused-ssim` (fallback path)**:
   - Some developers skip `fused-ssim` altogether; [`gsplat/losses.py`](../../../gsplat/losses.py) automatically falls back to `torch_ssim_loss` when `fused_ssim` is not importable, at the cost of slower SSIM computation.
5. **Related Blackwell / High-Gaussian-Count `gsplat` Findings (Watchlist)**:
   - **`gsplat` PR `#1054`** (*Expand intersection offsets to 64-bit*): Already merged into this checkout (`28e794ca`), preventing `int32` overflow at high Gaussian counts.
   - **`gsplat` Issue `#1040` / PR `#1060`** (*MCMC relocation under `-use_fast_math`*): [`gsplat/cuda/csrc/RelocationCUDA.cu`](../../../gsplat/cuda/csrc/RelocationCUDA.cu) (line 70) currently computes `pow(-1.0f, k)` under `--use_fast_math`, which can produce `NaN` scales during `simple_trainer.py mcmc` relocations on Blackwell (reported on RTX PRO 6000 Blackwell). Keep an eye on PR `#1060` (or prefer `default` strategy until patched) for large MCMC runs.

---

## 5. Recommended Fix Plan

### Fix A — Immediate Runtime Fix Inside the Running Container (Zero Image Rebuild)

Because both Blackwell GPUs are visible inside the running devcontainer (`torch.cuda.is_available() == True`), rebuilding both extensions with `--no-build-isolation --no-deps --reinstall` compiles native `sm_120` cubins in ~30 seconds without touching `torch==2.9.1+cu128`:

```bash
CUDA_ARCHITECTURES="120" TORCH_CUDA_ARCH_LIST="12.0" uv pip install \
  --python /opt/venv/bin/python \
  --no-build-isolation --no-deps --reinstall --no-cache \
  "git+https://github.com/rahul-goel/fused-ssim@a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38" \
  "git+https://github.com/harry7557558/fused-bilagrid@49f0ef06c9f81810fb9b5dd9027cf1844950cc16"
```

### Fix B — Permanent DevContainer Fix (Survives `docker build` Without GPUs)

In [`.devcontainer/Dockerfile`](../../../.devcontainer/Dockerfile) (requires user approval before modifying `.devcontainer/`):

1. Add **`CUDA_ARCHITECTURES="120"`** to the top-level `ENV` block next to `TORCH_CUDA_ARCH_LIST="12.0"` (and mirror in [`.devcontainer/devcontainer.json`](../../../.devcontainer/devcontainer.json) `containerEnv`). This fixes `fused-ssim` natively at `docker build` time.
2. For **`fused-bilagrid`** during GPU-less `docker build`, choose one of:
   - **Option 1 (Cleanest)**: Bump `fused-bilagrid` to commit `3bd774b6` (which already includes `sm_120` in `fallback_archs` and fixes CUDA stream selection), either in `Dockerfile` override or [`examples/requirements.txt`](../../../examples/requirements.txt).
   - **Option 2 (Keep pinned `49f0ef06`)**: Add a `postCreateCommand` / `postStartCommand` check that inspects `cuobjdump --list-elf` for `sm_120` and rebuilds `fused-bilagrid` once on container startup when GPUs are attached.
3. **Harden Layer 3 & `postStartCommand` Verification**:
   - In `Dockerfile` Layer 3 (GPU-less build), assert via `cuobjdump --list-elf` that `fused_ssim_cuda*.so`, `fused_bilagrid_cuda*.so`, and `ppisp_cuda*.so` all contain `sm_120` cubins — catching missing-arch regressions at image build time instead of training step 0.
   - In `postStartCommand` (GPU-attached runtime) and the [`setup-gsplat`](../../../skills/user/setup-gsplat/SKILL.md) / [`dev-container`](../../../skills/developer/dev-container/SKILL.md) skills, add a 1-second CUDA smoke execution for `gsplat.rasterization`, `fused_ssim`, `fused_bilagrid`, and `ppisp` instead of import-only checks.

### Fix C — Verification Command After Applying Fix A or B

```bash
CUDA_LAUNCH_BLOCKING=1 python3 -c "
import torch
from gsplat import rasterization
from gsplat.losses import ssim_loss
import fused_bilagrid

dev = 'cuda:0'
a = torch.rand(1, 3, 64, 64, device=dev, requires_grad=True)
b = torch.rand(1, 3, 64, 64, device=dev)
ssim_loss(a, b).backward()

bg = fused_bilagrid.BilateralGrid(1, 16, 16, 8).to(dev)
rgb = torch.rand(1, 32, 32, 3, device=dev)
xy = torch.rand(1, 32, 32, 2, device=dev)
fused_bilagrid.slice(bg, xy, rgb, torch.zeros(1, dtype=torch.long, device=dev))['rgb'].sum().backward()
torch.cuda.synchronize()
print('sm_120 smoke check PASSED for ssim_loss + fused_bilagrid')
"
```
