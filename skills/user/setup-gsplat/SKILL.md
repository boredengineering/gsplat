---
name: setup-gsplat
description: Onboards and verifies a gsplat Blackwell CUDA 12.8 development checkout inside the Tier 1 devcontainer, checking PyTorch 2.9.1+cu128 ABI, editable pure-JIT install, ccache/torch_extensions caches, pre-commit hook, dataset/media mounts, and multi-assistant MCP configuration. Use when opening a fresh checkout, verifying environment readiness, or diagnosing broken editable installs or missing MCP configs. Do not use for training runs or editing CUDA kernels.
allowed-tools: Read Bash(bash .devcontainer/init_agent_workspace.sh*) Bash(bash bootstrap.sh) Bash(python3 .devcontainer/test_port_configuration.py*) Bash(nvidia-smi *) Bash(nvcc --version) Bash(ccache *) Bash(uv pip *)
---

# Setup gsplat Development Workspace

Bootstraps and verifies a ready-to-develop `gsplat` workspace on **NVIDIA Blackwell (`sm_120`)** with **CUDA 12.8** and **PyTorch `2.9.1+cu128`**.

## Authoritative Documentation Check

Before running mutations, inspect:
- [`.devcontainer/devcontainer.json`](../../../.devcontainer/devcontainer.json)
- [`docs/DEV.md`](../../../docs/DEV.md)
- [`bootstrap.sh`](../../../bootstrap.sh)
- [`AGENTS.md`](../../../AGENTS.md)

## Read-Only Preflight

Check hardware, toolchain, ABI, editable package origin, and `sm_120` CUDA kernel execution (not just CPU imports!) without mutating tracked files:
```bash
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true
nvcc --version | tail -n 1 || true
python3 .devcontainer/test_port_configuration.py
(cd / && CUDA_LAUNCH_BLOCKING=1 python -c "import importlib.util, torch, fused_ssim, fused_bilagrid, ppisp, pycolmap, cv2, pytest; from gsplat.losses import ssim_loss; spec = importlib.util.find_spec('gsplat'); print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'gsplat_origin:', spec.origin if spec else None); dev='cuda:0'; a=torch.rand(1,3,64,64,device=dev,requires_grad=True); b=torch.rand(1,3,64,64,device=dev); ssim_loss(a,b).backward(); bg=fused_bilagrid.BilateralGrid(1,16,16,8).to(dev); fused_bilagrid.slice(bg, torch.rand(1,32,32,2,device=dev), torch.rand(1,32,32,3,device=dev), torch.zeros(1,dtype=torch.long,device=dev))['rgb'].sum().backward(); torch.cuda.synchronize(); print('sm_120 CUDA smoke check: OK')")
```

Check symlink health and local mounts:
```bash
readlink .agent .claude/skills
ls -ld /datasets /media/3dgs /models /eval /outputs /root/.cache/torch_extensions /root/.cache/ccache 2>/dev/null || true
```

## Explicit User Confirmation

- Ask before running `uv pip install` commands that alter installed Python packages or before editing [`.devcontainer/`](../../../.devcontainer/) files.
- Running `bash .devcontainer/init_agent_workspace.sh` is idempotent and non-destructive to tracked files.

## Execution Steps

### 1. Bootstrap `.agents/` Topology & Multi-Assistant MCP Fan-Out
```bash
bash .devcontainer/init_agent_workspace.sh
```

### 2. Verify or Rebind Pure-JIT Editable Install (Only if `gsplat` Origin Is Missing or Outside Checkout)
If `importlib.util.find_spec('gsplat')` is `None` or points outside the current repository checkout, ask for confirmation and run:
```bash
BUILD_NO_CUDA=1 uv pip install --python /opt/venv/bin/python --no-build-isolation --no-deps -e .
```
Never omit `BUILD_NO_CUDA=1` unless an explicit ahead-of-time wheel build was requested, and never omit `--no-deps` (to avoid downgrading pinned `torch==2.9.1+cu128`).

### 3. Install Pre-Commit Formatting Hook (Optional)
If `.git/hooks/pre-commit` is not linked to [`lint/format-code.sh`](../../../lint/format-code.sh), ask before running:
```bash
bash bootstrap.sh
```

## Verification Evidence

Stop once all readiness checks pass and report:
1. GPU model, `nvcc` version, `torch.__version__` (`2.9.1+cu128`), and `torch.cuda.is_available()`.
2. Editable `gsplat` origin resolving inside the current repository checkout.
3. `python3 .devcontainer/test_port_configuration.py` (`OK`).
4. Relative symlink health (`.agent`, `.claude/skills`, `.agents/skills/*`) and MCP registration across Antigravity/Gemini CLI, VS Code, Cursor, Claude Code, and Codex.
