---
name: dev-container
description: Manages the Tier 1 Blackwell CUDA 12.8 gsplat devcontainer lifecycle, persistent JIT/ccache volumes, host-network port policy, PyTorch ABI checks, and multi-assistant MCP workspace initialization. Use when inspecting, initializing, or troubleshooting the container environment, CUDA/nvcc/ccache paths, port-forwarding settings, or running init_agent_workspace.sh. Do not use for writing CUDA kernels or creating git commits.
allowed-tools: Read Bash(nvidia-smi *) Bash(nvcc --version) Bash(ccache *) Bash(bash .devcontainer/init_agent_workspace.sh*) Bash(python3 .devcontainer/test_port_configuration.py*) Bash(df -h *)
---

# Dev Container & Workspace Lifecycle (`Tier 1` — CUDA C++ `nvcc`)

Manages the containerized runtime defined in [`.devcontainer/devcontainer.json`](../../../.devcontainer/devcontainer.json) and [`.devcontainer/Dockerfile`](../../../.devcontainer/Dockerfile).

## Authoritative Documentation Check

Inspect [`.devcontainer/devcontainer.json`](../../../.devcontainer/devcontainer.json), [`.devcontainer/Dockerfile`](../../../.devcontainer/Dockerfile), and [`.devcontainer/test_port_configuration.py`](../../../.devcontainer/test_port_configuration.py) before modifying runtime state.

## Read-Only Preflight

Run a non-destructive probe of the container environment:
```bash
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true
nvcc --version | tail -n 1 || true
ccache --show-stats || true
python3 .devcontainer/test_port_configuration.py
```

Verify the pinned Blackwell ABI, editable `gsplat` origin, and actual `sm_120` CUDA kernel execution (imports alone do not catch missing `sm_120` cubins):
```bash
(cd / && CUDA_LAUNCH_BLOCKING=1 python -c "import importlib.util, os, torch, fused_ssim, fused_bilagrid, ppisp, pycolmap, cv2, pytest; from gsplat.losses import ssim_loss; repo = os.environ.get('GSPLAT_REPO', ''); spec = importlib.util.find_spec('gsplat'); print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'gsplat_origin:', spec.origin if spec else None, 'repo:', repo); dev='cuda:0'; a=torch.rand(1,3,64,64,device=dev,requires_grad=True); b=torch.rand(1,3,64,64,device=dev); ssim_loss(a,b).backward(); bg=fused_bilagrid.BilateralGrid(1,16,16,8).to(dev); fused_bilagrid.slice(bg, torch.rand(1,32,32,2,device=dev), torch.rand(1,32,32,3,device=dev), torch.zeros(1,dtype=torch.long,device=dev))['rgb'].sum().backward(); torch.cuda.synchronize(); print('sm_120 CUDA smoke check: OK')")
```

## Operational Invariants

- **Host-Network Tunnel Suppression**: `--network=host` exposes `:8080` (`viser`) and `:6006` (TensorBoard) directly on the host. Keep `"forwardPorts": []`, `"otherPortsAttributes": {"onAutoForward": "ignore"}`, `"remote.autoForwardPorts": false`, and `"remote.restoreForwardedPorts": false` (verified by [`.devcontainer/test_port_configuration.py`](../../../.devcontainer/test_port_configuration.py)). Avoid `:5555` (VS Code) and `:8000` (local inference servers).
- **Pure-JIT Editable Install**: Always use `BUILD_NO_CUDA=1 uv pip install --python /opt/venv/bin/python --no-build-isolation --no-deps -e .` so CUDA extensions compile incrementally into `TORCH_EXTENSIONS_DIR` (`gsplat-cu128-pt291`) instead of triggering full `pip` rebuilds.
- **Blackwell `sm_120` Build Env**: Keep both `TORCH_CUDA_ARCH_LIST="12.0"` (for PyTorch/gsplat/ppisp) **and** `CUDA_ARCHITECTURES="120"` (for `fused-ssim`, which ignores `TORCH_CUDA_ARCH_LIST`) set during builds.
- **Pinned Torch ABI**: Never upgrade or downgrade `torch==2.9.1+cu128` / `torchvision==0.24.1+cu128` after compiling `fused_ssim`, `fused_bilagrid`, and `ppisp`.
- **Host Ownership Hygiene**: When creating or editing repo files as `root` inside the container, restore ownership to match the repository root (`stat -c '%u:%g' .`) before handing back to the host.

## Explicit User Confirmation

- Ask before modifying [`.devcontainer/Dockerfile`](../../../.devcontainer/Dockerfile) or [`.devcontainer/devcontainer.json`](../../../.devcontainer/devcontainer.json), as changes trigger image rebuilds or affect persistent cache volumes.
- Running [`.devcontainer/init_agent_workspace.sh`](../../../.devcontainer/init_agent_workspace.sh) is idempotent and non-destructive to tracked files.

## Execution

### Initialize or Repair Multi-Assistant Workspace & MCP Servers
Synchronize `.agents/`, strictly relative symlinks (`.agent`, `.claude/skills`, `.agents/skills/*`), and `$HOME`-portable non-clobbering MCP configs (`filesystem`, `playwright`) across Antigravity/Gemini CLI, VS Code, Cursor, Claude Code, and Codex:
```bash
bash .devcontainer/init_agent_workspace.sh
```

## Verification Evidence

Confirm readiness by reporting:
1. `python3 .devcontainer/test_port_configuration.py` (`OK`).
2. GPU / `nvcc` / `torch.__version__` (`2.9.1+cu128`) and editable `gsplat` origin inside the checkout.
3. Symlink resolution (`readlink .agent`, `readlink .claude/skills`, and `.agents/skills/*`).
4. MCP registration in `$HOME/.gemini/config/mcp_config.json`, `.vscode/mcp.json`, `.cursor/mcp.json`, `$HOME/.claude.json`, and `$HOME/.codex/config.toml`.
