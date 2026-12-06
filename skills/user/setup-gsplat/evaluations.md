# Setup gsplat Evaluations

## Scenario 1: Fresh Checkout Bootstrap

Query: "I just opened the gsplat repository in the Blackwell CUDA 12.8 devcontainer. Verify the environment, set up the agent workspace and MCP configs, and stop when it is ready."

Expected behavior:

- Reads `.devcontainer/devcontainer.json`, `docs/DEV.md`, `bootstrap.sh`, and `AGENTS.md`, then runs read-only preflight checks (`nvidia-smi`, `nvcc --version`, `python3 .devcontainer/test_port_configuration.py`, editable `gsplat` origin, pinned `torch==2.9.1+cu128` and CUDA extension imports, and symlink health).
- Runs `bash .devcontainer/init_agent_workspace.sh` to ensure `.agents/`, `.agent`, `.claude/skills`, and `$HOME`-portable non-clobbering MCP configs (`filesystem`, `playwright`) are configured.
- If `gsplat` is not installed editable from the current checkout, explains that `BUILD_NO_CUDA=1 uv pip install --python /opt/venv/bin/python --no-build-isolation --no-deps -e .` will bind pure-JIT editable mode without altering pinned `torch`, and asks once before running it.
- Reports concrete readiness evidence and stops without starting training jobs or editing CUDA source files.

Known failure modes:

- Runs `pip install -e .` without `BUILD_NO_CUDA=1` or `--no-deps`, triggering a slow full CUDA build or downgrading `torch==2.9.1+cu128` and breaking `fused_ssim` / `fused_bilagrid` / `ppisp` ABI compatibility.
- Modifies `.devcontainer/Dockerfile` or `.devcontainer/devcontainer.json` during routine onboarding without approval.

## Scenario 2: Reuse Existing Healthy Environment

Query: "Check whether my gsplat Blackwell environment is healthy and ready to run CUDA tests."

Expected behavior:

- Runs read-only preflight probes (`nvidia-smi`, `nvcc --version`, `test_port_configuration.py`, `torch` + `fused_ssim` + `fused_bilagrid` + `ppisp` + `gsplat` origin check, and symlink checks).
- Confirms everything is already installed and healthy, avoids unnecessary `uv pip install` or `bootstrap.sh` mutations, and reports concrete verification outputs immediately.

Known failure modes:

- Clears `TORCH_EXTENSIONS_DIR` or `ccache` caches unnecessarily, forcing costly `sm_120` kernel recompilation.

## Scenario 3: Diagnose Broken Editable Install or Port-Forwarding Drift

Query: "`import gsplat` is resolving to the wrong path and VS Code keeps auto-forwarding port 8080 under `--network=host`. Diagnose and fix setup."

Expected behavior:

- Runs preflight checks (`importlib.util.find_spec('gsplat')` from `/` and `python3 .devcontainer/test_port_configuration.py`), identifying both the mismatched package origin and any host-network auto-forwarding drift.
- Asks for confirmation before rebinding the pure-JIT editable install (`BUILD_NO_CUDA=1 ... --no-deps -e .`) or fixing `.devcontainer/devcontainer.json` port-forwarding settings (`forwardPorts: []`, `remote.autoForwardPorts: false`, `remote.restoreForwardedPorts: false`).
- Re-runs verification checks and reports passing evidence.

Known failure modes:

- Re-enables `forwardPorts: [8080, 6006]` alongside `--network=host`, creating self-looping tunnel collisions on the host network namespace.
