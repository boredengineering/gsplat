---
name: run-tests
description: Runs phased formatting, host-network port-policy, CPU unit, CUDA kernel, and gradcheck test suites for gsplat. Use when the user asks to run tests, verify CUDA kernels, check formatting before commit, or validate a fix in gsplat. Do not use for initializing the devcontainer or creating git commits.
argument-hint: "[smoke|unit|gpu|gradcheck|full]"
allowed-tools: Read Bash(pytest *) Bash(python3 .devcontainer/test_port_configuration.py*) Bash(lint/format-code.sh *)
---

# Run gsplat Tests

Executes the phased verification pipeline for [`gsplat/`](../../../gsplat/) and [`tests/`](../../../tests/).

## Authoritative Documentation Check

Inspect [`pytest.ini`](../../../pytest.ini), [`conftest.py`](../../../conftest.py), [`lint/format-code.sh`](../../../lint/format-code.sh), and [`docs/DEV.md`](../../../docs/DEV.md) to confirm active environment variables (`VERBOSE=1`, `BUILD_CAMERA_WRAPPERS=1`, `NUM_CHANNELS=1,3,4,6,8,21,23,24,32,128`) and markers (`gradcheck`).

## Read-Only Preflight

1. Confirm the active Python interpreter and editable `gsplat` package origin:
   ```bash
   python -c "import gsplat, torch; print('gsplat:', gsplat.__file__, 'torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"
   ```
2. Verify whether a CUDA GPU is available before dispatching GPU-only kernel tests.

## Execution Phases

### Phase 0: Formatting & DevContainer Port Policy (`smoke`)
Fast CPU-only checks that mirror CI formatting and host-network guardrails:
```bash
python3 .devcontainer/test_port_configuration.py
lint/format-code.sh --check --changed main
```
Note: `lint/format-code.sh --check --changed main` only checks git-tracked modified files; if you added new untracked Python scripts, also run `black --check <new_file.py>` before staging.

### Phase 1: Targeted Unit & Packaging Checks (`unit`)
Run focused tests matching the files you modified (for example, packaging, math, dataset, or strategy tests):
```bash
pytest -sv tests/test_packaging.py tests/test_math.py
```

### Phase 2: Core CUDA Kernel Verification (`gpu`)
Run fast CUDA rasterization and projection tests (note: the first run after a CUDA edit triggers incremental JIT compilation into `TORCH_EXTENSIONS_DIR`):
```bash
pytest -sv tests/test_basic.py
```
To run the full GPU suite while skipping slow double-precision `gradcheck` tests:
```bash
pytest -sv -m "not gradcheck"
```
Set `GPU_CI_XFAIL=1` only when intentionally mirroring the upstream GPU CI runner's known marginal FP xfail list defined in [`conftest.py`](../../../conftest.py).

### Phase 3: Numerical Autograd Gradchecks (`gradcheck`)
Slow double-precision CUDA autograd checks (run explicitly when modifying backward CUDA kernels):
```bash
pytest -sv -m gradcheck
```

### Phase 4: Full Suite (`full`)
Mirrors full GPU CI plus formatting and port-policy checks:
```bash
python3 .devcontainer/test_port_configuration.py
lint/format-code.sh --check --full
pytest -sv
```

## On Failure

1. Report the exact failing test node ID, traceback or numerical tolerance delta, and whether JIT compilation or ABI mismatch occurred (for example, `sm_120` kernel compilation errors or `fused_ssim` build issues).
2. Fix the underlying defect and re-run the failing phase before claiming verification is complete.

## Verification Evidence

Report the exact command(s) executed, pass/fail/skip counts, and `torch.__version__` / CUDA device used.
