# AGENTS.md

This file provides guidance to AI coding agents (**Google Antigravity**, **Gemini CLI**, **Claude Code**, **OpenAI Codex**, **Cursor**, and **VS Code Copilot**) when working in this repository.

## Project

**`gsplat`** is an open-source library for CUDA-accelerated rasterization of 3D/2D Gaussians with PyTorch bindings, covering 3DGS, 2DGS, 3DGUT, sparse active-tile rasterization, LiDAR/camera sensor models, compression, and distributed multi-GPU training. This fork targets **NVIDIA Blackwell (`sm_120`)** on **CUDA 12.8** with **PyTorch `2.9.1+cu128`** and pure-JIT editable CUDA extension workflows. `main` is the active development branch.

## Skill Library

Recurring multi-step workflows are captured as Agent Skills under [`skills/`](skills/), grouped by audience, plus workspace operational skills under [`.agents/skills/`](.agents/skills/). When a task matches a skill, invoke the matching skill rather than re-deriving multi-step procedures from scratch.

The canonical skill sources live under [`skills/developer/`](skills/developer/) and [`skills/user/`](skills/user/). Flat discovery aliases are maintained for multi-assistant compatibility:
- **OpenAI Codex, Cursor & Google Antigravity**: Discover skills through flat entries in [`.agents/skills/`](.agents/skills/).
- **Google Antigravity & Gemini CLI**: Also discover skills through the committed [`.agent`](.agent) symlink (`-> .agents`, resolving `.agent/skills/`).
- **Claude Code**: Discovers skills through the committed [`.claude/skills`](.claude/skills) symlink (`-> ../.agents/skills`).

Keep the canonical sources (`skills/<audience>/<name>`) and flat discovery aliases (`.agents/skills/<name>`) strictly synchronized when adding, removing, or renaming a skill.

### First-Party Skills Summary

| Skill | Canonical Path | Purpose |
| :--- | :--- | :--- |
| **`setup-gsplat`** | [`skills/user/setup-gsplat/SKILL.md`](skills/user/setup-gsplat/SKILL.md) | Verifies the Blackwell CUDA 12.8 devcontainer, PyTorch `2.9.1+cu128` ABI, editable JIT install, caches, MCP fan-out, and pre-commit hook. |
| **`run-tests`** | [`skills/developer/run-tests/SKILL.md`](skills/developer/run-tests/SKILL.md) | Runs phased formatting, host-network port-policy, CPU unit, CUDA kernel, and slow `gradcheck` test suites. |
| **`dev-container`** | [`skills/developer/dev-container/SKILL.md`](skills/developer/dev-container/SKILL.md) | Manages the `Tier 1` Blackwell CUDA 12.8 devcontainer lifecycle, persistent JIT/`ccache` volumes, port policy, and `init_agent_workspace.sh`. |
| **`commit-and-pr`** | [`skills/developer/commit-and-pr/SKILL.md`](skills/developer/commit-and-pr/SKILL.md) | Enforces explicit commit approval, `lint/format-code.sh --check`, DCO sign-off (`git commit -s`), zero AI-attribution trailers, and PR hygiene. |
| **`session-memory`** | [`.agents/skills/session-memory/SKILL.md`](.agents/skills/session-memory/SKILL.md) | Logs architectural, CUDA kernel, and training milestones into `.agents/memory/sessions/YYYYMMDD_HHMMSS_<short_uuid>.md` and updates `.agents/memory/INDEX.md`. |

## Runtime and DevContainer Environment (`Tier 1` — Raw CUDA C++ `nvcc`)

All CUDA C++ compilation, PyTorch extension JIT builds, and GPU tests run inside the `Tier 1` devcontainer defined in [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) and [`.devcontainer/Dockerfile`](.devcontainer/Dockerfile):

- **Base Image & Toolchain**: `nvidia/cuda:12.8.1-devel-ubuntu22.04` with `TORCH_CUDA_ARCH_LIST="12.0"` (Blackwell `sm_120`), Python 3.11 in `/opt/venv`, pinned `torch==2.9.1+cu128` & `torchvision==0.24.1+cu128`, `ccache 4.12.2` (`nvcc` + `g++`), `colmap`, `ffmpeg`, `ripgrep`, Node 22 LTS, Chromium Playwright, and MCP servers (`filesystem`, `playwright`).
- **Pure-JIT Editable Install**: `postCreateCommand` installs this checkout in editable mode with `BUILD_NO_CUDA=1` so CUDA kernels compile incrementally via JIT into the persistent `TORCH_EXTENSIONS_DIR` cache (`gsplat-cu128-pt291`) instead of triggering full `pip` rebuilds. Never downgrade `torch` or `torchvision` after CUDA extensions (`fused_ssim`, `fused_bilagrid`, `ppisp`) are built.
- **Host-Network Port Partitioning**: Because `--network=host` is enabled in [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json), container ports bind directly on the host network namespace (`:8080` for `viser`, `:6006` for TensorBoard). IDE auto-port-forwarding MUST stay disabled (`"forwardPorts": []`, `"otherPortsAttributes": {"onAutoForward": "ignore"}`, `"remote.autoForwardPorts": false`, `"remote.restoreForwardedPorts": false`), enforced by [`.devcontainer/test_port_configuration.py`](.devcontainer/test_port_configuration.py). Avoid `:5555` (VS Code internal listener) and `:8000` (often occupied by local inference servers).
- **Multi-Assistant Bootstrap**: Run `bash .devcontainer/init_agent_workspace.sh` to idempotently synchronize `.agents/`, relative symlinks, and `$HOME`-portable non-clobbering MCP configurations across Antigravity/Gemini CLI, VS Code, Cursor, Claude Code, and Codex.
- **Host Ownership Hygiene**: When running inside the container as `root`, ensure newly created or edited repository files match the repository owner UID/GID (`stat -c '%u:%g' .`) before handing off to the host.

### Repository Path and Link Invariant

The workspace operates across host checkouts, git worktrees, and containerized mounts. **Never hardcode absolute filesystem paths (container or host root paths) or `file` scheme URIs in Markdown plans, documentation, skills, or links.** Always use repository-relative links (`../../...`) and `${containerWorkspaceFolder}` in DevContainer settings so paths resolve identically across host environments, devcontainers, editor extensions, and Git remotes.

## Repository Layout

- [`gsplat/`](gsplat/) — Core Python package and CUDA/C++ extension sources:
  - [`gsplat/cuda/`](gsplat/cuda/) — CUDA kernels, C++ bindings, and JIT extension build glue (`_wrapper.py`, `_backend.py`, `csrc/`).
  - [`gsplat/rendering.py`](gsplat/rendering.py) — High-level `rasterization`, 2DGS, 3DGUT, and sparse rasterization entry points.
  - [`gsplat/strategy/`](gsplat/strategy/) — Densification strategies (`default`, `mcmc`, dynamic strategies).
  - [`gsplat/compression/`](gsplat/compression/) — PNG/PLAS and quantization compression codecs.
  - [`gsplat/sensors/`](gsplat/sensors/), [`gsplat/geometry/`](gsplat/geometry/), [`gsplat/scene/`](gsplat/scene/), [`gsplat/stage/`](gsplat/stage/) — Camera/LiDAR sensor models, geometry utilities, and scene wrappers.
  - [`gsplat/experimental/`](gsplat/experimental/) & [`gsplat/contrib/`](gsplat/contrib/) — Experimental inference paths (HiGS) and contributed modules (G-SHARP, DeformNet, HexPlane).
- [`examples/`](examples/) — Training and viewer scripts (`simple_trainer.py`, `simple_trainer_2dgs.py`, `av_trainer.py`, `simple_viewer.py`, `datasets/`, `benchmarks/`).
- [`tests/`](tests/) — Pytest unit, CUDA kernel, sensor, strategy, and `gradcheck` suites (configured by [`pytest.ini`](pytest.ini) and [`conftest.py`](conftest.py)).
- [`lint/format-code.sh`](lint/format-code.sh) & [`bootstrap.sh`](bootstrap.sh) — `black==22.3.0` and `clang-format` (version pinned in [`config.yaml`](config.yaml)) formatter and pre-commit git hook installer.
- [`docs/DEV.md`](docs/DEV.md) — Upstream development, JIT build, Sphinx docs, and `clangd` setup guide.
- [`.devcontainer/`](.devcontainer/) — `Tier 1` Blackwell CUDA 12.8 container definition, port-policy test, and idempotent workspace bootstrapper.
- [`skills/`](skills/) — Canonical audience-grouped first-party skills (`developer/` and `user/`).
- [`.agents/`](.agents/) — Four-pillar agent topology (`memory/`, `references/`, `scratch/`, `skills/`).

## Coding Style, Formatting, and Testing Conventions

- **Formatting Gate (CI-Enforced)**: CI runs `lint/format-code.sh --check --full` (using `black==22.3.0` for `*.py`/`*.pyi` and `clang-format` at `CLANG_FORMAT_VERSION` from [`config.yaml`](config.yaml) for C/C++/CUDA). Run `lint/format-code.sh` (or `--changed main`) before finishing any Python or CUDA edit.
- **Test Configuration**: [`pytest.ini`](pytest.ini) enables `VERBOSE=1`, `BUILD_CAMERA_WRAPPERS=1`, `NUM_CHANNELS=1,3,4,6,8,21,23,24,32,128`, and `-p pytest_check`. Run:
  - `python3 .devcontainer/test_port_configuration.py` for host-network port policy verification.
  - `pytest tests/test_basic.py` for fast targeted CUDA verification.
  - `pytest -sv` to mirror full GPU CI (`-m "not gradcheck"` to skip slow double-precision gradchecks).
- **Shell & Python Scripts**: Shell scripts must begin with `#!/usr/bin/env bash` and `set -euo pipefail`. Keep helper scripts concise, typed where helpful, and compliant with `black==22.3.0`.

## Multi-Agent Instantiation Standard

For non-trivial multi-slice engineering, kernel debugging, or plan reviews, structure work with explicit role-scoped subagent boundaries rather than overlapping concurrent writers:

1. **Multi-Slice Implementation Squad** (under `/goal` or `/boost`):
   - **Orchestrator** *(main session)*: Owns the slice checklist, dispatches one slice at a time, and never advances until the critic returns `VERDICT: PASS`.
   - **`<domain>-researcher`** (`EnableWriteTools: false`): Read-only pre-slice audit of exact file paths, line ranges, CUDA kernel signatures, and test fixtures.
   - **`<domain>-coder`** (`EnableWriteTools: true`): Implements strictly the assigned slice, runs `lint/format-code.sh` and targeted `pytest`, and **never** runs `git commit` or `git push`.
   - **`<domain>-critic`** *(zero repo edits)*: Independently verifies requirements, `AGENTS.md` invariants, formatting/tests, and emits `VERDICT: PASS` or prioritized `MUST-FIX` findings.
2. **Plan & `/goal` Prompt Review Squad**:
   - **`<domain>-path-reviewer`** (`EnableWriteTools: false`): Verifies every file path, relative link, CLI flag, and test target on disk.
   - **`<domain>-domain-reviewer`** (`EnableWriteTools: false`): Verifies CUDA/math/API contracts and cross-stage consistency.
   - **`<domain>-adversarial-critic`** (`EnableWriteTools: false`): Runs a step-by-step mental model of execution to expose deadlocks, ABI/VRAM traps, or missing gates.

## Session Memory Protocol

- Log significant kernel fixes, Blackwell `sm_120` / `fused_ssim` investigations, benchmark discoveries, and architectural milestones in [`.agents/memory/sessions/`](.agents/memory/sessions/) using timestamped UUID files (`YYYYMMDD_HHMMSS_<short_uuid>.md`) and synchronize [`.agents/memory/INDEX.md`](.agents/memory/INDEX.md) via the [`session-memory`](.agents/skills/session-memory/SKILL.md) skill.
- Store implementation plans under [`.agents/references/plans/`](.agents/references/plans/) (indexed in [`.agents/references/plans/README.md`](.agents/references/plans/README.md)) and empirical notes under [`.agents/references/notes/`](.agents/references/notes/).

## Boundaries

- **Always ask for explicit permission before committing changes** (`git commit`) or pushing (`git push`). Never commit automatically without user approval.
- **Never** force-push to `main` or `release/*`. **Instead**, push to a `<username>/<type>/<short-description>` branch (`<type>` ∈ `feature`, `fix`, `docs`, `refactor`, `chore`, `ci`) and open a PR against `main`.
- **Never** add AI-attribution lines to commits (no `Co-Authored-By: Claude…`, no `Generated with…`). **Instead**, sign off with `git commit -s` — DCO is the only required trailer.
- **Never** commit secrets, datasets (`data/`, `results/`, `media_3dgs`), model checkpoints, compiled `.so` artifacts, or `.agents/scratch/*` temporary files.
- **Ask first** before modifying [`.devcontainer/`](.devcontainer/), [`.github/workflows/`](.github/workflows/), [`lint/format-code.sh`](lint/format-code.sh), [`config.yaml`](config.yaml), or git submodules ([`.gitmodules`](.gitmodules)).
