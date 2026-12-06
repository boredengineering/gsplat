---
name: session-memory
description: Logs architectural milestones, Blackwell sm_120 / CUDA kernel investigations, fused_ssim / extension ABI findings, benchmark results, and workspace standardization milestones into timestamped session checkpoint files (.agents/memory/sessions/YYYYMMDD_HHMMSS_<short_uuid>.md) and synchronizes the master ledger (.agents/memory/INDEX.md). Use after completing an engineering milestone, debugging a CUDA kernel or build issue, or when the user asks to save session memory or checkpoint progress. Do not use for ephemeral scratch files.
allowed-tools: Read Edit Write Bash(python3 .agents/skills/session-memory/scripts/checkpoint_session.py*)
---

# Session Memory Skill

Maintains persistent institutional memory across coding assistants (**Antigravity**, **Gemini CLI**, **Claude Code**, **OpenAI Codex**, **Cursor**, **VS Code**) under [`.agents/memory/`](../../memory/).

## Authoritative Documentation Check

Inspect [`.agents/memory/INDEX.md`](../../memory/INDEX.md) before creating a new session entry so the table format and chronological ordering stay consistent.

## Checkpoint Specification

1. **Session File Naming**:
   - Path: `.agents/memory/sessions/YYYYMMDD_HHMMSS_<short_uuid>.md` (where `YYYYMMDD_HHMMSS_<short_uuid>` is a 25-character timestamped identifier, e.g. `20261206_223500_a1b2c3d4e.md`).
2. **Session File Sections**:
   - **Context & Objective**: What kernel, extension, benchmark, or workspace component was targeted.
   - **Key Engineering Decisions**: Architecture changes, compiler/ABI flags, kernel fixes, or trade-offs.
   - **Verification Evidence**: Output of `pytest`, `lint/format-code.sh --check`, or verification commands (using strictly repository-relative links).
   - **Next Steps**: Open investigations (e.g. `sm_120` / `fused_ssim` issues) or follow-up tasks.
3. **Master Index Synchronization**:
   - Append a new row to the ledger table in [`.agents/memory/INDEX.md`](../../memory/INDEX.md) linking relatively to `sessions/YYYYMMDD_HHMMSS_<short_uuid>.md`.

## Automated Helper Script

Use [`scripts/checkpoint_session.py`](scripts/checkpoint_session.py) to generate a compliant 25-character timestamped session file and automatically append its row to [`.agents/memory/INDEX.md`](../../memory/INDEX.md):

```bash
python3 .agents/skills/session-memory/scripts/checkpoint_session.py \
  --topic "Milestone Title" \
  --summary "One-line summary for INDEX.md" \
  --status "Completed" \
  --body-file /path/to/body.md   # or pass --body "..."
```
