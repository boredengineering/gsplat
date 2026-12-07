#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="${1:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
HOME_DIR="${HOME:-$(getent passwd "$(id -u)" | cut -d: -f6)}"

echo "[Agent Workspace Initializer] Bootstrapping ${TARGET_DIR}..."

# 1. Core 4-pillar .agents topology + canonical skill folders
mkdir -p \
  "${TARGET_DIR}/skills/developer" \
  "${TARGET_DIR}/skills/user" \
  "${TARGET_DIR}/.agents/skills" \
  "${TARGET_DIR}/.agents/memory/sessions" \
  "${TARGET_DIR}/.agents/references/docs" \
  "${TARGET_DIR}/.agents/references/notes" \
  "${TARGET_DIR}/.agents/references/plans" \
  "${TARGET_DIR}/.agents/references/templates" \
  "${TARGET_DIR}/.agents/scratch" \
  "${TARGET_DIR}/.claude" \
  "${TARGET_DIR}/.vscode" \
  "${TARGET_DIR}/.cursor"

[ -f "${TARGET_DIR}/.agents/memory/sessions/.gitkeep" ] || touch "${TARGET_DIR}/.agents/memory/sessions/.gitkeep"

# 2. Strictly relative multi-assistant discovery symlinks
[ -L "${TARGET_DIR}/.agent" ] || [ -e "${TARGET_DIR}/.agent" ] || ln -s .agents "${TARGET_DIR}/.agent"
[ -L "${TARGET_DIR}/.claude/skills" ] || [ -e "${TARGET_DIR}/.claude/skills" ] || ln -s ../.agents/skills "${TARGET_DIR}/.claude/skills"

# Link every canonical skill into the flat discovery directory
for group in developer user; do
  for skill_dir in "${TARGET_DIR}/skills/${group}"/*; do
    [ -d "${skill_dir}" ] || continue
    skill_name="$(basename "${skill_dir}")"
    if [ ! -L "${TARGET_DIR}/.agents/skills/${skill_name}" ] && [ ! -e "${TARGET_DIR}/.agents/skills/${skill_name}" ]; then
      ln -s "../../skills/${group}/${skill_name}" "${TARGET_DIR}/.agents/skills/${skill_name}"
    fi
  done
done

# 3. Non-destructive index & CLAUDE.md defaults
if [ ! -f "${TARGET_DIR}/CLAUDE.md" ] && [ -f "${TARGET_DIR}/AGENTS.md" ]; then
  printf '@AGENTS.md\n' > "${TARGET_DIR}/CLAUDE.md"
fi

if [ ! -f "${TARGET_DIR}/.agents/memory/INDEX.md" ]; then
  cat <<'EOF' > "${TARGET_DIR}/.agents/memory/INDEX.md"
# Architectural & Engineering Session Memory Index

| Timestamp | Session ID | Topic / Milestone | Summary | Status |
| :--- | :--- | :--- | :--- | :--- |
EOF
fi

if [ ! -f "${TARGET_DIR}/.agents/references/README.md" ]; then
  cat <<'EOF' > "${TARGET_DIR}/.agents/references/README.md"
# Agent References

| Path | Description |
| :--- | :--- |
| **[`plans/README.md`](plans/README.md)** | Active and archived implementation plans. |
| **[`docs/`](docs)** | Setup, architecture, and operational guides. |
| **[`notes/`](notes)** | Investigation reports, benchmarks, and discoveries. |
| **[`templates/`](templates)** | Reusable specification templates. |
EOF
fi

if [ ! -f "${TARGET_DIR}/.agents/references/plans/README.md" ]; then
  cat <<'EOF' > "${TARGET_DIR}/.agents/references/plans/README.md"
# Active Plans

| Plan | Description | Status |
| :--- | :--- | :--- |
EOF
fi

# 4. Safe, $HOME-portable, idempotent MCP fan-out (Antigravity, VS Code, Cursor, Claude Code, Codex)
mkdir -p "${HOME_DIR}/.gemini/config" "${HOME_DIR}/.codex"
python3 - "${TARGET_DIR}" "${HOME_DIR}" <<'PY'
import json
import pathlib
import sys

target = pathlib.Path(sys.argv[1]).resolve()
home = pathlib.Path(sys.argv[2]).resolve()
ws_root = str(target.parent if target.parent.name == "workspaces" else target)

mcp_servers = {
    "filesystem": {
        "command": "mcp-server-filesystem",
        "args": [ws_root],
    },
    "playwright": {
        "command": "npx",
        "args": ["-y", "@executeautomation/playwright-mcp-server"],
    },
}

for cfg_path, root_key in [
    (home / ".gemini/config/mcp_config.json", "mcpServers"),
    (target / ".vscode/mcp.json", "servers"),
    (target / ".cursor/mcp.json", "mcpServers"),
    (home / ".claude.json", "mcpServers"),
]:
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    old_text = cfg_path.read_text(encoding="utf-8") if cfg_path.exists() else ""
    existing = {}
    if old_text:
        try:
            existing = json.loads(old_text)
        except Exception:
            existing = {}
    if not isinstance(existing, dict):
        existing = {}
    if root_key == "servers" and "mcpServers" in existing and "servers" not in existing:
        existing["servers"] = existing.pop("mcpServers")
    servers = existing.setdefault(root_key, {})
    if not isinstance(servers, dict):
        servers = {}
        existing[root_key] = servers
    servers.update(mcp_servers)
    new_text = json.dumps(existing, indent=2) + "\n"
    if new_text != old_text:
        cfg_path.write_text(new_text, encoding="utf-8")

codex_cfg = home / ".codex/config.toml"
codex_text = codex_cfg.read_text(encoding="utf-8") if codex_cfg.exists() else ""
blocks = [
    (
        "[mcp_servers.filesystem]",
        f'\n[mcp_servers.filesystem]\ncommand = "mcp-server-filesystem"\nargs = ["{ws_root}"]\n',
    ),
    (
        "[mcp_servers.playwright]",
        '\n[mcp_servers.playwright]\ncommand = "npx"\nargs = ["-y", "@executeautomation/playwright-mcp-server"]\n',
    ),
]
updated = codex_text
for header, block in blocks:
    if header not in updated:
        updated += block
if updated != codex_text:
    codex_cfg.write_text(updated, encoding="utf-8")
PY

# 5. Non-fatal Tier 1 GPU / Vulkan smoke probe
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true
fi
if command -v vulkaninfo >/dev/null 2>&1; then
  vulkaninfo --summary 2>/dev/null | head -n 10 || true
fi

echo "[Agent Workspace Initializer] Ready."
