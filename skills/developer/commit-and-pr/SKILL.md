---
name: commit-and-pr
description: Creates repository-conformant commits and pull requests for gsplat. Enforces explicit user permission before committing, DCO sign-off (git commit -s), zero AI-attribution trailers (no Co-Authored-By, no Generated-with footers), <username>/<type>/<short-description> branch naming, lint/format-code.sh preflight, relative symlink verification, and main as the default base branch. Use when the user asks to commit, stage changes, push a branch, or open a pull request. Do not use for running tests alone or editing CUDA kernels.
disable-model-invocation: true
allowed-tools: Read Bash(git *) Bash(lint/format-code.sh *) Bash(python3 .devcontainer/test_port_configuration.py*) Bash(gh pr create *) Bash(gh pr view *)
---

# Commit and Pull Request

Creates commits and pull requests that adhere to the repository's formatting, symlink, and contribution standards.

## Authoritative Documentation Check

Before mutating git state, read [`AGENTS.md`](../../../AGENTS.md) (`## Boundaries`) and [`docs/DEV.md`](../../../docs/DEV.md) to confirm active branch rules and CI checks.

## Read-Only Preflight

1. Inspect the working tree, staged files, and current branch:
   ```bash
   git status
   git branch --show-current
   ```
2. Verify that all relative symlinks in [`.agents/skills/`](../../../.agents/skills/), [`.agent`](../../../.agent), and [`.claude/skills`](../../../.claude/skills) use relative targets (`readlink`) and resolve (`test -e`).
3. Verify code formatting for any modified Python/C++/CUDA files:
   ```bash
   lint/format-code.sh --check --changed main
   ```
4. If [`.devcontainer/devcontainer.json`](../../../.devcontainer/devcontainer.json) was modified, run:
   ```bash
   python3 .devcontainer/test_port_configuration.py
   ```

## Explicit User Confirmation

- **Never run `git commit` or `git push` without explicit user approval.**
- Present the list of files to be staged, the target branch name, and the exact proposed commit message, then wait for confirmation.

## Execution

### 1. Branch Naming
Ensure the active branch follows `<username>/<type>/<short-description>` where `<type>` is one of `feature`, `fix`, `docs`, `refactor`, `chore`, `ci` and `<short-description>` is kebab-case:
```bash
git checkout -b <username>/<type>/<short-description>
```
Never commit directly to or force-push `main` or `release/*`.

### 2. Stage Specific Files
Stage explicit paths rather than `git add -A` so local datasets (`data/`, `results/`, `media_3dgs`), compiled `.so` files, `.agents/scratch/*`, or untracked external skills are never staged:
```bash
git add <path1> <path2>
```

### 3. Sign Off Commit (DCO)
Sign off every commit with `git commit -s` and **never** include AI-attribution lines (`Co-Authored-By`, `Generated with...`):
```bash
git commit -s -m "$(cat <<'EOF'
<Imperative subject ~50 chars, no trailing period>

<Optional body wrapped at 72 chars explaining what and why>
EOF
)"
```

### 4. Push and Open Pull Request
When requested to push and open a PR against `main`:
```bash
git push -u origin <branch-name>
gh pr create --base main \
  --title "<Imperative subject, no trailing period>" \
  --body "<Summary of changes and verification output>"
```

When iterating on review feedback, add new discrete commits rather than `--amend` + force-pushing.

## Verification Evidence

Report the output of:
```bash
git log -n 1 --stat
```
Confirm DCO `Signed-off-by:` presence, absence of AI-attribution trailers, and clean `git status`.
