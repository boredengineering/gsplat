#!/usr/bin/env python3
"""Creates a timestamped session checkpoint file and updates .agents/memory/INDEX.md."""

import argparse
import datetime
import pathlib
import sys
import uuid


def create_checkpoint(
    topic: str, summary: str, status: str, body: str
) -> tuple[pathlib.Path, str]:
    """Write a 25-char UTC session checkpoint markdown file and append to INDEX.md."""
    repo_root = pathlib.Path(__file__).resolve().parents[4]
    memory_dir = repo_root / ".agents" / "memory"
    sessions_dir = memory_dir / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    index_path = memory_dir / "INDEX.md"

    now = datetime.datetime.now(datetime.timezone.utc)
    ts_str = now.strftime("%Y%m%d_%H%M%S")
    date_str = now.strftime("%Y-%m-%d")
    short_uuid = uuid.uuid4().hex[:9]
    session_id = f"{ts_str}_{short_uuid}"  # 15 + 1 + 9 = 25 chars
    session_file = sessions_dir / f"{session_id}.md"

    content = f"""# Session Checkpoint: {topic}

- **Session ID**: `{session_id}`
- **Timestamp (UTC)**: `{now.strftime("%Y-%m-%d %H:%M:%S UTC")}`
- **Status**: `{status}`
- **Summary**: {summary}

---

{body.strip()}
"""
    session_file.write_text(content, encoding="utf-8")

    row = (
        f"| `{date_str}` | [`{session_id}`](sessions/{session_id}.md) "
        f"| {topic} | {summary} | {status} |\n"
    )
    if index_path.exists():
        existing = index_path.read_text(encoding="utf-8")
        if not existing.endswith("\n"):
            existing += "\n"
        index_path.write_text(existing + row, encoding="utf-8")
    else:
        header = (
            "# Architectural & Engineering Session Memory Index\n\n"
            "| Timestamp | Session ID | Topic / Milestone | Summary | Status |\n"
            "| :--- | :--- | :--- | :--- | :--- |\n"
        )
        index_path.write_text(header + row, encoding="utf-8")

    return session_file, session_id


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a session memory checkpoint and update INDEX.md."
    )
    parser.add_argument("--topic", required=True, help="Short milestone topic title.")
    parser.add_argument(
        "--summary", required=True, help="One-line summary for INDEX.md."
    )
    parser.add_argument(
        "--status",
        default="Active",
        help="Status label (e.g. Active, Completed, Verified).",
    )
    parser.add_argument("--body", default="", help="Markdown body content.")
    parser.add_argument(
        "--body-file",
        type=str,
        help="Optional path to a markdown file containing body content.",
    )
    args = parser.parse_args()

    body = args.body
    if args.body_file:
        body = pathlib.Path(args.body_file).read_text(encoding="utf-8")

    session_file, session_id = create_checkpoint(
        args.topic, args.summary, args.status, body
    )
    rel_path = session_file.relative_to(session_file.parents[3])
    print(f"Created session checkpoint: {session_id} -> {rel_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
