"""Trace-line rendering shared by the CLI view and the run log.

One place decides how a stream update becomes human-readable lines, so
the terminal view of a run and any other consumer of the same updates
cannot drift apart.
"""

from __future__ import annotations

import json

from langchain_core.messages import AIMessage, BaseMessage, RemoveMessage, SystemMessage, ToolMessage

from alkaid.agent.todo import TODO_TOOL_NAME
from alkaid.tools.file_edit import FILE_EDIT_TOOL_NAMES


def content_text(content: object) -> str:
    """Best-effort plain text from message content.

    Content is a str for simple replies; providers may send a list of
    content blocks; join their text parts instead of printing a Python
    repr.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        ]
        if parts:
            return "".join(parts)
    return str(content)


def diff_lines(content: str) -> list[str]:
    """Diff lines from a successful edit-tool envelope, if any parse cleanly."""
    try:
        payload = json.loads(content)
    except (TypeError, ValueError):
        return []
    if not isinstance(payload, dict) or not payload.get("diff"):
        return []
    return list(payload["diff"].split("\n"))


def trace_lines(node: str, messages: list[BaseMessage]) -> list[str]:
    """Human-readable trace lines for one superstep update.

    Successful file edits additionally echo the unified diff from their
    result envelope, one trace line per diff line, so a terminal run shows
    exactly what changed on disk. Compaction removals are summarized as
    one line (they are bookkeeping, not conversation), the budget-stop
    report and the task list get readable one-liners of their own.
    """
    lines: list[str] = []
    dropped = 0
    for msg in messages:
        if isinstance(msg, RemoveMessage):
            dropped += 1
            continue
        if isinstance(msg, AIMessage):
            if msg.tool_calls:
                for call in msg.tool_calls:
                    args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
                    lines.append(f"{node}: tool_call {call['name']}({args}) id={call['id']}")
            elif msg.additional_kwargs.get("run_termination") == "budget":
                lines.append(
                    f"{node}: budget stop report ({len(content_text(msg.content))} chars)"
                )
            else:
                lines.append(f"{node}: text ({len(content_text(msg.content))} chars)")
        elif isinstance(msg, ToolMessage):
            content = content_text(msg.content)
            if msg.status == "error":
                lines.append(
                    f"{node}: {msg.name} id={msg.tool_call_id} status=error error={content[:120]}"
                )
            else:
                summary = f"status={msg.status} ({len(content)} chars)"
                if msg.name == TODO_TOOL_NAME:
                    try:
                        todos = json.loads(content).get("todos") or []
                    except ValueError:
                        todos = []
                    statuses = ", ".join(str(t.get("status", "?")) for t in todos)
                    summary = f"status=success todos={len(todos)} [{statuses}]"
                lines.append(f"{node}: {msg.name} id={msg.tool_call_id} {summary}")
                if msg.name in FILE_EDIT_TOOL_NAMES:
                    lines.extend(diff_lines(content))
        elif isinstance(msg, SystemMessage):
            lines.append(f"{node}: system note ({len(content_text(msg.content))} chars)")
        else:
            lines.append(f"{node}: {type(msg).__name__}")
    if dropped:
        lines.append(f"{node}: compacted history (dropped {dropped} messages)")
    return lines
