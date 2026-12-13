"""Filesystem read tools.

Every tool is built against a workspace root captured in a closure, so the
root itself never appears in the model-facing schema. Paths supplied by the
model are resolved against that root and rejected when they escape it.

Errors follow one wire format everywhere:

    {"error": {"code": "FILE_NOT_FOUND", "message": "..."}}

The error is raised as a ToolException carrying that JSON as its first
constructor argument; with tool-level error handling enabled the payload
reaches the model verbatim in a ToolMessage whose status is "error".
"""

from __future__ import annotations

import json
import stat as stat_module
from pathlib import Path

from langchain_core.tools import StructuredTool, ToolException

MAX_FILE_BYTES = 2 * 1024 * 1024
"""Whole-file reads above this size are rejected; a window (offset/limit) is required."""

MAX_WINDOW_BYTES = 256 * 1024
"""Per-call payload cap for windowed reads; excess lines are dropped and flagged."""

MAX_READABLE_BYTES = 256 * 1024 * 1024
"""Absolute readability ceiling for any read mode, windowed included: files above
this are rejected outright instead of being loaded into memory (MemoryError is
not an OSError, so it could never become a structured tool error)."""


def _tool_error(code: str, message: str) -> ToolException:
    """Build a ToolException whose payload is a structured JSON error object."""
    payload = json.dumps({"error": {"code": code, "message": message}}, ensure_ascii=False)
    return ToolException(payload)


def _decode(data: bytes) -> tuple[str, str]:
    """Decode file bytes tolerantly and report the codec actually applied.

    Every path must be total: undecodable bytes are replaced and the label
    says so - a raw UnicodeDecodeError here would crash the whole agent run.
    """
    codec = "utf-8-sig" if data.startswith(b"\xef\xbb\xbf") else "utf-8"
    try:
        return data.decode(codec), codec
    except UnicodeDecodeError:
        return data.decode(codec, errors="replace"), f"{codec} (lossy replacement)"


def _read_file(root: Path, path: str, offset: int, limit: int) -> dict:
    """Read a text file inside the workspace and describe it in a JSON envelope.

    This is the tool body without the closure; unit tests call it directly.
    Line semantics: lines are delimited by "\\n" only, so carriage returns
    and other control characters stay exactly where they are and joining the
    lines back with "\\n" reproduces the decoded text exactly (minus a final
    trailing newline, disclosed separately). Two decodings are lossy and
    disclosed via the encoding field: a leading BOM is stripped, and
    undecodable bytes become replacement characters.
    """
    if offset < 1:
        raise _tool_error("INVALID_ARGUMENT", f"offset must be a 1-based line number, got {offset}")
    if limit < 0:
        raise _tool_error("INVALID_ARGUMENT", f"limit must be >= 0, got {limit}")

    try:
        candidate = (root / path).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            raise _tool_error(
                "PATH_OUTSIDE_WORKSPACE", f"{path!r} resolves outside the workspace root"
            ) from None
        if not candidate.exists():
            raise _tool_error("FILE_NOT_FOUND", f"no such file: {path}")
        if candidate.is_dir():
            raise _tool_error("PATH_IS_DIRECTORY", f"{path} is a directory, not a file")
        file_stat = candidate.stat()
        if not stat_module.S_ISREG(file_stat.st_mode):
            raise _tool_error(
                "NOT_A_REGULAR_FILE", f"{path} is not a regular file (mode {file_stat.st_mode:o})"
            )
        if file_stat.st_size > MAX_READABLE_BYTES:
            raise _tool_error(
                "FILE_TOO_LARGE",
                f"{path} is {file_stat.st_size} bytes, above the {MAX_READABLE_BYTES}-byte "
                "readability ceiling; no read mode can handle it.",
            )
        if limit == 0 and file_stat.st_size > MAX_FILE_BYTES:
            raise _tool_error(
                "FILE_TOO_LARGE",
                f"{path} is {file_stat.st_size} bytes; whole-file reads are capped at "
                f"{MAX_FILE_BYTES}. Read it in windows with offset and limit.",
            )
        data = candidate.read_bytes()
    except OSError as e:
        # Locked files, permission errors, races with a deleting writer: any
        # OS-level failure must become a structured error, never a crash.
        raise _tool_error("IO_ERROR", f"cannot read {path!r}: {e.strerror or e}") from None

    if b"\x00" in data:
        raise _tool_error("BINARY_FILE", f"{path} contains null bytes and looks binary")
    text, encoding = _decode(data)

    ends_with_newline = text.endswith("\n")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()  # a final trailing newline is disclosed, not an extra empty line

    window = lines[offset - 1 :] if limit == 0 else lines[offset - 1 : offset - 1 + limit]
    picked: list[str] = []
    used = 0
    truncated = False
    note: str | None = None
    for i, line in enumerate(window):
        cost = len(line.encode("utf-8")) + 1
        if used + cost > MAX_WINDOW_BYTES:
            truncated = True
            if not picked:
                note = f"line {offset + i} alone exceeds the {MAX_WINDOW_BYTES}-byte window cap"
            break
        picked.append(line)
        used += cost

    return {
        "path": candidate.relative_to(root).as_posix(),
        "total_lines": len(lines),
        "offset": offset,
        "lines_read": len(picked),
        "truncated": truncated,
        "note": note,
        "ends_with_newline": ends_with_newline,
        "encoding": encoding,
        "content": "\n".join(picked),
    }


def make_read_file_tool(root: str | Path) -> StructuredTool:
    """Build the read_file tool bound to a workspace root.

    The root is resolved once here and captured in the closure; the
    model-facing schema only exposes path/offset/limit.
    """
    root_path = Path(root).resolve()

    def read_file(path: str, offset: int = 1, limit: int = 0) -> dict:
        """Read a text file from the workspace and return its content.

        Args:
            path: File path relative to the workspace root. Paths that
                resolve outside the root are rejected.
            offset: 1-based line number to start reading from.
            limit: Maximum number of lines to return. 0 means read to the
                end of the file; files above the whole-file size cap then
                require an explicit window.

        Returns a JSON object: path, total_lines, offset, lines_read,
        truncated, note, ends_with_newline, encoding, content. Lines are
        delimited by \\n only. Failures come back as
        {"error": {"code": ..., "message": ...}} - report them honestly.
        """
        return _read_file(root_path, path, offset, limit)

    # handle_tool_error=True turns a ToolException into a ToolMessage whose
    # content is exactly e.args[0] (the JSON error object) with status="error",
    # so failures flow back to the model instead of crashing the graph.
    return StructuredTool.from_function(read_file, name="read_file", handle_tool_error=True)
