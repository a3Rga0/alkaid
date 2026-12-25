"""Read-only git views of the workspace working tree.

Two tools over fixed git argv - never a shell string, never a model-
controlled flag. git_status runs ``status --porcelain=v1 -b``;
git_diff runs ``diff [--cached] [-- <path>]`` with the path caged to the
workspace root and terminated by ``--`` so a path can never pose as an
option.

Three git behaviors that would violate read-only-ness are disabled by
construction: repository config in the workspace can define commands git
would run (diff textconv filters, external diff drivers, the fsmonitor
hook), so every invocation passes ``--no-textconv --no-ext-diff`` where
applicable and ``core.fsmonitor=false``; and git's opportunistic index
refresh (which rewrites .git/index during status) is suppressed with
``--no-optional-locks`` - an approval-exempt read tool must not write
anything, not even git's own bookkeeping.

``core.quotepath=false`` keeps non-ASCII paths readable instead of
octal-escaped; paths that git still C-quotes (embedded quotes or control
characters) are unquoted during parsing, and rename entries surface as
the new path plus ``old_path``. stdout is decoded as UTF-8 with
replacement (git's i18n.commitEncoding default) and stderr is inspected
for the not-a-repository refusal rather than mixed into the parse.
Line-ending warnings (LF/CRLF advice) git prints on stderr are disclosed
via ``note`` and otherwise ignored.

Both views are observations only: they let the agent see what is dirty
in the working tree - including changes made outside the conversation -
before editing. They never stage, commit, stash, or restore anything.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from langchain_core.tools import StructuredTool

from alkaid.runtime.process_env import sanitized_child_env
from alkaid.tools._cage import rel_posix, safe_resolve, tool_error

GIT_TOOL_NAMES = frozenset({"git_status", "git_diff"})
"""The read-only git tool names, shared with the permission policy."""

GIT_TIMEOUT_S = 15.0
"""Wall-clock budget per git invocation; the views must stay snappy."""

MAX_GIT_OUTPUT_CHARS = 20_000
"""Per-view output cap; the head and tail are kept, the middle elided."""

_HEAD_RATIO = 0.6
"""Fraction of the cap kept from the head when truncating (errors and
context concentrate at both ends of a diff)."""

_BASE_CONFIG = ("-c", "core.quotepath=false", "-c", "core.fsmonitor=false")
"""Config applied to every invocation. quotepath keeps non-ASCII paths
readable; fsmonitor=false stops repository config from summoning a
background hook process during status."""

_NO_OPTIONAL_LOCKS = "--no-optional-locks"
"""Global git flag that stops status from taking the index lock and
rewriting .git/index as an opportunistic refresh."""


def resolve_git() -> str:
    """Locate the git executable, refusing shim scripts.

    A ``.bat``/``.cmd`` wrapper on PATH is not the git binary; running a
    shell script with model-adjacent arguments is a surface this toolset
    does not want, so the shim is treated as git being unavailable.
    Public so the worktree manager can locate the same binary under the
    same refusal rule instead of re-deriving its own lookup.
    """
    exe = shutil.which("git")
    if exe is None:
        raise tool_error("GIT_UNAVAILABLE", "git executable not found on PATH")
    if exe.lower().endswith((".bat", ".cmd")):
        raise tool_error(
            "GIT_UNAVAILABLE", f"git resolves to a shell shim ({exe}); refusing to run it"
        )
    return exe


def _truncate_middle(text: str) -> tuple[str, bool]:
    """Cap text length keeping head and tail, marking the elided middle."""
    if len(text) <= MAX_GIT_OUTPUT_CHARS:
        return text, False
    head = int(MAX_GIT_OUTPUT_CHARS * _HEAD_RATIO)
    tail = MAX_GIT_OUTPUT_CHARS - head
    omitted = len(text) - MAX_GIT_OUTPUT_CHARS
    return text[:head] + f"\n… [{omitted} chars truncated] …\n" + text[-tail:], True


def _run_git(root: Path, *argv: str) -> subprocess.CompletedProcess[bytes]:
    """Run one fixed-argv git command in the workspace root.

    The child inherits no credential-shaped variable from the server: a git
    view observes the working tree, it never needs the provider keys or
    authentication agents the parent process happens to hold.
    """
    command = [
        resolve_git(), _NO_OPTIONAL_LOCKS, *_BASE_CONFIG, *argv,
    ]
    try:
        return subprocess.run(
            command,
            cwd=str(root),
            capture_output=True,
            timeout=GIT_TIMEOUT_S,
            env=sanitized_child_env(),
        )
    except subprocess.TimeoutExpired:
        raise tool_error(
            "GIT_TIMEOUT", f"git {' '.join(argv[:1])} exceeded {GIT_TIMEOUT_S}s and was killed"
        ) from None
    except OSError as e:
        raise tool_error(
            "GIT_UNAVAILABLE",
            f"cannot start git ({e.strerror or e})",
        ) from None


def _check_git_result(cp: subprocess.CompletedProcess[bytes], what: str) -> str:
    """Turn a non-zero git exit into a structured error; return stderr."""
    stderr = cp.stderr.decode("utf-8", errors="replace")
    if cp.returncode == 128 and "not a git repository" in stderr.lower():
        raise tool_error(
            "NOT_A_GIT_REPO",
            f"the workspace root is not inside a git repository "
            f"({stderr.strip().splitlines()[0] if stderr.strip() else 'git refused'})",
        )
    if cp.returncode != 0:
        first = stderr.strip().splitlines()[0] if stderr.strip() else ""
        raise tool_error(
            "GIT_ERROR",
            f"git {what} exited with code {cp.returncode}: {first or 'no stderr'}",
        )
    return stderr


def _unquote_c_style(path: str) -> str:
    """Undo git's C-style quoting of unusual paths.

    With core.quotepath=false only paths containing quotes, backslashes,
    or control characters stay quoted (wrapped in double quotes with
    character or octal escapes); those must be unquoted or every
    consumer sees the escaped form instead of the real filename. Octal
    escapes are raw BYTES: git emits a path's UTF-8 bytes one escape per
    byte, so consecutive octals accumulate and decode as one UTF-8 run.
    """
    if len(path) < 2 or not (path.startswith('"') and path.endswith('"')):
        return path
    body = path[1:-1]
    out: list[str] = []
    pending = bytearray()

    def flush() -> None:
        if pending:
            out.append(bytes(pending).decode("utf-8", errors="replace"))
            pending.clear()

    i = 0
    while i < len(body):
        ch = body[i]
        if ch != "\\" or i + 1 >= len(body):
            flush()
            out.append(ch)
            i += 1
            continue
        nxt = body[i + 1]
        if nxt in ('"', "\\"):
            flush()
            out.append(nxt)
            i += 2
        elif nxt == "t":
            flush()
            out.append("\t")
            i += 2
        elif nxt == "n":
            flush()
            out.append("\n")
            i += 2
        elif nxt in "01234567":
            octal = body[i + 1 : i + 4]
            try:
                pending.append(int(octal, 8))
                i += 4
            except ValueError:
                flush()
                out.append(ch)
                i += 1
        else:
            flush()
            out.append(ch)
            i += 1
    flush()
    return "".join(out)


def _parse_porcelain(stdout: str) -> tuple[str, list[dict]]:
    """Parse ``status --porcelain=v1 -b`` output into branch + entries.

    Rename/copy entries carry ``old -> new``; the entry keeps the new
    path in ``path`` and the original in ``old_path``.
    """
    branch = ""
    entries: list[dict] = []
    for raw in stdout.split("\n"):
        line = raw[:-1] if raw.endswith("\r") else raw
        if not line:
            continue
        if line.startswith("## "):
            branch = line[3:]
            continue
        if len(line) < 4:
            continue
        status, rest = line[:2], line[3:]
        entry: dict = {"status": status}
        if " -> " in rest and status[0] in ("R", "C"):
            old, new = rest.split(" -> ", 1)
            entry["old_path"] = _unquote_c_style(old)
            entry["path"] = _unquote_c_style(new)
        else:
            entry["path"] = _unquote_c_style(rest)
        entries.append(entry)
    return branch, entries


def _git_status(root: Path) -> dict:
    """Collect the working-tree status envelope for the workspace root."""
    cp = _run_git(root, "status", "--porcelain=v1", "-b")
    stderr = _check_git_result(cp, "status")
    stdout = cp.stdout.decode("utf-8", errors="replace")
    branch, entries = _parse_porcelain(stdout)
    output, truncated = _truncate_middle(stdout)
    warning = next((w for w in stderr.strip().splitlines() if w), "")
    return {
        "branch": branch,
        "entries": entries,
        "changed_files": len(entries),
        "note": f"git warning: {warning[:200]}" if warning else None,
        "truncated": truncated,
        "output": output,
    }


def _git_diff(root: Path, path: str, staged: bool) -> dict:
    """Collect a unified-diff envelope, optionally scoped to one caged path.

    ``--no-textconv`` and ``--no-ext-diff`` keep repository config from
    substituting its own filter or external diff command for the plain
    unified text."""
    argv = ["diff", "--no-textconv", "--no-ext-diff"]
    if staged:
        argv.append("--cached")
    rel = ""
    if path:
        try:
            rel = rel_posix(root, safe_resolve(root, path))
        except ValueError as e:
            raise tool_error("INVALID_ARGUMENT", f"cannot scope diff to {path!r}: {e}") from None
        argv += ["--", rel]
    cp = _run_git(root, *argv)
    _check_git_result(cp, "diff")
    stdout = cp.stdout.decode("utf-8", errors="replace")
    diff, truncated = _truncate_middle(stdout)
    return {
        "path": rel or None,
        "staged": staged,
        "truncated": truncated,
        "diff": diff,
    }


def make_git_tools(root: str | Path) -> list[StructuredTool]:
    """Build both read-only git tools bound to one workspace root."""
    root_path = Path(root).resolve()

    def git_status() -> dict:
        """Show the git status of the workspace working tree.

        Returns a JSON object: branch, entries (one per changed file:
        two-letter status code + path), changed_files, note (git
        warnings, if any), truncated, output (the raw porcelain listing,
        middle-elided when huge). Use it to see every dirty file -
        including changes made outside this conversation - before
        editing. Failures come back as
        {"error": {"code": ..., "message": ...}} - NOT_A_GIT_REPO when
        the workspace is not a git repository.
        """
        return _git_status(root_path)

    def git_diff(path: str = "", staged: bool = False) -> dict:
        """Show the git diff of the workspace.

        Returns a JSON object: path (null = all files), staged,
        truncated, diff (unified diff text, middle-elided when huge).
        Unstaged changes by default; staged=True shows what is staged
        for commit. Failures come back as
        {"error": {"code": ..., "message": ...}}.

        Args:
            path: Optional file path to scope the diff to, relative to
                the workspace root. Empty means all changed files.
            staged: When true, show staged (cached) changes instead of
                unstaged ones.
        """
        return _git_diff(root_path, path, staged)

    return [
        StructuredTool.from_function(
            git_status,
            name="git_status",
            handle_tool_error=True,
            parse_docstring=True,
            error_on_invalid_docstring=True,
        ),
        StructuredTool.from_function(
            git_diff,
            name="git_diff",
            handle_tool_error=True,
            parse_docstring=True,
            error_on_invalid_docstring=True,
        ),
    ]
