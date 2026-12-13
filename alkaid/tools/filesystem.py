"""Filesystem read tools.

Every tool is built against a workspace root captured in a closure, so the
root itself never appears in the model-facing schema. Paths supplied by the
model are resolved against that root and rejected when they escape it:
resolution follows symlinks and directory junctions, and containment is
checked case-insensitively on Windows with any Win32 verbatim ``\\?`` prefix
stripped, so a domain-internal verbatim path is accepted while every
escaping form is rejected.

Errors follow one wire format everywhere:

    {"error": {"code": "PATH_OUTSIDE_WORKSPACE", "message": "..."}}

The error is raised as a ToolException carrying that JSON as its first
constructor argument; with tool-level error handling enabled the payload
reaches the model verbatim in a ToolMessage whose status is "error".
Tool docstrings place their envelope description above the Args: section
on purpose: parse_docstring derives the model-visible tool description
from the blocks preceding Args:, so anything written below it never
reaches the model.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import stat as stat_module
import subprocess
from pathlib import Path, PurePath

from langchain_core.tools import StructuredTool, ToolException

MAX_FILE_BYTES = 2 * 1024 * 1024
"""Whole-file reads above this size are rejected; a window (offset/limit) is required."""

MAX_WINDOW_BYTES = 256 * 1024
"""Per-call payload cap for windowed reads; excess lines are dropped and flagged."""

MAX_READABLE_BYTES = 256 * 1024 * 1024
"""Absolute readability ceiling for any read mode, windowed included: files above
this are rejected outright instead of being loaded into memory (MemoryError is
not an OSError, so it could never become a structured tool error)."""

IGNORED_DIR_NAMES = frozenset(
    {".git", "__pycache__", "node_modules", ".venv", ".ruff_cache", ".pytest_cache"}
)
"""Directory names never listed, searched, or globbed into: version-control and
build/cache noise that would otherwise dominate every result."""

MAX_LIST_DEPTH = 16
"""Upper bound for the list_files depth argument itself."""

MAX_LIST_ENTRIES = 2000
"""Per-call cap on listed entries; excess tree content is truncated and flagged."""

MAX_WALK_ENTRIES = 20_000
"""Safety cap on directory entries scanned by one listing, search, or glob
call, bounding workspaces with pathological breadth even when the match set
is small."""

MAX_GLOB_RESULTS = 500
"""Per-call cap on glob matches returned; the total count is still reported."""

MAX_SEARCH_RESULTS = 200
"""Upper bound for the search_text max_results argument itself."""

MAX_SEARCH_FILE_BYTES = 2 * 1024 * 1024
"""Files above this size are skipped by content search and counted in the note."""

MAX_CONTEXT_LINES = 10
"""Upper bound for the search_text context_lines argument itself."""

LINE_PREVIEW_CHARS = 400
"""Per-match cap on the matched line's preview text."""

CONTEXT_PREVIEW_CHARS = 2000
"""Per-match cap on the joined context window text."""

SEARCH_TIMEOUT_S = 10.0
"""Wall-clock budget for one ripgrep subprocess; on expiry the pure-Python
engine takes over instead."""

_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")
"""Matches glob patterns that look like a Windows drive specification."""

_VERBATIM_PREFIX = "\\\\?\\"
_VERBATIM_UNC_PREFIX = "\\\\?\\UNC\\"


def _tool_error(code: str, message: str) -> ToolException:
    """Build a ToolException whose payload is a structured JSON error object.

    The exception is returned, not raised, so the call site owns the raise
    (and its "from" chaining) while this helper stays a pure factory.
    """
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


def _strip_verbatim_prefix(path_str: str) -> str:
    """Drop Win32 verbatim prefixes so plain containment comparison works.

    ``\\?\\C:\\x`` becomes ``C:\\x`` and ``\\?\\UNC\\server\\share`` becomes
    ``\\\\server\\share``; everything else is returned unchanged. resolve()
    keeps such prefixes on Windows, and normcase does not remove them.
    """
    if path_str.startswith(_VERBATIM_UNC_PREFIX):
        return "\\\\" + path_str[len(_VERBATIM_UNC_PREFIX) :]
    if path_str.startswith(_VERBATIM_PREFIX):
        return path_str[len(_VERBATIM_PREFIX) :]
    return path_str


def _normcase_plain(path: Path | str) -> str:
    """normcase applied to a path with any verbatim prefix removed first."""
    return os.path.normcase(_strip_verbatim_prefix(str(path)))


def _inside_cage(root_norm: str, path: Path | str) -> bool:
    """True iff ``path`` (already resolved) is the cage root or under it.

    ``root_norm`` must be precomputed with ``_normcase_plain``. A separator is
    appended only when needed so that drive-root cages (``E:\\``) work too.
    """
    cand = _normcase_plain(path)
    sep = "" if root_norm.endswith(os.sep) else os.sep
    return cand == root_norm or cand.startswith(root_norm + sep)


_DIRENTRY_HAS_IS_JUNCTION = callable(getattr(os.DirEntry, "is_junction", None))


def _is_reparse_point(entry: os.DirEntry) -> bool:
    """True for symlinks and directory junctions (reparse points).

    Both are classed as links: never followed by the walkers, never
    descended into by listings. is_symlink() alone misses junctions on
    Windows, hence the is_junction() fallback.
    """
    if entry.is_symlink():
        return True
    return _DIRENTRY_HAS_IS_JUNCTION and entry.is_junction()


def safe_resolve(root: Path, path: str) -> Path:
    """Resolve a model-supplied path against the workspace root, or reject it.

    The candidate is resolved (following symlinks and junctions) and must
    land inside the root; comparison is case-insensitive on Windows and
    blind to verbatim prefixes. NUL bytes never reach the filesystem API.
    Raises PATH_OUTSIDE_WORKSPACE for escapes and IO_ERROR when resolution
    itself fails; both are structured ToolExceptions.
    """
    if "\x00" in path:
        raise _tool_error("INVALID_ARGUMENT", f"path contains a NUL byte: {path!r}")
    try:
        root_norm = _normcase_plain(root.resolve())
        candidate = Path(_strip_verbatim_prefix(str((root / path).resolve())))
    except OSError as e:
        raise _tool_error("IO_ERROR", f"cannot resolve {path!r}: {e.strerror or e}") from None
    if not _inside_cage(root_norm, candidate):
        raise _tool_error("PATH_OUTSIDE_WORKSPACE", f"{path!r} resolves outside the workspace root")
    return candidate


def _rel_posix(root: Path, candidate: Path) -> str:
    """Workspace-relative posix path for an already-caged candidate."""
    rel = os.path.relpath(str(candidate), str(root))
    return rel.replace("\\", "/")


def _resolve_existing_dir(root: Path, path: str) -> Path:
    """safe_resolve plus existence/directory checks for directory-base tools."""
    base = safe_resolve(root, path)
    try:
        if not base.exists():
            raise _tool_error("FILE_NOT_FOUND", f"no such directory: {path or '.'}")
        if not base.is_dir():
            raise _tool_error("NOT_A_DIRECTORY", f"{path or '.'} is a file, not a directory")
    except OSError as e:
        raise _tool_error("IO_ERROR", f"cannot inspect {path or '.'!r}: {e.strerror or e}") from None
    return base


# ---------------------------------------------------------------------------
# read_file
# ---------------------------------------------------------------------------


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

    candidate = safe_resolve(root, path)
    try:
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
        "path": _rel_posix(root, candidate),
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

        Returns a JSON object: path, total_lines, offset, lines_read,
        truncated, note, ends_with_newline, encoding, content. Lines are
        delimited by \\n only. Failures come back as
        {"error": {"code": ..., "message": ...}} - report them honestly.

        Args:
            path: File path relative to the workspace root. Paths that
                resolve outside the root are rejected.
            offset: 1-based line number to start reading from.
            limit: Maximum number of lines to return. 0 means read to the
                end of the file; files above the whole-file size cap then
                require an explicit window.
        """
        return _read_file(root_path, path, offset, limit)

    # handle_tool_error=True turns a ToolException into a ToolMessage whose
    # content is exactly e.args[0] (the JSON error object) with status="error",
    # so failures flow back to the model instead of crashing the graph.
    # parse_docstring=True wires the Args section into the model-visible
    # schema as parameter descriptions; error_on_invalid_docstring=True makes
    # a mismatch between docstring parameters and the signature fail at
    # tool-construction time (this call), not later in a run.
    return StructuredTool.from_function(
        read_file,
        name="read_file",
        handle_tool_error=True,
        parse_docstring=True,
        error_on_invalid_docstring=True,
    )


# ---------------------------------------------------------------------------
# list_files
# ---------------------------------------------------------------------------


def _list_files(root: Path, path: str, max_depth: int) -> dict:
    """List the workspace tree under one directory as a JSON envelope.

    Entries are children at depth 1..max_depth below the base. Reparse
    points (symlinks, junctions) are listed as symlink entries, never
    descended into and never sized through, so a link pointing outside
    the cage can neither leak outside content nor its size. Version-
    control and cache directories are skipped and disclosed via
    ignored_dirs.
    """
    if not 1 <= max_depth <= MAX_LIST_DEPTH:
        raise _tool_error(
            "INVALID_ARGUMENT", f"max_depth must be between 1 and {MAX_LIST_DEPTH}, got {max_depth}"
        )
    base = _resolve_existing_dir(root, path)

    entries: list[dict] = []
    ignored_seen: set[str] = set()
    scanned = 0
    unreadable = 0
    truncated = False
    stop_reasons: list[str] = []
    seen_dirs: set[str] = set()

    stack: list[tuple[Path, int]] = [(base, 0)]
    while stack:
        current, depth = stack.pop()
        # Resolved-path memo: each distinct directory is scanned once, and
        # directory cycles (possible on exotic filesystems) cannot loop.
        try:
            rkey = _normcase_plain(current.resolve())
        except OSError:
            continue
        if rkey in seen_dirs:
            continue
        seen_dirs.add(rkey)
        try:
            with os.scandir(current) as it:
                children = sorted(it, key=lambda e: e.name)
        except OSError:
            unreadable += 1
            continue
        for entry in children:
            scanned += 1
            if scanned > MAX_WALK_ENTRIES:
                truncated = True
                stop_reasons.append(f"scan cap of {MAX_WALK_ENTRIES} entries reached")
                stack.clear()
                break
            if entry.name in IGNORED_DIR_NAMES:
                ignored_seen.add(entry.name)
                continue
            try:
                is_link = _is_reparse_point(entry)
                is_dir = entry.is_dir(follow_symlinks=True)
                # never stat through a link: sizes come from the entry itself,
                # so an outside target's size cannot leak through a symlink
                size = None if (is_dir or is_link) else entry.stat(follow_symlinks=False).st_size
            except OSError:
                unreadable += 1
                continue
            kind = "symlink" if is_link else ("dir" if is_dir else "file")
            entries.append({"path": _rel_posix(root, Path(entry.path)), "type": kind, "size": size})
            if len(entries) >= MAX_LIST_ENTRIES:
                truncated = True
                stop_reasons.append(f"entry cap of {MAX_LIST_ENTRIES} reached")
                stack.clear()
                break
            # Scanning a dir at depth k lists its children at depth k+1, so a
            # dir is descended into only while k+2 stays within max_depth.
            if kind == "dir" and depth + 2 <= max_depth:
                stack.append((Path(entry.path), depth + 1))

    if unreadable:
        stop_reasons.append(f"{unreadable} entries could not be read")
    entries.sort(key=lambda e: e["path"])
    return {
        "path": _rel_posix(root, base) or ".",
        "max_depth": max_depth,
        "entries": entries,
        "entries_returned": len(entries),
        "truncated": truncated,
        "note": "; ".join(stop_reasons) or None,
        "ignored_dirs": sorted(ignored_seen),
    }


def make_list_files_tool(root: str | Path) -> StructuredTool:
    """Build the list_files tool bound to a workspace root."""
    root_path = Path(root).resolve()

    def list_files(path: str = "", max_depth: int = 4) -> dict:
        """List files and directories under a workspace path as a tree.

        Returns a JSON object: path, max_depth, entries (each with path,
        type file|dir|symlink, and size in bytes for files), entries_returned,
        truncated, note, ignored_dirs. Version-control and cache directories
        (.git, node_modules, ...) are skipped and named in ignored_dirs;
        symbolic links and junctions are listed but never followed.
        Failures come back as {"error": {"code": ..., "message": ...}}.

        Args:
            path: Directory (workspace-relative) to list; "" means the
                workspace root. Paths that resolve outside the root are
                rejected.
            max_depth: Maximum depth of listed entries below that directory
                (1 lists only its direct children).
        """
        return _list_files(root_path, path, max_depth)

    return StructuredTool.from_function(
        list_files,
        name="list_files",
        handle_tool_error=True,
        parse_docstring=True,
        error_on_invalid_docstring=True,
    )


# ---------------------------------------------------------------------------
# shared walker (search_text fallback engine + glob_files)
# ---------------------------------------------------------------------------


def _collect_files(base: Path) -> tuple[list[Path], bool]:
    """Collect regular-file paths under base without following reparse points.

    Symlinks and junctions are skipped entirely (matching ripgrep's default
    no-follow traversal), so the walk stays inside the cage by construction:
    it descends only into real directories below the base. A resolved-path
    memo scans each distinct directory once and breaks cycles on filesystems
    that allow them. Returns (files, scan_truncated).
    """
    files: list[Path] = []
    scanned = 0
    scan_truncated = False
    seen_dirs: set[str] = set()
    stack: list[Path] = [base]
    while stack:
        current = stack.pop()
        try:
            rkey = _normcase_plain(current.resolve())
        except OSError:
            continue
        if rkey in seen_dirs:
            continue
        seen_dirs.add(rkey)
        try:
            with os.scandir(current) as it:
                children = list(it)
        except OSError:
            continue
        for entry in children:
            scanned += 1
            if scanned > MAX_WALK_ENTRIES:
                scan_truncated = True
                stack.clear()
                break
            if entry.name in IGNORED_DIR_NAMES:
                continue
            try:
                if _is_reparse_point(entry):
                    continue  # links are never followed by this walker
                if entry.is_dir(follow_symlinks=True):
                    stack.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    files.append(Path(entry.path))
            except OSError:
                continue
    return files, scan_truncated


# ---------------------------------------------------------------------------
# glob_files
# ---------------------------------------------------------------------------


def _validate_glob_pattern(pattern: str) -> str:
    """Normalize a glob pattern to posix separators and reject escaping forms.

    Absolute-looking patterns (leading "/", a drive letter, verbatim or UNC
    prefixes) and ".." components are rejected before any matching happens;
    matching is performed against workspace-relative paths only.
    """
    if not pattern or not pattern.strip():
        raise _tool_error("INVALID_ARGUMENT", "pattern must not be empty")
    if "\x00" in pattern:
        raise _tool_error("INVALID_ARGUMENT", "pattern contains a NUL byte")
    normalized = pattern.replace("\\", "/")
    if normalized.startswith(("/", "//")) or _WIN_DRIVE_RE.match(normalized):
        raise _tool_error(
            "INVALID_ARGUMENT", f"pattern must be workspace-relative, got {pattern!r}"
        )
    parts = [p for p in normalized.split("/") if p not in ("", ".")]
    if not parts:
        raise _tool_error("INVALID_ARGUMENT", f"pattern has no components, got {pattern!r}")
    if any(p == ".." for p in parts):
        raise _tool_error(
            "INVALID_ARGUMENT", f"pattern must not contain '..' components, got {pattern!r}"
        )
    return "/".join(parts)


def _glob_files(root: Path, pattern: str, path: str) -> dict:
    """Match file paths under one directory against a glob pattern.

    Files only; the pattern is matched with pathlib full_match semantics
    (** crosses directories, * does not, case-insensitive on Windows).
    """
    clean_pattern = _validate_glob_pattern(pattern)
    base = _resolve_existing_dir(root, path)
    files, scan_truncated = _collect_files(base)

    matches: list[str] = []
    for file in files:
        rel = _rel_posix(root, file)
        try:
            if PurePath(rel).full_match(clean_pattern):
                matches.append(rel)
        except (re.error, ValueError) as e:
            raise _tool_error(
                "INVALID_ARGUMENT", f"invalid glob pattern {pattern!r}: {e}"
            ) from None
    matches.sort()
    truncated = len(matches) > MAX_GLOB_RESULTS
    notes: list[str] = []
    if truncated:
        notes.append(f"result cap of {MAX_GLOB_RESULTS} reached of {len(matches)} matches")
    if scan_truncated:
        notes.append(f"scan capped at {MAX_WALK_ENTRIES} entries; results may be incomplete")
    return {
        "pattern": pattern,
        "path": _rel_posix(root, base) or ".",
        "matches": matches[:MAX_GLOB_RESULTS],
        "matches_returned": min(len(matches), MAX_GLOB_RESULTS),
        "total_matched": len(matches),
        "truncated": truncated,
        "note": "; ".join(notes) or None,
    }


def make_glob_files_tool(root: str | Path) -> StructuredTool:
    """Build the glob_files tool bound to a workspace root."""
    root_path = Path(root).resolve()

    def glob_files(pattern: str, path: str = "") -> dict:
        """Find files by name pattern under a workspace directory.

        Returns a JSON object: pattern, path, matches (sorted relative
        paths), matches_returned, total_matched, truncated, note.
        Version-control and cache directories are skipped. Failures come
        back as {"error": {"code": ..., "message": ...}}.

        Args:
            pattern: Glob pattern matched against workspace-relative paths.
                "**" crosses directories ("**/*.py" everywhere, "*.py" only
                the top level); a pattern with a leading "/" or drive letter
                is rejected. Files only - directories never match.
            path: Directory (workspace-relative) to search in; "" means the
                workspace root.
        """
        return _glob_files(root_path, pattern, path)

    return StructuredTool.from_function(
        glob_files,
        name="glob_files",
        handle_tool_error=True,
        parse_docstring=True,
        error_on_invalid_docstring=True,
    )


# ---------------------------------------------------------------------------
# search_text
# ---------------------------------------------------------------------------


class _RgError(Exception):
    """Internal signal: ripgrep could not be trusted; the walker takes over."""


def _filter_matches(rel: str, glob_filter: str) -> bool:
    """Apply the include filter with ripgrep's semantics.

    A filter without "/" matches the file's basename at any depth; one with
    "/" is matched against the workspace-relative path, where "*" does not
    cross separators.
    """
    if "/" in glob_filter:
        try:
            return PurePath(rel).full_match(glob_filter)
        except (re.error, ValueError):
            return False
    return fnmatch.fnmatch(rel.rsplit("/", 1)[-1], glob_filter)


def _join_rel(base_rel: str, rel: str) -> str:
    """Join a base-relative rg path onto the workspace-relative base."""
    return rel if base_rel == "." else f"{base_rel}/{rel}"


def _rg_search(
    rg_path: str,
    base: Path,
    base_rel: str,
    pattern: str,
    ignore_case: bool,
) -> tuple[list[tuple[str, int]], int]:
    """Run ripgrep under base and collect (workspace-relative path, line).

    Returns (hits, malformed_events). Raises _RgError whenever ripgrep
    misbehaves (a pattern the Rust regex engine rejects, exit codes other
    than 0/1, spawn failure, timeout) so the caller falls back to the
    pure-Python engine. The file-name filter is NOT passed to ripgrep:
    hits are filtered by the caller, so both engines apply the same
    inclusion rule. Output is fully buffered and parsed whole (bounded by
    the workspace content), so the caller can compute an exact total.
    """
    argv = [rg_path, "--json", "--hidden", "--no-ignore", "-e", pattern]
    if ignore_case:
        argv.append("-i")
    for name in sorted(IGNORED_DIR_NAMES):
        # Two exclusion forms: the entry itself (file or dir, any depth) and
        # anything under it - matching the walkers' name-based skip, which
        # ignores entries of any kind carrying a noise name.
        argv += ["-g", f"!**/{name}", "-g", f"!**/{name}/**"]
    argv += ["--", "."]
    try:
        completed = subprocess.run(
            argv, cwd=str(base), capture_output=True, timeout=SEARCH_TIMEOUT_S
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise _RgError(f"{type(e).__name__}: {e}") from None

    stderr_excerpt = completed.stderr.decode("utf-8", errors="replace").strip()
    if completed.returncode not in (0, 1):
        first = stderr_excerpt.splitlines()[0] if stderr_excerpt else ""
        reason = first or f"exit code {completed.returncode}"
        raise _RgError(reason)

    hits: list[tuple[str, int]] = []
    malformed = 0
    stdout = completed.stdout.decode("utf-8", errors="replace")
    # Split on "\n" only: str.splitlines would also cut on U+2028/U+2029/
    # U+0085, which ripgrep legally emits unescaped inside JSON string fields,
    # fracturing a single event into unparseable halves.
    for raw_line in stdout.split("\n"):
        if raw_line.endswith("\r"):
            raw_line = raw_line[:-1]
        if not raw_line.strip():
            continue
        try:
            event = json.loads(raw_line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if not isinstance(event, dict):
            malformed += 1  # not real ripgrep: an executable emitting non-object JSON
            continue
        if event.get("type") != "match":
            continue
        try:
            data = event["data"]
            text = data["path"]["text"]
            line_number = data["line_number"]
        except (TypeError, KeyError):
            malformed += 1  # unexpected event shape: count it, never crash on it
            continue
        if not isinstance(text, str) or not isinstance(line_number, int):
            malformed += 1
            continue
        rel = text.replace("\\", "/")
        if rel.startswith("./"):
            rel = rel[2:]
        hits.append((_join_rel(base_rel, rel), line_number))
    return hits, malformed


def _preview(text: str, cap: int) -> tuple[str, bool]:
    """Truncate preview text to cap chars, flagged with an ellipsis."""
    if len(text) <= cap:
        return text, False
    return text[:cap] + "…", True


def _search_text(
    root: Path,
    pattern: str,
    path: str,
    glob_filter: str,
    max_results: int,
    context_lines: int,
    ignore_case: bool,
) -> dict:
    """Search file contents by regular expression and report matched lines.

    Preferred engine is a ripgrep subprocess; on any ripgrep failure the
    pure-Python walker takes over. The file-name filter is applied by this
    function itself (never by ripgrep), so both engines enforce the same
    inclusion rule. Every reported hit is re-verified against the pattern
    after the file is read, so a file that changed mid-search can not
    smuggle in a stale line.
    """
    if not 1 <= max_results <= MAX_SEARCH_RESULTS:
        raise _tool_error(
            "INVALID_ARGUMENT",
            f"max_results must be between 1 and {MAX_SEARCH_RESULTS}, got {max_results}",
        )
    if not 0 <= context_lines <= MAX_CONTEXT_LINES:
        raise _tool_error(
            "INVALID_ARGUMENT",
            f"context_lines must be between 0 and {MAX_CONTEXT_LINES}, got {context_lines}",
        )
    if "\x00" in pattern:
        # re.compile accepts the raw byte, but a subprocess argv cannot carry
        # it (the OS raises ValueError), so it is malformed input up front
        raise _tool_error("INVALID_ARGUMENT", "pattern contains a NUL byte")
    try:
        regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
    except re.error as e:
        raise _tool_error("INVALID_ARGUMENT", f"invalid regular expression {pattern!r}: {e}") from None

    base = _resolve_existing_dir(root, path)
    if glob_filter:
        glob_filter = _validate_glob_pattern(glob_filter)
    base_rel = _rel_posix(root, base) or "."
    notes: list[str] = []

    engine = "python"
    hits: list[tuple[str, int]] = []
    rg_path = shutil.which("rg")
    # A PATHEXT-resolved script shim (.bat/.cmd) re-enters cmd.exe, whose
    # quoting rules break argument isolation; only real executables run.
    # PATHEXT resolution is a Windows thing: elsewhere the suffix check
    # would reject the genuine suffix-less rg binary, so it is gated on nt.
    if (
        rg_path is not None
        and os.name == "nt"
        and Path(rg_path).suffix.lower() not in {".exe", ".com"}
    ):
        rg_path = None
    if rg_path:
        try:
            hits, malformed = _rg_search(rg_path, base, base_rel, pattern, ignore_case)
        except _RgError as e:
            notes.append(f"ripgrep failed ({e}); python walker used instead")
        else:
            engine = "rg"
            if malformed:
                notes.append(f"{malformed} unparseable ripgrep events skipped")

    oversized = binary = unreadable = 0
    if engine == "python":
        files, scan_truncated = _collect_files(base)
        if scan_truncated:
            notes.append(f"scan capped at {MAX_WALK_ENTRIES} entries; results may be incomplete")
        for file in files:
            rel = _rel_posix(root, file)
            if glob_filter and not _filter_matches(rel, glob_filter):
                continue
            try:
                if file.stat().st_size > MAX_SEARCH_FILE_BYTES:
                    oversized += 1
                    continue
                data = file.read_bytes()
            except OSError:
                unreadable += 1
                continue
            if b"\x00" in data:
                binary += 1
                continue  # binary-looking content is disclosed via the note
            text, _codec = _decode(data)
            lines = text.split("\n")
            if lines and lines[-1] == "":
                lines.pop()
            for i, line in enumerate(lines):
                if regex.search(line):
                    hits.append((rel, i + 1))

    if glob_filter:
        # uniform post-filter: the include rule lives here, not in ripgrep,
        # so the two engines cannot drift apart
        hits = [hit for hit in hits if _filter_matches(hit[0], glob_filter)]
    total = len(hits)

    truncated = len(hits) > max_results
    hits = hits[:max_results]
    if truncated:
        notes.append(f"result cap of {max_results} reached of {total} matched lines")

    matches: list[dict] = []
    stale = 0
    current_rel: str | None = None
    current_skip: str | None = None
    lines: list[str] = []
    for rel, line_no in sorted(hits):
        if rel != current_rel:
            current_rel = rel
            current_skip = None
            lines = []
            try:
                candidate = safe_resolve(root, rel)
                if candidate.stat().st_size > MAX_SEARCH_FILE_BYTES:
                    current_skip = "oversized"
                    oversized += 1
                else:
                    data = candidate.read_bytes()
                    if b"\x00" in data:
                        current_skip = "binary"
                        binary += 1
                    else:
                        text, _codec = _decode(data)
                        lines = text.split("\n")
                        if lines and lines[-1] == "":
                            lines.pop()
            except (OSError, ToolException):
                current_skip = "unreadable"
                unreadable += 1
        if current_skip:
            continue
        if not 1 <= line_no <= len(lines):
            stale += 1
            continue
        line = lines[line_no - 1]
        if not regex.search(line):
            # ripgrep and the walker raced a file rewrite: drop the stale hit
            stale += 1
            continue
        preview, line_truncated = _preview(line, LINE_PREVIEW_CHARS)
        context: str | None = None
        if context_lines:
            lo = max(0, line_no - 1 - context_lines)
            hi = min(len(lines), line_no + context_lines)
            context, _ = _preview("\n".join(lines[lo:hi]), CONTEXT_PREVIEW_CHARS)
        matches.append(
            {
                "path": rel,
                "line_number": line_no,
                "line": preview,
                "line_truncated": line_truncated,
                "context": context,
            }
        )
    if stale:
        notes.append(f"{stale} stale hits dropped")
    if oversized:
        notes.append(f"{oversized} files above {MAX_SEARCH_FILE_BYTES} bytes skipped")
    if binary:
        notes.append(f"{binary} binary-looking files skipped")
    if unreadable:
        notes.append(f"{unreadable} files unreadable")
    return {
        "pattern": pattern,
        "path": base_rel,
        "glob": glob_filter or None,
        "ignore_case": ignore_case,
        "max_results": max_results,
        "context_lines": context_lines,
        "engine": engine,
        "matches": matches,
        "matches_returned": len(matches),
        "total_matched": total,
        "truncated": truncated,
        "note": "; ".join(notes) or None,
    }


def make_search_text_tool(root: str | Path) -> StructuredTool:
    """Build the search_text tool bound to a workspace root."""
    root_path = Path(root).resolve()

    def search_text(
        pattern: str,
        path: str = "",
        glob: str = "",
        max_results: int = 50,
        context_lines: int = 0,
        ignore_case: bool = False,
    ) -> dict:
        """Search file contents under the workspace with a regular expression.

        Returns a JSON object: pattern, path, glob, engine ("rg" or
        "python"), matches (each with path, line_number, a preview of the
        line, line_truncated, and optional context), matches_returned,
        total_matched, truncated, note. Symbolic links are not followed.
        Failures come back as {"error": {"code": ..., "message": ...}}.

        Args:
            pattern: Python `re` regular expression, matched line by line.
            path: Directory (workspace-relative) to restrict the search to;
                "" searches the whole workspace.
            glob: Optional file-name filter, e.g. "*.py". A filter without
                "/" matches the file's basename; one with "/" is matched
                against the workspace-relative path.
            max_results: Maximum number of matched lines to return.
            context_lines: Number of context lines above and below each hit
                (the hit line itself included in the window).
            ignore_case: Case-insensitive matching.
        """
        return _search_text(root_path, pattern, path, glob, max_results, context_lines, ignore_case)

    return StructuredTool.from_function(
        search_text,
        name="search_text",
        handle_tool_error=True,
        parse_docstring=True,
        error_on_invalid_docstring=True,
    )


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------


def make_filesystem_tools(root: str | Path) -> list[StructuredTool]:
    """Build the full read-only filesystem tool set bound to one workspace."""
    return [
        make_read_file_tool(root),
        make_list_files_tool(root),
        make_search_text_tool(root),
        make_glob_files_tool(root),
    ]