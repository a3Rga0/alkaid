"""Filesystem edit tools: whole-file writes and in-place text replacement.

These tools share the workspace cage and error wire format from the
package-internal alkaid.tools._cage module; everything here is additive on
top of it:

- write_file replaces one file's whole content through a same-directory
  temporary file plus os.replace, so a crash or failure mid-write can never
  leave a half-written target: the destination's bytes do not change until
  the final rename, and the temporary file is removed on every failure path.
- replace_in_file and multi_edit change only matched spans of text already
  read from disk. Matching is exact and, without replace_all, must be
  unique: zero matches report the closest-looking region instead of
  guessing, several matches are refused with their line numbers. multi_edit
  applies the whole batch in memory and writes once, so a failure in any
  single edit leaves the file untouched.
- Each tool returns a (content, artifact) pair via
  response_format="content_and_artifact": content is the JSON envelope the
  model reads (it embeds the unified diff), artifact is the same envelope
  as a dict for UI-side consumers. The artifact half only materializes when
  the tool runs through a full tool-call dict (as ToolNode does); invoking
  the tool with plain arguments returns the content half alone.
- All three tools serialize on one process-wide lock. Each is a
  read-modify-write over shared files, and tool calls proposed in a single
  assistant message execute concurrently: without the lock, two edits to
  the same file both read the pre-write state and one change is silently
  lost while both results claim success.
- Writes refuse targets inside .git at any depth, under any Windows alias
  spelling of a ".git" component (case, trailing dots or spaces, alternate
  data streams), and re-verify the destination right before the rename.
  Hooks and config stored there execute with the user's privileges at the
  next git operation, so an agent write into them is code execution by
  proxy; listings already hide these directories, the write side refuses
  them outright.

Idempotency, for callers that may replay interrupted executions:
write_file is idempotent (replaying the same call converges to the same
bytes), while replace_in_file and multi_edit are not (once applied, the
old_string no longer matches and a replay fails with STRING_NOT_FOUND).

Errors follow the shared wire format:

    {"error": {"code": "STRING_NOT_FOUND", "message": "..."}}

Tool docstrings keep their envelope description above the Args: section
for the same reason as the read tools: parse_docstring builds the
model-visible description from pre-Args blocks only.
"""

from __future__ import annotations

import difflib
import json
import os
import stat as stat_module
import tempfile
import threading
from pathlib import Path

from langchain_core.tools import StructuredTool, ToolException
from pydantic import BaseModel, Field

from alkaid.tools._cage import (
    decode,
    inside_cage,
    normcase_plain,
    rel_posix,
    safe_resolve,
    tool_error,
)

MAX_WRITE_BYTES = 2 * 1024 * 1024
"""Upper bound for the encoded size of anything this module writes, whether
a whole-file replacement or the result of an in-place edit."""

MAX_EDIT_FILE_BYTES = 2 * 1024 * 1024
"""Files above this size are rejected by the in-place edit tools: they are
fully loaded, matched, and rewritten in memory, so a hard ceiling belongs
here rather than in a caller's hope. Overwrites of larger files succeed but
skip the diff (disclosed via the envelope note)."""

MAX_DIFF_CHARS = 50_000
"""Per-call cap on the unified diff embedded in the envelope (and echoed to
the model); longer diffs are cut at a line boundary and flagged."""

MAX_LINE_NUMBERS = 50
"""Cap on line numbers listed in edit envelopes; the replacement count is
always reported in full."""

AMBIGUOUS_LINES_SHOWN = 20
"""Line numbers listed in the AMBIGUOUS_MATCH error message; the match count
itself is always reported in full."""

TMP_PREFIX = ".alkaid-tmp-"
"""Name prefix for atomic-write temporary files; tests assert no residue."""

CLOSEST_CONTEXT_LINES = 3
"""Lines of context above and below the best fragment in a no-match error."""

CLOSEST_PREVIEW_LINES = 15
"""Total line budget for the closest-fragment preview in a no-match error."""

CLOSEST_LINE_CHARS = 200
"""Per-line character cap inside the closest-fragment preview."""

_SLIDE_LINE_BUDGET = 5_000_000
"""Line-count budget for the sliding-window similarity scan; above it the
longest-common-block fallback is used instead, bounding worst-case work on
pathologically tall files."""

_EDIT_LOCK = threading.Lock()
"""Process-wide lock serializing every edit tool's read-modify-write span:
from loading the current content to the final atomic rename."""

FILE_EDIT_TOOL_NAMES = frozenset({"write_file", "replace_in_file", "multi_edit"})
"""Names of every tool in this module; used by trace printers that want to
echo diffs for successful edits."""


class EditSpec(BaseModel):
    """One replacement inside a multi_edit batch."""

    old_string: str = Field(
        description="Exact text to find (must match uniquely unless replace_all is set)."
    )
    new_string: str = Field(description="Replacement text; empty string deletes the matched text.")
    replace_all: bool = Field(
        default=False,
        description="Replace every occurrence instead of requiring a unique match.",
    )


def _envelope(payload: dict) -> tuple[str, dict]:
    """Package an envelope as the (content, artifact) pair every edit tool returns."""
    return json.dumps(payload, ensure_ascii=False), payload


def _encode_utf8(text: str, what: str) -> bytes:
    """Encode text as UTF-8, refusing unpaired surrogates up front.

    Tool arguments arrive as parsed JSON, which accepts lone-surrogate
    escapes; str.encode would then raise UnicodeEncodeError - not a
    ToolException - and escape the structured error contract entirely.
    """
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError:
        raise tool_error(
            "INVALID_ARGUMENT",
            f"{what} contains unpaired surrogate code points that cannot be encoded as UTF-8",
        ) from None


def _build_diff(old_text: str, new_text: str, rel: str) -> tuple[str, bool]:
    """Unified diff between two texts, capped to MAX_DIFF_CHARS.

    Lines are split on "\\n" only (carriage returns stay inside the line
    content, matching the read tools' line semantics). Returns
    (diff_text, truncated); the diff is empty when the texts are equal.
    """
    diff = "\n".join(
        difflib.unified_diff(
            old_text.split("\n"),
            new_text.split("\n"),
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
            lineterm="",
        )
    )
    if len(diff) <= MAX_DIFF_CHARS:
        return diff, False
    cut = diff[:MAX_DIFF_CHARS]
    boundary = cut.rfind("\n")
    if boundary >= 0:
        cut = cut[: boundary + 1]
    return cut + "… (diff truncated) …", True


def _find_all(text: str, needle: str) -> list[int]:
    """Non-overlapping match positions of a non-empty needle, in order."""
    positions: list[int] = []
    start = 0
    while True:
        idx = text.find(needle, start)
        if idx < 0:
            return positions
        positions.append(idx)
        start = idx + len(needle)


def _line_numbers(text: str, positions: list[int]) -> list[int]:
    """1-based line numbers for match positions in the given text.

    A match starting at offset 0 is on line 1.
    """
    return [text.count("\n", 0, pos) + 1 for pos in positions]


def _preview_numbered(lines: list[str], start_index: int) -> str:
    """Render a slice of file lines with absolute 1-based line numbers.

    ``lines`` is the already-sliced window; ``start_index`` is its 0-based
    position in the whole file, so the first rendered number is
    ``start_index + 1``.
    """
    rendered = []
    for offset, line in enumerate(lines):
        rendered.append(f"{start_index + offset + 1:>6} | {line[:CLOSEST_LINE_CHARS]}")
    return "\n".join(rendered)


def _closest_span(text: str, needle: str) -> str:
    """The region of text that most resembles needle, for error messages.

    A window of exactly len(needle) lines slides over the text; the window
    with the highest SequenceMatcher ratio wins (quick_ratio prefilters).
    Very tall inputs skip the slide and anchor on the longest common block
    instead. The winner is returned as a numbered fragment with a few lines
    of context, capped in both line count and per-line width.
    """
    text_lines = text.split("\n")
    needle_lines = needle.split("\n")
    n = len(needle_lines)
    if n == 0 or not text_lines:
        return ""
    window_count = max(1, len(text_lines) - n + 1)
    if window_count * n <= _SLIDE_LINE_BUDGET:
        matcher = difflib.SequenceMatcher(None, needle, "", autojunk=False)
        best_ratio = -1.0
        best_start = 0
        for start in range(window_count):
            matcher.set_seq2("\n".join(text_lines[start : start + n]))
            if matcher.quick_ratio() <= best_ratio:
                continue
            ratio = matcher.ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_start = start
    else:
        block = difflib.SequenceMatcher(None, text, needle, autojunk=False).find_longest_match(
            0, len(text), 0, len(needle)
        )
        best_start = text.count("\n", 0, block.a)
    lo = max(0, best_start - CLOSEST_CONTEXT_LINES)
    hi = min(len(text_lines), best_start + n + CLOSEST_CONTEXT_LINES)
    if hi - lo > CLOSEST_PREVIEW_LINES:
        hi = lo + CLOSEST_PREVIEW_LINES
    return _preview_numbered(text_lines[lo:hi], lo)


def _no_match_error(rel: str, text: str, old_string: str) -> ToolException:
    """Build the STRING_NOT_FOUND error with the closest-looking fragment."""
    span = _closest_span(text, old_string)
    message = (
        f"old_string not found in {rel}. "
        f"Closest-looking region (line numbers on the left):\n{span}"
    )
    return tool_error("STRING_NOT_FOUND", message)


def _ambiguous_error(rel: str, text: str, positions: list[int]) -> ToolException:
    """Build the AMBIGUOUS_MATCH error listing where the matches are."""
    lines = _line_numbers(text, positions)
    shown = ", ".join(str(no) for no in lines[:AMBIGUOUS_LINES_SHOWN])
    if len(lines) > AMBIGUOUS_LINES_SHOWN:
        shown += ", …"
    message = (
        f"old_string matches {len(lines)} places in {rel} (lines {shown}). "
        "Include more surrounding lines to make it unique, or pass replace_all=true."
    )
    return tool_error("AMBIGUOUS_MATCH", message)


def _apply_edits(
    text: str,
    edits: list[tuple[str, str, bool]],
    rel: str,
) -> tuple[str, int, list[int], str | None]:
    """Apply (old, new, replace_all) replacements sequentially, in memory.

    Each edit sees the result of the previous one. Any failed match raises
    before the caller writes anything, which is what makes a whole
    multi-edit batch atomic. Line-ending adaptation: an exact match always
    wins; only when there is none and the file contains CRLF while
    old_string carries bare LF newlines are both strings adapted once (and
    the adaptation disclosed) instead of failing pedantically.
    Returns (new_text, replacement_count, line_numbers, note). The line
    numbers locate every replacement in the FINAL text, sorted ascending:
    each edit's matches shift earlier replacements by that edit's length
    delta, so anchors are remapped through every later edit.
    """
    note: str | None = None
    total = 0
    anchors: list[int] = []  # replacement starts, as offsets in ``text``
    for old, new, replace_all in edits:
        positions = _find_all(text, old)
        if not positions and "\r\n" in text and "\n" in old and "\r\n" not in old:
            adapted_old = old.replace("\n", "\r\n")
            positions = _find_all(text, adapted_old)
            if positions:
                old = adapted_old
                # Normalize first so CRLF pairs already present in the
                # replacement survive the expansion instead of doubling.
                new = new.replace("\r\n", "\n").replace("\n", "\r\n")
                note = "bare-LF newlines in old_string/new_string adapted to the file's CRLF endings"
        if not positions:
            raise _no_match_error(rel, text, old) from None
        if len(positions) > 1 and not replace_all:
            raise _ambiguous_error(rel, text, positions) from None
        delta = len(new) - len(old)
        # Earlier anchors shift by delta once per match that starts before
        # them; this edit's own replacements start at their match offsets
        # plus the cumulative shift of the matches before them in the same
        # replace-all pass.
        anchors = [
            a + delta * sum(1 for p in positions if p < a) for a in anchors
        ] + [p + i * delta for i, p in enumerate(positions)]
        text = text.replace(old, new) if replace_all else text.replace(old, new, 1)
        total += len(positions)
    return text, total, sorted(_line_numbers(text, anchors)), note


def _protected_component(part: str) -> bool:
    """True for any Windows alias spelling of a ".git" path component.

    The filesystem normalizes away trailing dots and spaces per component
    and treats "name:stream" as an alternate data stream on ``name``, so a
    plain string comparison would let ".git ", ".git.", or ".git:hooks"
    through while still touching real .git internals. Case folding follows
    os.path.normcase (a no-op where the platform's filesystems are
    case-sensitive).
    """
    normalized = os.path.normcase(part).rstrip(" .")
    if ":" in normalized:
        normalized = normalized.split(":", 1)[0]
    return normalized == ".git"


def _reject_protected_path(root: Path, candidate: Path) -> None:
    """Refuse writes into version-control internals at any depth.

    Anything under .git is execution machinery rather than working tree:
    hooks run at the next git operation and config keys (core.pager,
    core.fsmonitor, ...) spawn commands, both with the user's privileges.
    The check runs on the resolved path, so aliases (junctions, symlinks)
    into .git are caught as well, and every component is matched with its
    Windows alias spellings (see _protected_component).
    """
    rel = rel_posix(root, candidate)
    if any(_protected_component(part) for part in rel.split("/")):
        raise tool_error(
            "PROTECTED_PATH",
            f"writes inside .git are refused (version-control internals, hooks and config "
            f"there execute on the next git operation): {rel}",
        )


def _read_editable_text(root: Path, path: str) -> tuple[Path, str, str]:
    """Read a file the in-place editors may modify, with their stricter rules.

    Beyond the read tools' checks, editing refuses files whose bytes do not
    decode cleanly: re-encoding lossily decoded text would silently replace
    undecodable bytes with U+FFFD and corrupt the file.
    """
    candidate = safe_resolve(root, path)
    try:
        if not candidate.exists():
            raise tool_error("FILE_NOT_FOUND", f"no such file: {path}")
        if candidate.is_dir():
            raise tool_error("PATH_IS_DIRECTORY", f"{path} is a directory, not a file")
        file_stat = candidate.stat()
        if not stat_module.S_ISREG(file_stat.st_mode):
            raise tool_error(
                "NOT_A_REGULAR_FILE", f"{path} is not a regular file (mode {file_stat.st_mode:o})"
            )
        if file_stat.st_size > MAX_EDIT_FILE_BYTES:
            raise tool_error(
                "FILE_TOO_LARGE",
                f"{path} is {file_stat.st_size} bytes, above the {MAX_EDIT_FILE_BYTES}-byte "
                "in-place edit ceiling; edit tools load files fully into memory.",
            )
        data = candidate.read_bytes()
    except OSError as e:
        raise tool_error("IO_ERROR", f"cannot read {path!r}: {e.strerror or e}") from None
    # Relative-path math only after the stat checks above, which refuse
    # device-shaped paths; rel_posix would raise on those (see _cage).
    _reject_protected_path(root, candidate)
    if b"\x00" in data:
        raise tool_error("BINARY_FILE", f"{path} contains null bytes and looks binary")
    text, codec = decode(data)
    if "replacement" in codec:
        raise tool_error(
            "NOT_EDITABLE_TEXT",
            f"{path} does not decode cleanly as UTF-8; re-encoding it would corrupt the "
            "undecodable bytes. Rewrite the whole file with write_file instead.",
        )
    return candidate, text, codec


def _cleanup_tmp(tmp_path: Path) -> None:
    """Best-effort removal of an abandoned temporary file.

    The read-only bit may have been copied from the target onto the
    temporary just before a failed rename; on Windows it blocks deletion,
    so it is cleared first. Failures stay silent: the primary write error
    is the story worth reporting.
    """
    try:
        os.chmod(tmp_path, 0o666)
    except OSError:
        pass
    try:
        tmp_path.unlink()
    except OSError:
        pass


def _atomic_write_bytes(root: Path, root_norm: str, target: Path, data: bytes) -> None:
    """Replace target's content with data, atomically.

    The data lands in a temporary file next to the target (same volume, so
    the rename cannot cross filesystems), is flushed and fsynced, inherits
    the target's permission bits when it already exists (0o644 otherwise),
    and only then replaces the target with os.replace. Every failure path -
    OS errors, structured tool errors, and crash-shaped exceptions alike -
    removes the temporary file and leaves the target's previous bytes
    untouched. Missing parent directories are created.

    Containment is re-verified for the temporary file before any data is
    written, and for the rename destination - the cage and the protected
    .git check both - immediately before the rename: the caller's
    safe_resolve ran earlier, and a parent directory swapped for a junction
    in between would otherwise move the write out of the workspace (or into
    .git) while the envelope reports success. A swap landing exactly
    between the re-check and the rename remains possible without no-reparse
    opens; the window is the width of two syscalls instead of the whole
    call.

    The rename does not carry NTFS alternate data streams or per-file
    attributes (EFS state, Zone.Identifier, ...) from the replaced file:
    replace-via-rename installs a fresh file, like most editors do.
    """
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=TMP_PREFIX, dir=str(target.parent))
    except OSError as e:
        raise tool_error("IO_ERROR", f"cannot write {target.name!r}: {e.strerror or e}") from None
    tmp_path = Path(tmp_name)
    replaced = False
    try:
        with os.fdopen(fd, "wb") as handle:
            if not inside_cage(root_norm, tmp_path.resolve()):
                raise tool_error(
                    "PATH_OUTSIDE_WORKSPACE",
                    "the write destination escaped the workspace root mid-write "
                    "(the directory structure changed concurrently)",
                )
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        resolved_target = target.resolve()
        if not inside_cage(root_norm, resolved_target):
            raise tool_error(
                "PATH_OUTSIDE_WORKSPACE",
                "the write destination escaped the workspace root mid-write "
                "(the directory structure changed concurrently)",
            )
        _reject_protected_path(root, resolved_target)
        try:
            mode = stat_module.S_IMODE(target.stat().st_mode)
        except OSError:
            mode = 0o644  # target does not exist yet (or vanished): plain default
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
        replaced = True
    except OSError as e:
        raise tool_error("IO_ERROR", f"cannot write {target.name!r}: {e.strerror or e}") from None
    finally:
        # Every non-replace exit removes the temporary: structured errors,
        # OS errors re-raised as such above, and crash-shaped exceptions
        # (KeyboardInterrupt, MemoryError) that were never catchable as
        # OSError and must not leak the temporary next to the target.
        if not replaced:
            _cleanup_tmp(tmp_path)


def _finish_edit(
    root: Path,
    rel: str,
    root_norm: str,
    candidate: Path,
    codec: str,
    old_text: str,
    new_text: str,
    fields: dict,
    notes: list[str],
) -> tuple[str, dict]:
    """Shared tail of both in-place editors: size check, atomic write, envelope."""
    encoded = _encode_utf8(new_text, "the edit result")
    if len(encoded) > MAX_WRITE_BYTES:
        raise tool_error(
            "INVALID_ARGUMENT",
            f"the edit result would be {len(encoded)} bytes, above the {MAX_WRITE_BYTES}-byte "
            "write ceiling; split the work into smaller edits.",
        )
    bom = b"\xef\xbb\xbf" if codec == "utf-8-sig" else b""
    _atomic_write_bytes(root, root_norm, candidate, bom + encoded)
    diff, diff_truncated = _build_diff(old_text, new_text, rel)
    if diff_truncated:
        notes.append(f"diff truncated at {MAX_DIFF_CHARS} chars")
    payload = {
        "path": rel,
        "encoding": codec,
        "diff": diff,
        "diff_truncated": diff_truncated,
        "note": "; ".join(notes) or None,
        **fields,
    }
    return _envelope(payload)


# ---------------------------------------------------------------------------
# write_file
# ---------------------------------------------------------------------------


def _cage_root_norm(root: Path) -> str:
    """Precompute the normcased cage root, or raise IO_ERROR."""
    try:
        return normcase_plain(root.resolve())
    except OSError as e:
        raise tool_error("IO_ERROR", f"cannot resolve the workspace root: {e.strerror or e}") from None


def _write_file(root: Path, path: str, content: str) -> tuple[str, dict]:
    """Replace one file's whole content with the given text, under the edit lock.

    Unit tests call this entry point directly. The previous content is
    only used to build the diff: the write itself is a wholesale byte
    replacement, so the operation is idempotent.
    """
    with _EDIT_LOCK:
        return _write_file_impl(root, path, content)


def _write_file_impl(root: Path, path: str, content: str) -> tuple[str, dict]:
    """write_file body once the edit lock is held: validate, diff, write."""
    if "\x00" in content:
        raise tool_error(
            "INVALID_ARGUMENT", "content contains NUL bytes; this tool writes text files only"
        )
    encoded = _encode_utf8(content, "content")
    if len(encoded) > MAX_WRITE_BYTES:
        raise tool_error(
            "INVALID_ARGUMENT",
            f"content is {len(encoded)} bytes after encoding, above the {MAX_WRITE_BYTES}-byte "
            "write ceiling",
        )

    candidate = safe_resolve(root, path)
    diff_omitted = False
    try:
        if candidate.exists():
            if candidate.is_dir():
                raise tool_error("PATH_IS_DIRECTORY", f"{path} is a directory, not a file")
            file_stat = candidate.stat()
            if not stat_module.S_ISREG(file_stat.st_mode):
                # Device-shaped paths (NUL, CON, ...) are refused by the
                # stat above, before any relative-path math; rel_posix
                # would raise on those (see _cage).
                raise tool_error(
                    "NOT_A_REGULAR_FILE",
                    f"{path} is not a regular file (mode {file_stat.st_mode:o})",
                )
            if file_stat.st_size > MAX_EDIT_FILE_BYTES:
                # Huge previous content is not loaded just for a preview.
                old_data = None
                diff_omitted = True
            else:
                old_data = candidate.read_bytes()
        else:
            old_data = None
    except OSError as e:
        raise tool_error("IO_ERROR", f"cannot inspect {path!r}: {e.strerror or e}") from None
    rel = rel_posix(root, candidate)
    _reject_protected_path(root, candidate)
    root_norm = _cage_root_norm(root)

    _atomic_write_bytes(root, root_norm, candidate, encoded)

    notes: list[str] = []
    if old_data is None:
        old_text = ""
        if diff_omitted:
            action = "overwritten"
            notes.append(
                f"previous content above {MAX_EDIT_FILE_BYTES} bytes; diff omitted"
            )
        else:
            action = "created"
    else:
        old_text, old_codec = decode(old_data)
        action = "overwritten"
        if old_codec.startswith("utf-8-sig"):
            # startswith, not ==: the lossy label is "utf-8-sig (lossy
            # replacement)" and decode() strips the BOM on that path too,
            # so the drop is invisible in the diff preview there.
            notes.append(
                "previous content began with a UTF-8 BOM; the rewrite dropped it "
                "(writes are UTF-8 without a BOM)"
            )
        if "replacement" in old_codec:
            notes.append(
                "previous content decoded lossily; its diff preview may show replacement characters"
            )
    if diff_omitted:
        diff, diff_truncated = "", False  # the previous bytes were never loaded
    else:
        diff, diff_truncated = _build_diff(old_text, content, rel)
    if diff_truncated:
        notes.append(f"diff truncated at {MAX_DIFF_CHARS} chars")
    return _envelope(
        {
            "path": rel,
            "action": action,
            "bytes": len(encoded),
            "encoding": "utf-8",
            "diff": diff,
            "diff_truncated": diff_truncated,
            "note": "; ".join(notes) or None,
        }
    )


def make_write_file_tool(root: str | Path) -> StructuredTool:
    """Build the write_file tool bound to a workspace root."""
    root_path = Path(root).resolve()

    def write_file(path: str, content: str) -> tuple[str, dict]:
        """Overwrite one workspace file with new text, atomically.

        Returns a JSON object: path, action ("created" or "overwritten"),
        bytes, encoding, diff (unified diff against the previous content,
        empty when identical), diff_truncated, note. The file is replaced
        via a same-directory temporary file, so a failed write never
        leaves a partial file, and writing the same content twice is
        idempotent. Prefer replace_in_file for targeted changes - a
        whole-file rewrite of content you have not fully read destroys
        it. Failures come back as
        {"error": {"code": ..., "message": ...}} - report them honestly.

        Args:
            path: File path relative to the workspace root; missing parent
                directories are created. Paths that resolve outside the
                root, or into .git, are rejected.
            content: The complete new text of the file (UTF-8 without a
                BOM). It replaces the previous content entirely.
        """
        return _write_file(root_path, path, content)

    return StructuredTool.from_function(
        write_file,
        name="write_file",
        handle_tool_error=True,
        parse_docstring=True,
        error_on_invalid_docstring=True,
        response_format="content_and_artifact",
    )


# ---------------------------------------------------------------------------
# replace_in_file
# ---------------------------------------------------------------------------


def _replace_in_file(
    root: Path, path: str, old_string: str, new_string: str, replace_all: bool = False
) -> tuple[str, dict]:
    """Replace matched text in one file, under the edit lock.

    Unit tests call this entry point directly; it serializes with the
    other edit tools on the module-wide lock.
    """
    with _EDIT_LOCK:
        return _replace_in_file_impl(root, path, old_string, new_string, replace_all)


def _replace_in_file_impl(
    root: Path, path: str, old_string: str, new_string: str, replace_all: bool
) -> tuple[str, dict]:
    """replace_in_file body once the edit lock is held: match exactly, write."""
    if not old_string:
        raise tool_error(
            "INVALID_ARGUMENT", "old_string must not be empty; it would match everywhere"
        )
    if "\x00" in old_string or "\x00" in new_string:
        raise tool_error(
            "INVALID_ARGUMENT", "old_string/new_string contain NUL bytes; edits are text-only"
        )
    _encode_utf8(new_string, "new_string")  # refuse unpaired surrogates before touching the file
    candidate, text, codec = _read_editable_text(root, path)
    rel = rel_posix(root, candidate)
    root_norm = _cage_root_norm(root)
    new_text, total, hit_lines, note = _apply_edits(
        text, [(old_string, new_string, replace_all)], rel
    )
    fields = {
        "replacements": total,
        "line_numbers": hit_lines[:MAX_LINE_NUMBERS],
    }
    notes = [note] if note else []
    if len(hit_lines) > MAX_LINE_NUMBERS:
        notes.append(f"line_numbers capped at {MAX_LINE_NUMBERS} of {len(hit_lines)}")
    return _finish_edit(root, rel, root_norm, candidate, codec, text, new_text, fields, notes)


def make_replace_in_file_tool(root: str | Path) -> StructuredTool:
    """Build the replace_in_file tool bound to a workspace root."""
    root_path = Path(root).resolve()

    def replace_in_file(
        path: str, old_string: str, new_string: str, replace_all: bool = False
    ) -> tuple[str, dict]:
        """Replace exact text inside one workspace file.

        old_string must match exactly once unless replace_all is true: with
        zero matches the error names the closest-looking region of the
        file, with several matches the error lists their line numbers -
        never guess which one was meant. Returns a JSON object: path,
        replacements, line_numbers, encoding, diff, diff_truncated, note.
        The edit is written atomically; a failed edit leaves the file
        byte-for-byte unchanged. Not idempotent: replaying an applied edit
        fails with STRING_NOT_FOUND. Failures come back as
        {"error": {"code": ..., "message": ...}} - report them honestly.

        Args:
            path: File path relative to the workspace root. Paths that
                resolve outside the root, or into .git, are rejected.
            old_string: Exact text to replace, copied verbatim from a
                previous read_file of this file. Include enough
                surrounding lines to make it unique.
            new_string: Replacement text; an empty string deletes the
                matched text.
            replace_all: Replace every occurrence instead of requiring a
                unique match.
        """
        return _replace_in_file(root_path, path, old_string, new_string, replace_all)

    return StructuredTool.from_function(
        replace_in_file,
        name="replace_in_file",
        handle_tool_error=True,
        parse_docstring=True,
        error_on_invalid_docstring=True,
        response_format="content_and_artifact",
    )


# ---------------------------------------------------------------------------
# multi_edit
# ---------------------------------------------------------------------------


def _multi_edit(root: Path, path: str, edits: list[EditSpec]) -> tuple[str, dict]:
    """Apply several replacements to one file as one atomic batch, under the edit lock.

    Unit tests call this entry point directly; it serializes with the
    other edit tools on the module-wide lock.
    """
    with _EDIT_LOCK:
        return _multi_edit_impl(root, path, edits)


def _multi_edit_impl(root: Path, path: str, edits: list[EditSpec]) -> tuple[str, dict]:
    """multi_edit body once the edit lock is held: validate, apply, write once."""
    if not edits:
        raise tool_error("INVALID_ARGUMENT", "edits must be a non-empty list")
    for edit in edits:
        if not edit.old_string:
            raise tool_error(
                "INVALID_ARGUMENT",
                "every edits[].old_string must be non-empty; an empty one would match everywhere",
            )
        if "\x00" in edit.old_string or "\x00" in edit.new_string:
            raise tool_error(
                "INVALID_ARGUMENT",
                "edits[].old_string/new_string contain NUL bytes; edits are text-only",
            )
        _encode_utf8(edit.new_string, "edits[].new_string")
    candidate, text, codec = _read_editable_text(root, path)
    rel = rel_posix(root, candidate)
    root_norm = _cage_root_norm(root)
    triples = [(edit.old_string, edit.new_string, edit.replace_all) for edit in edits]
    new_text, total, hit_lines, note = _apply_edits(text, triples, rel)
    fields = {
        "edits_applied": len(edits),
        "replacements": total,
        "line_numbers": hit_lines[:MAX_LINE_NUMBERS],
    }
    notes = [note] if note else []
    if len(hit_lines) > MAX_LINE_NUMBERS:
        notes.append(f"line_numbers capped at {MAX_LINE_NUMBERS} of {len(hit_lines)}")
    return _finish_edit(root, rel, root_norm, candidate, codec, text, new_text, fields, notes)


def make_multi_edit_tool(root: str | Path) -> StructuredTool:
    """Build the multi_edit tool bound to a workspace root."""
    root_path = Path(root).resolve()

    def multi_edit(path: str, edits: list[EditSpec]) -> tuple[str, dict]:
        """Apply several exact-text replacements to one file, atomically.

        Edits apply in order, each seeing the result of the previous one;
        if any edit fails to match (zero or ambiguous), the whole batch is
        rejected and the file stays byte-for-byte unchanged. Prefer this
        over several replace_in_file calls when one file needs changes in
        several places. Returns a JSON object: path, edits_applied,
        replacements, line_numbers, encoding, diff, diff_truncated, note.
        Not idempotent: replaying an applied batch fails with
        STRING_NOT_FOUND. Failures come back as
        {"error": {"code": ..., "message": ...}} - report them honestly.

        Args:
            path: File path relative to the workspace root. Paths that
                resolve outside the root, or into .git, are rejected.
            edits: Ordered list of replacements; each item has old_string
                (exact text, unique unless its replace_all is set),
                new_string, and optional replace_all (default false).
        """
        return _multi_edit(root_path, path, edits)

    return StructuredTool.from_function(
        multi_edit,
        name="multi_edit",
        handle_tool_error=True,
        parse_docstring=True,
        error_on_invalid_docstring=True,
        response_format="content_and_artifact",
    )


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------


def make_file_edit_tools(root: str | Path) -> list[StructuredTool]:
    """Build the file-editing tool set bound to one workspace."""
    return [
        make_write_file_tool(root),
        make_replace_in_file_tool(root),
        make_multi_edit_tool(root),
    ]
