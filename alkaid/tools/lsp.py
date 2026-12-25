"""Language-server tools: definition, references, diagnostics, rename.

Four tools over the local language server machinery from
:mod:`alkaid.lsp` (a basedpyright child process of this very process,
never a network peer): go-to-definition, find-references, per-file
diagnostics, and workspace symbol rename. They exist to replace multi-
round grep/READ loops with one precise hop - and to give edits a
verification loop: after an edit, lsp_diagnostics answers "does it
compile clean" without a shell roundtrip.

Positions are 1-based at the model boundary (the same convention as
read_file) and converted exactly to and from the protocol's 0-based
UTF-16 code-unit positions inside; a missing column means "the first
non-blank character of the line", which is the symbol a model pointing
at a line usually means. Results come back as workspace-relative posix
paths with 1-based positions again; a target the server reports outside
the workspace (stdlib and site-packages definitions, say) is named by
its absolute posix path instead, so the model can tell an external
answer from a workspace one.

The toolset registers only for workspaces that have Python source at
all: a bounded build-time walk (the read tools' noise directories
skipped) finds no ``.py`` file in a pure-TS repository, and a schema
the model cannot use stays out of its tool table. A missing server
wheels installation degrades the same way - no tools - and a server
that dies mid-conversation surfaces as a structured error envelope,
never a crash.

lsp_rename is the only tool here with a side effect, and it rides the
edit tools' rails end to end: every file the server wants to touch is
cage-checked first (one escape refuses the whole rename, zero writes),
re-checked against key material with the same resolved-path helper the
executor uses (the tool's arguments name only the file the symbol was
found in - the edit targets live in the server's reply, so the executor
cannot see them), and finally written through file_edit's atomic-write
helper under the process-wide edit lock, so .git protection, sensitive
paths, atomicity, and serialization against concurrent edit tools all
hold for renames exactly as they do for replace_in_file. The rename is
also checked for completeness before anything is written: the reference
set of the symbol (declaration included) is fetched alongside the edit
set, and a rename whose targets do not cover every referencing file -
or that comes back empty while references exist, what a server still
building its workspace index returns - is re-asked once and then
refused whole. And the edit targets are reconciled with the server
before the writes: each is resynchronized, a drift triggers one re-ask
against the fresh view, and every applied range must still cover the
symbol being renamed - a file that moved under the server's answer is
refused whole rather than rewritten with stale ranges. The whole batch
is computed in memory before the first byte is written, inside the edit
lock so a concurrent edit tool cannot slip between the read and the
write; a failure to prepare any file refuses the rename with nothing
written (a write that fails mid-way through the final writes is the
same partial-failure window multi-file edits always have).

Errors follow the shared wire format everywhere:

    {"error": {"code": "LSP_UNAVAILABLE", "message": "..."}}

with codes from the client layer (LSP_UNAVAILABLE, LSP_TIMEOUT,
SERVER_EXITED, LSP_REMOTE_ERROR) and the tool layer (INVALID_ARGUMENT,
FILE_NOT_FOUND, IO_ERROR, PATH_OUTSIDE_WORKSPACE, PROTECTED_PATH,
PERMISSION_DENIED, NOT_EDITABLE_TEXT, UNSUPPORTED_EDIT,
RENAME_INCONSISTENT).
"""

from __future__ import annotations

import asyncio
import json
import keyword
import os
import re
from pathlib import Path
from typing import Any

from langchain_core.tools import StructuredTool, ToolException
from pydantic import BaseModel, Field

from alkaid.lsp.client import LspError, resolve_server_command
from alkaid.lsp.manager import (
    LspManager,
    LspPool,
    char_index_to_utf16,
    get_manager,
    uri_to_path,
    utf16_to_char_index,
)
from alkaid.permissions.policy import resolved_key_material_hit
from alkaid.tools._cage import (
    decode,
    inside_cage,
    normcase_plain,
    rel_posix,
    safe_resolve,
    tool_error,
)
from alkaid.tools.file_edit import (
    MAX_WRITE_BYTES,
    _EDIT_LOCK,
    _atomic_write_bytes,
    _reject_protected_path,
)
from alkaid.tools.filesystem import IGNORED_DIR_NAMES

LSP_READ_TOOL_NAMES = frozenset(
    {"lsp_definition", "lsp_references", "lsp_diagnostics"}
)
"""The observation half of the toolset: jumps, reference lists, and
diagnostics. Read-only against the workspace, so they ride the
read-tools permission allowance."""

LSP_EDIT_TOOL_NAMES = frozenset({"lsp_rename"})
"""The mutating half: rename rewrites workspace files, so it belongs to
the write-tools permission class (ask by default, allowed under
accept-edits and yolo)."""

LSP_TOOL_NAMES = LSP_READ_TOOL_NAMES | LSP_EDIT_TOOL_NAMES
"""Every tool name this module can register."""

MAX_LOCATION_RESULTS = 50
"""Cap on definition/reference entries listed per call; the total count
is always reported and the cut is disclosed through the note."""

MAX_DIAGNOSTICS = 50
"""Cap on diagnostic entries listed per call; same disclosure rule."""

MAX_MESSAGE_CHARS = 200
"""Per-diagnostic message cap, so one verbose server message cannot
drown the envelope."""

REQUEST_TIMEOUT_S = 30.0
"""Wall-clock budget of one definition/references/rename request. Well
under the executor's per-batch ceiling; coroutine tools honor their own
budgets when cancelled."""

COLD_RETRY_WAIT_S = 0.5
"""Settle pause before the one re-ask an empty positional answer gets:
a server still building its workspace index answers empty honestly but
wrongly, and the index is typically ready within a few hundred
milliseconds of the first sync."""

DIAGNOSTICS_WAIT_S = 30.0
"""How long lsp_diagnostics waits for a fresh analysis before answering
from the cache (and saying so)."""

PROBE_MAX_ENTRIES = 20_000
"""Budget of the build-time Python-source probe; a workspace whose tree
cannot be settled within it registers no LSP tools."""

SEVERITY_NAMES = {1: "error", 2: "warning", 3: "info", 4: "hint"}
"""The protocol's severity numbers as the envelope's names."""

LINE_FIELD_DOC = "1-based line number holding the symbol"
COLUMN_FIELD_DOC = (
    "1-based column of the symbol on that line; omit to target the first "
    "non-blank text of the line"
)
"""Model-visible argument descriptions; the position convention (1-based,
column optional) is taught both here and in every tool description."""


# -- model-visible argument schemas ------------------------------------------


class _FileArgs(BaseModel):
    """The file/line/column triple every positional tool shares."""

    file: str = Field(description="Python file path, relative to the workspace root")
    line: int = Field(ge=1, description=LINE_FIELD_DOC)
    column: int | None = Field(
        default=None,
        ge=1,
        description=COLUMN_FIELD_DOC,
    )


class _ReferencesArgs(_FileArgs):
    include_declaration: bool = Field(
        default=False,
        description="also list the declaration itself, not just call and assignment sites",
    )


class _DiagnosticsArgs(BaseModel):
    file: str = Field(description="Python file path, relative to the workspace root")


class _RenameArgs(_FileArgs):
    new_name: str = Field(
        description="the new name; a valid Python identifier that is not a keyword"
    )


# -- shared plumbing --------------------------------------------------------


def _has_python_source(root: Path) -> bool:
    """Whether the workspace holds at least one .py file, bounded.

    The walk skips the read tools' noise directories (a .venv full of
    third-party Python is not the workspace's own source) and stops at
    the first hit; past the entry budget it answers no - a tree too
    broad to probe cheaply does not get tools nobody asked for."""
    visited = 0
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            visited += 1
            if visited > PROBE_MAX_ENTRIES:
                return False
            if entry.name.endswith(".py"):
                try:
                    if not entry.is_dir(follow_symlinks=False):
                        return True
                except OSError:
                    return True
            try:
                if entry.is_dir(follow_symlinks=False) and (
                    entry.name not in IGNORED_DIR_NAMES
                ):
                    stack.append(Path(entry.path))
            except OSError:
                continue
    return False


def _line_texts(path: Path, cache: dict[Path, list[str] | None]) -> list[str] | None:
    """The file's lines, decoded the way the manager decodes for the server.

    Results are cached per call: a reference list naming one file twenty
    times reads it once. Unreadable targets answer None and their
    positions fall back to the raw protocol columns (exact for ASCII,
    approximate otherwise) instead of failing the whole answer."""
    if path not in cache:
        try:
            data = path.read_bytes()
        except OSError:
            cache[path] = None
        else:
            cache[path] = data.decode("utf-8-sig", errors="replace").split("\n")
    return cache[path]


def _one_based(
    lines: list[str] | None, line0: int | str | None, character0: int | str | None
) -> tuple[int, int]:
    """A protocol position (0-based line, UTF-16 column) as 1-based
    line/character against the file's own lines, best-effort."""
    try:
        line_index = max(0, int(line0 or 0))
        column_units = max(0, int(character0 or 0))
    except (TypeError, ValueError):
        return 1, 1
    if lines is None or not 0 <= line_index < len(lines):
        return line_index + 1, column_units + 1
    return line_index + 1, utf16_to_char_index(lines[line_index], column_units) + 1


def _display_path(root: Path, root_norm: str, path: Path) -> str:
    """In-cage paths as workspace-relative posix; anything else (a
    stdlib or site-packages definition, say) as absolute posix so the
    model can tell an external answer from a workspace one."""
    if inside_cage(root_norm, path):
        return rel_posix(root, path)
    return path.as_posix()


def _location_entry(
    raw: object, root: Path, root_norm: str, cache: dict[Path, list[str] | None]
) -> dict | None:
    """One server location (Location or LocationLink) as an envelope
    entry: relative path, 1-based start and end positions. Unparsable
    entries answer None and are skipped by the caller."""
    if not isinstance(raw, dict):
        return None
    uri = raw.get("uri") or raw.get("targetUri")
    if not isinstance(uri, str):
        return None
    try:
        path = uri_to_path(uri).resolve()
    except (ValueError, OSError):
        return None
    span = raw.get("targetSelectionRange") or raw.get("range") or raw.get("targetRange")
    if not isinstance(span, dict):
        return None
    raw_start = span.get("start")
    start = raw_start if isinstance(raw_start, dict) else {}
    raw_end = span.get("end")
    end = raw_end if isinstance(raw_end, dict) else start
    lines = _line_texts(path, cache)
    line, character = _one_based(lines, start.get("line"), start.get("character"))
    end_line, end_character = _one_based(
        lines, end.get("line"), end.get("character")
    )
    return {
        "path": _display_path(root, root_norm, path),
        "line": line,
        "character": character,
        "end_line": end_line,
        "end_character": end_character,
    }


def _as_location_list(result: Any) -> list[dict]:
    """The server's definition/references reply as a flat dict list -
    the protocol allows a bare location, a list, or a list of links."""
    if result is None:
        return []
    if isinstance(result, dict):
        return [result]
    if isinstance(result, list):
        return [item for item in result if isinstance(item, dict)]
    return []


def _location_paths(raw_locations: list[dict]) -> set[Path]:
    """The resolved local paths of a location list, unparsable ones
    dropped - for comparisons, not display."""
    paths: set[Path] = set()
    for raw in raw_locations:
        uri = raw.get("uri") or raw.get("targetUri")
        if not isinstance(uri, str):
            continue
        try:
            paths.add(uri_to_path(uri).resolve())
        except (ValueError, OSError):
            continue
    return paths


def _rename_covers(reference_files: set[Path], edits_by_path: dict) -> bool:
    """Whether a rename's target set covers every file that references
    the symbol. An empty reference set never covers: a renameable symbol
    has at least its declaration among its (declaration-included)
    references, so an edit set with nothing to check against is an index
    still warming up, not a verified rename."""
    return bool(reference_files) and reference_files <= set(edits_by_path)


def _rename_settled(reference_files: set[Path], edits_by_path: dict) -> bool:
    """Whether an edit set can be trusted as the whole rename: it covers
    every referencing file, or both sets are empty - a symbol with no
    references and no edits has nothing to rewrite, which is an honest
    empty answer rather than an unsettled index."""
    return _rename_covers(reference_files, edits_by_path) or (
        not reference_files and not edits_by_path
    )


def _rename_inconsistent_error(
    root: Path, root_norm: str, reference_files: set[Path], edits_by_path: dict
) -> ToolException:
    """The refusal for an edit set that cannot be verified whole."""
    if not edits_by_path:
        listed = ", ".join(
            sorted(_display_path(root, root_norm, path) for path in reference_files)
        )
        return tool_error(
            "RENAME_INCONSISTENT",
            f"the server returned an empty edit set although {listed} "
            f"reference the symbol; the server's index is not settled - try "
            f"the rename again; nothing was written",
        )
    if not reference_files:
        return tool_error(
            "RENAME_INCONSISTENT",
            "the server reported no references for the symbol, so its edit "
            "set cannot be verified against the workspace; the server's "
            "index is not settled - try the rename again; nothing was written",
        )
    missing = sorted(
        _display_path(root, root_norm, path)
        for path in reference_files
        if path not in edits_by_path
    )
    return tool_error(
        "RENAME_INCONSISTENT",
        f"the rename would rewrite fewer files than reference the symbol "
        f"({', '.join(missing)} would be left behind); the server's index "
        f"is not settled - try the rename again; nothing was written",
    )


class _Position:
    """A validated 1-based (line, column) against one file's lines."""

    def __init__(self, lines: list[str], line: int, column: int | None) -> None:
        if not 1 <= line <= len(lines):
            raise tool_error(
                "INVALID_ARGUMENT",
                f"line {line} is past the end of the file ({len(lines)} lines)",
            )
        self.line_text = lines[line - 1]
        if column is None:
            hit = re.search(r"\S", self.line_text)
            if hit is None:
                raise tool_error(
                    "INVALID_ARGUMENT",
                    f"line {line} is blank; pass an explicit column to name the symbol",
                )
            column = hit.start() + 1
        if not 1 <= column <= len(self.line_text) + 1:
            raise tool_error(
                "INVALID_ARGUMENT",
                f"column {column} is past the end of line {line} "
                f"({len(self.line_text)} characters)",
            )
        self.column = column
        self.protocol = {
            "line": line - 1,
            "character": char_index_to_utf16(self.line_text, column - 1),
        }


def _identifier_at(line_text: str, column: int) -> str:
    """The Python identifier around one 1-based column, best-effort.

    The span grows left and right over identifier characters; a column
    on non-identifier text (punctuation, whitespace, past the end)
    answers the empty string, and the caller then skips the checks that
    need a name.
    """
    if not 1 <= column <= len(line_text):
        return ""
    start = column - 1
    if not (line_text[start] == "_" or line_text[start].isalnum()):
        return ""
    while start > 0 and (line_text[start - 1] == "_" or line_text[start - 1].isalnum()):
        start -= 1
    end = column - 1
    while end < len(line_text) and (line_text[end] == "_" or line_text[end].isalnum()):
        end += 1
    word = line_text[start:end]
    return word if word.isidentifier() else ""


def _reject_resolved_key_material(root: Path, candidate: Path) -> None:
    """Refuse key material before anything is sent to the server.

    The permission gate already refuses these names through the call's
    file argument, but the tool layer gets the last word on the
    filesystem-resolved target - the same defense the rename applies to
    its edit targets - because a query ships the file's whole text to
    the server process and key material denies in every mode."""
    hit = resolved_key_material_hit(rel_posix(root, candidate))
    if hit is not None:
        raise tool_error(
            "PERMISSION_DENIED",
            f"refused: this query would send private key material to the "
            f"language server (matches {hit!r} after resolving the path)",
        )


async def _open_document(
    acquire: Any, root: Path, file: str, line: int, column: int | None
) -> tuple[LspManager, str, str, list[str], _Position]:
    """Cage the path, refuse key material, sync the server's view with
    disk, validate the position. Returns the manager, the document uri,
    the file's workspace-relative path, its lines, and the validated
    position - everything each query tool needs, with every structured
    failure (cage escape, key material, missing file, dead server, bad
    position) raised here once and nothing sent to the server on
    refusal."""
    candidate = safe_resolve(root, file)
    _reject_resolved_key_material(root, candidate)
    try:
        manager = await acquire()
        uri = await manager.ensure_sync(candidate)
    except LspError as e:
        raise tool_error(e.code, e.message) from None
    except OSError as e:
        raise tool_error(
            "FILE_NOT_FOUND", f"cannot read {file!r}: {e.strerror or e}"
        ) from None
    try:
        data = candidate.read_bytes()
    except OSError as e:
        raise tool_error("IO_ERROR", f"cannot read {file!r}: {e.strerror or e}") from None
    lines = data.decode("utf-8-sig", errors="replace").split("\n")
    position = _Position(lines, line, column)
    return manager, uri, rel_posix(root, candidate), lines, position


async def _server_request(
    manager: LspManager, method: str, params: dict, timeout_s: float
) -> Any:
    """One request through the manager, with the client's typed failures
    carried onto the shared error wire."""
    try:
        return await manager.request(method, params, timeout_s=timeout_s)
    except LspError as e:
        raise tool_error(e.code, e.message) from None


async def _cold_tolerant_query(
    manager: LspManager, method: str, params: dict
) -> Any:
    """One positional query, re-asked once if it came back empty.

    A server still building its workspace index answers honestly but
    wrongly - an empty list for references, null for a definition that
    exists - and the index is typically ready within a few hundred
    milliseconds of the first sync. One settle pause and one re-ask
    covers that window; a second empty answer is returned as the truth
    of the moment (a genuinely unreferenced symbol pays only the pause).
    """
    result = await _server_request(manager, method, params, REQUEST_TIMEOUT_S)
    if method == "textDocument/rename":
        has_result = isinstance(result, dict) and (
            result.get("changes") or result.get("documentChanges")
        )
    else:
        has_result = bool(_as_location_list(result))
    if has_result:
        return result
    await asyncio.sleep(COLD_RETRY_WAIT_S)
    return await _server_request(manager, method, params, REQUEST_TIMEOUT_S)


# -- lsp_rename: the WorkspaceEdit application ------------------------------


def _collect_text_edits(edit: Any) -> dict[Path, list[dict]]:
    """The WorkspaceEdit as one ordered list of TextEdits per target path.

    Both protocol spellings are read - ``changes`` and ``documentChanges``
    - and merged. Structured document changes that are not text edits
    (create/rename/delete file) are refused: they are filesystem
    operations wearing a rename's clothes, and this tool edits text."""
    collected: dict[Path, list[dict]] = {}
    unsupported: list[str] = []

    def _add(uri: object, items: object) -> None:
        if not isinstance(uri, str) or not isinstance(items, list):
            raise tool_error(
                "INVALID_ARGUMENT",
                "the server returned a malformed workspace edit; nothing was written",
            )
        try:
            path = uri_to_path(uri)
        except ValueError:
            raise tool_error(
                "INVALID_ARGUMENT",
                f"the server returned a non-file uri: {uri!r}; nothing was written",
            ) from None
        valid = [item for item in items if isinstance(item, dict)]
        if len(valid) != len(items):
            raise tool_error(
                "INVALID_ARGUMENT",
                "the server returned a malformed text edit; nothing was written",
            )
        collected.setdefault(path, []).extend(valid)

    if isinstance(edit.get("changes"), dict):
        for uri, items in edit["changes"].items():
            _add(uri, items)
    if isinstance(edit.get("documentChanges"), list):
        for change in edit["documentChanges"]:
            if not isinstance(change, dict):
                continue
            if "edits" not in change:
                unsupported.append(str(change.get("kind") or "unknown"))
                continue
            document = change.get("textDocument")
            uri = document.get("uri") if isinstance(document, dict) else None
            _add(uri, change.get("edits"))
    if unsupported:
        raise tool_error(
            "UNSUPPORTED_EDIT",
            f"the rename asked for structured file operations this tool does not "
            f"perform ({', '.join(sorted(set(unsupported)))}); nothing was written",
        )
    return collected


def _char_offset(
    lines: list[str], line_starts: list[int], position: dict, rel: str
) -> int:
    """One protocol position in this file's text as a character offset.

    The end of the last line and positions one past a line's end are
    accepted (clamped); a line past the file means the disk moved under
    the server's answer and the whole rename is refused."""
    try:
        line_index = max(0, int(position.get("line", 0)))
        units = max(0, int(position.get("character", 0)))
    except (TypeError, ValueError):
        raise tool_error(
            "INVALID_ARGUMENT",
            f"the server returned a malformed edit position in {rel}; nothing was written",
        ) from None
    if not 0 <= line_index < len(lines):
        raise tool_error(
            "INVALID_ARGUMENT",
            f"an edit from the server points at line {line_index + 1} of {rel}, "
            "past the file's end; the file changed under the server - nothing was written",
        )
    return line_starts[line_index] + utf16_to_char_index(lines[line_index], units)


def _apply_text_edits(
    text: str, edits: list[dict], rel: str, old_name: str
) -> tuple[str, int]:
    """Apply the file's text edits in memory; back-to-front, so earlier
    offsets stay valid. Overlapping or reversed ranges refuse the batch:
    guessing an order the server did not state would corrupt the file.
    Each replaced span must also still contain the symbol being renamed
    (when its name could be read off the queried position): a range
    computed against different text - a file that moved under the
    server's answer - covers something else, and applying it would
    silently rewrite the wrong bytes."""
    lines = text.split("\n")
    line_starts = [0]
    for line_text in lines[:-1]:
        line_starts.append(line_starts[-1] + len(line_text) + 1)
    spans: list[tuple[int, int, str]] = []
    for item in edits:
        raw_range = item.get("range")
        span = raw_range if isinstance(raw_range, dict) else {}
        raw_start = span.get("start")
        start = raw_start if isinstance(raw_start, dict) else {}
        raw_end = span.get("end")
        end = raw_end if isinstance(raw_end, dict) else start
        start_off = _char_offset(lines, line_starts, start, rel)
        end_off = _char_offset(lines, line_starts, end, rel)
        if end_off < start_off:
            raise tool_error(
                "INVALID_ARGUMENT",
                f"the server returned a reversed edit range in {rel}; nothing was written",
            )
        if old_name and old_name not in text[start_off:end_off]:
            raise tool_error(
                "INVALID_ARGUMENT",
                f"an edit from the server replaces {text[start_off:end_off]!r} in "
                f"{rel}, which is not the symbol being renamed ({old_name!r}); "
                f"the file changed under the server - nothing was written",
            )
        spans.append((start_off, end_off, str(item.get("newText") or "")))
    spans.sort(key=lambda span: (span[0], span[1]))
    for (_s1, e1, _t1), (s2, _e2, _t2) in zip(spans, spans[1:]):
        if s2 < e1:
            raise tool_error(
                "INVALID_ARGUMENT",
                f"the server returned overlapping edit ranges in {rel}; nothing was written",
            )
    new_text = text
    for start_off, end_off, replacement in reversed(spans):
        new_text = new_text[:start_off] + replacement + new_text[end_off:]
    return new_text, len(spans)


def _validate_rename_target(root: Path, root_norm: str, path: Path) -> tuple[Path, str]:
    """Cage, key-material, and protected-path check of one rename
    target, refusing the whole rename. Runs before any of the target's
    content is sent to the server and again before any write: the
    targets live in the server's reply, not the tool's arguments, so
    this is the only gate they pass through."""
    resolved = path.resolve()
    if not inside_cage(root_norm, resolved):
        raise tool_error(
            "PATH_OUTSIDE_WORKSPACE",
            f"the rename would edit {_display_path(root, root_norm, resolved)}, "
            "outside the workspace root; the whole rename was refused and "
            "nothing was written",
        )
    rel = rel_posix(root, resolved)
    hit = resolved_key_material_hit(rel)
    if hit is not None:
        raise tool_error(
            "PERMISSION_DENIED",
            f"refused: this rename would rewrite private key material "
            f"(matches {hit!r} after resolving the path); the whole rename "
            f"was refused and nothing was written",
        )
    _reject_protected_path(root, resolved)
    return resolved, rel


def _prepare_rename_writes(
    root: Path,
    root_norm: str,
    edits_by_path: dict[Path, list[dict]],
    manager: LspManager,
    old_name: str,
) -> list[tuple[Path, str, bytes, int]]:
    """Validate every target and compute every new content in memory.

    One target outside the cage, inside .git, or touching key material
    refuses the whole rename here - before any write - as does a target
    that cannot be read or decoded cleanly, or whose disk text no
    longer matches what the server was last told (the edits were
    computed against that text; a file that moved since then must not
    be rewritten with them). Only the byte-level writes remain when
    this returns."""
    prepared: list[tuple[Path, str, bytes, int]] = []
    for path, edits in edits_by_path.items():
        resolved, rel = _validate_rename_target(root, root_norm, path)
        try:
            data = resolved.read_bytes()
        except OSError as e:
            raise tool_error(
                "IO_ERROR",
                f"cannot read {rel}: {e.strerror or e}; the whole rename was "
                "refused and nothing was written",
            ) from None
        text, codec = decode(data)
        if "replacement" in codec:
            raise tool_error(
                "NOT_EDITABLE_TEXT",
                f"{rel} does not decode cleanly as UTF-8; applying server edits "
                "to it would corrupt the undecodable bytes - the whole rename "
                "was refused and nothing was written",
            )
        synced = manager.synced_text(resolved)
        if synced is not None and synced != text:
            raise tool_error(
                "RENAME_INCONSISTENT",
                f"{rel} changed on disk while the rename was being computed "
                "(it is being modified externally during the session); the "
                "whole rename was refused and nothing was written",
            )
        new_text, count = _apply_text_edits(text, edits, rel, old_name)
        try:
            encoded = new_text.encode("utf-8")
        except UnicodeEncodeError:
            raise tool_error(
                "INVALID_ARGUMENT",
                f"the edit result for {rel} contains unpaired surrogate code "
                "points; the whole rename was refused and nothing was written",
            ) from None
        if len(encoded) > MAX_WRITE_BYTES:
            raise tool_error(
                "INVALID_ARGUMENT",
                f"the edit result for {rel} would be {len(encoded)} bytes, above "
                f"the {MAX_WRITE_BYTES}-byte write ceiling; the whole rename was "
                "refused and nothing was written",
            )
        bom = b"\xef\xbb\xbf" if codec == "utf-8-sig" else b""
        prepared.append((resolved, rel, bom + encoded, count))
    return prepared


def _edits_of(answer: Any) -> dict[Path, list[dict]]:
    """The WorkspaceEdit of one rename answer as target-pathed edits; a
    null answer has no edits, anything else malformed refuses the
    rename."""
    if answer is None:
        return {}
    if not isinstance(answer, dict):
        raise tool_error(
            "INVALID_ARGUMENT",
            "the server returned a malformed rename result; nothing was written",
        )
    return _collect_text_edits(answer)


async def _sync_rename_targets(
    manager: LspManager, edits_by_path: dict[Path, list[dict]]
) -> list[str]:
    """Resynchronize every edit target with the server, reporting each
    sync's action. A read failure refuses the whole rename: a target
    that vanished between the query and the write must not be guessed
    at."""
    actions: list[str] = []
    for path in edits_by_path:
        try:
            _uri, action = await manager.sync_document(path)
        except LspError as e:
            raise tool_error(e.code, e.message) from None
        except OSError as e:
            raise tool_error(
                "IO_ERROR",
                f"cannot read a rename target: {e.strerror or e}; the whole "
                "rename was refused and nothing was written",
            ) from None
        actions.append(action)
    return actions


async def _reconcile_rename_edits(
    manager: LspManager,
    root: Path,
    root_norm: str,
    edits_by_path: dict[Path, list[dict]],
    reference_files: set[Path],
    rename_params: dict,
) -> dict[Path, list[dict]]:
    """Reconcile the edit targets with the server's view before writing.

    The ranges were computed against the text the server last held for
    each target; a target that moved on disk since then must not have
    those ranges applied to bytes they were never computed for. Every
    target is cage- and key-checked first (nothing sensitive is sent to
    the server), then resynchronized; any target the session had not
    synced before (a didOpen - the server's view of it may predate the
    session) or that drifted (a didChange) makes the answer suspect, so
    the rename is asked exactly once more against the fresh view, and a
    didChange on that second pass - a file being modified externally
    right now - refuses the whole rename with nothing written."""
    for path in edits_by_path:
        _validate_rename_target(root, root_norm, path)
    actions = await _sync_rename_targets(manager, edits_by_path)
    if all(action == LspManager.SYNC_NONE for action in actions):
        return edits_by_path
    retry = await _server_request(
        manager, "textDocument/rename", rename_params, REQUEST_TIMEOUT_S
    )
    refreshed = _edits_of(retry)
    if not _rename_settled(reference_files, refreshed):
        raise _rename_inconsistent_error(root, root_norm, reference_files, refreshed)
    for path in refreshed:
        _validate_rename_target(root, root_norm, path)
    actions = await _sync_rename_targets(manager, refreshed)
    if LspManager.SYNC_DID_CHANGE in actions:
        raise tool_error(
            "RENAME_INCONSISTENT",
            "a file this rename would edit changed on disk again while the "
            "rename was being computed (it is being modified externally "
            "during the session); the whole rename was refused and nothing "
            "was written",
        )
    return refreshed


# -- the factory -------------------------------------------------------------


def make_lsp_tools(
    workspace_path: str | Path, pool: LspPool | None = None
) -> list[StructuredTool]:
    """Build the LSP toolset bound to one workspace root.

    Returns an empty list when the workspace has no Python source or the
    language server wheels are missing from this environment - a toolset
    the workspace cannot use is not registered, keeping the model's
    table honest. ``pool`` overrides the process-wide default pool; it
    is the seam tests and future runners inject a stubbed or configured
    server through."""
    root = Path(workspace_path).resolve()
    if resolve_server_command() is None:
        return []
    if not _has_python_source(root):
        return []
    root_norm = normcase_plain(root)

    async def acquire() -> LspManager:
        if pool is not None:
            return await pool.get(root)
        return await get_manager(root)

    def _capped_locations(
        raw_locations: list[dict], key: str
    ) -> dict:
        cache: dict[Path, list[str] | None] = {}
        entries = [
            entry
            for entry in (
                _location_entry(item, root, root_norm, cache)
                for item in raw_locations
            )
            if entry is not None
        ]
        total = len(entries)
        truncated = total > MAX_LOCATION_RESULTS
        note = (
            f"results capped at {MAX_LOCATION_RESULTS} of {total}"
            if truncated
            else None
        )
        return {
            key: entries[:MAX_LOCATION_RESULTS],
            "count": total,
            "truncated": truncated,
            "note": note,
        }

    async def lsp_definition(file: str, line: int, column: int | None = None) -> str:
        manager, uri, rel, _lines, position = await _open_document(
            acquire, root, file, line, column
        )
        result = await _cold_tolerant_query(
            manager,
            "textDocument/definition",
            {"textDocument": {"uri": uri}, "position": position.protocol},
        )
        envelope = {
            "file": rel,
            **_capped_locations(_as_location_list(result), "definitions"),
        }
        return json.dumps(envelope, ensure_ascii=False)

    async def lsp_references(
        file: str, line: int, column: int | None = None, include_declaration: bool = False
    ) -> str:
        manager, uri, rel, _lines, position = await _open_document(
            acquire, root, file, line, column
        )
        result = await _cold_tolerant_query(
            manager,
            "textDocument/references",
            {
                "textDocument": {"uri": uri},
                "position": position.protocol,
                "context": {"includeDeclaration": bool(include_declaration)},
            },
        )
        envelope = {
            "file": rel,
            **_capped_locations(_as_location_list(result), "references"),
        }
        return json.dumps(envelope, ensure_ascii=False)

    async def lsp_diagnostics(file: str) -> str:
        candidate = safe_resolve(root, file)
        _reject_resolved_key_material(root, candidate)
        try:
            manager = await acquire()
            uri = await manager.ensure_sync(candidate)
        except LspError as e:
            raise tool_error(e.code, e.message) from None
        except OSError as e:
            raise tool_error(
                "FILE_NOT_FOUND", f"cannot read {file!r}: {e.strerror or e}"
            ) from None
        try:
            diagnostics, fresh = await manager.wait_diagnostics(
                uri, timeout_s=DIAGNOSTICS_WAIT_S
            )
        except LspError as e:
            raise tool_error(e.code, e.message) from None
        try:
            data = candidate.read_bytes()
        except OSError as e:
            raise tool_error("IO_ERROR", f"cannot read {file!r}: {e.strerror or e}") from None
        lines = data.decode("utf-8-sig", errors="replace").split("\n")

        notes: list[str] = []
        entries: list[dict] = []
        message_cut = False
        listed = diagnostics[:MAX_DIAGNOSTICS]
        for raw in listed:
            if not isinstance(raw, dict):
                continue
            raw_range = raw.get("range")
            span = raw_range if isinstance(raw_range, dict) else {}
            raw_start = span.get("start")
            start = raw_start if isinstance(raw_start, dict) else {}
            raw_end = span.get("end")
            end = raw_end if isinstance(raw_end, dict) else start
            line, character = _one_based(lines, start.get("line"), start.get("character"))
            end_line, end_character = _one_based(
                lines, end.get("line"), end.get("character")
            )
            severity = raw.get("severity")
            if severity in SEVERITY_NAMES:
                severity_name = SEVERITY_NAMES[severity]
            elif severity is None:
                severity_name = "error"
            else:
                severity_name = f"severity-{severity}"
            message = str(raw.get("message") or "")
            if len(message) > MAX_MESSAGE_CHARS:
                message = message[:MAX_MESSAGE_CHARS]
                message_cut = True
            source = raw.get("source")
            entries.append(
                {
                    "line": line,
                    "character": character,
                    "end_line": end_line,
                    "end_character": end_character,
                    "severity": severity_name,
                    "message": message,
                    "source": source if isinstance(source, str) else None,
                }
            )
        total = len(diagnostics)
        truncated = total > len(listed) or message_cut
        if total > len(listed):
            notes.append(f"diagnostics capped at {MAX_DIAGNOSTICS} of {total}")
        if message_cut:
            notes.append(f"messages capped at {MAX_MESSAGE_CHARS} chars")
        if not fresh:
            notes.append(
                "diagnostics may be cached from before the latest sync; the "
                "server did not report a fresh analysis within the wait window"
            )
        envelope = {
            "file": rel_posix(root, candidate),
            "diagnostics": entries,
            "count": total,
            "fresh": fresh,
            "truncated": truncated,
            "note": "; ".join(notes) or None,
        }
        return json.dumps(envelope, ensure_ascii=False)

    async def lsp_rename(
        file: str, line: int, column: int | None = None, new_name: str = ""
    ) -> str:
        if not new_name or "\x00" in new_name:
            raise tool_error("INVALID_ARGUMENT", "new_name must be a non-empty string")
        if not new_name.isidentifier() or keyword.iskeyword(new_name):
            raise tool_error(
                "INVALID_ARGUMENT",
                f"new_name {new_name!r} is not a valid Python identifier "
                "(keywords cannot name symbols)",
            )
        manager, uri, rel, _lines, position = await _open_document(
            acquire, root, file, line, column
        )
        old_name = _identifier_at(position.line_text, position.column)
        # A rename is a multi-file write read out of the server's
        # workspace index, and an index still warming up yields partial
        # or empty edit sets - a renamed declaration whose callers are
        # left behind, or no edits at all while references exist. Every
        # file referencing the symbol must appear among the rename's
        # targets (the declaration included), so the reference set is
        # fetched first and the edit set is checked against it; an
        # inconsistent answer is re-asked once after the settle pause
        # and refused if it stays inconsistent.
        references_result = await _cold_tolerant_query(
            manager,
            "textDocument/references",
            {
                "textDocument": {"uri": uri},
                "position": position.protocol,
                "context": {"includeDeclaration": True},
            },
        )
        reference_files = _location_paths(_as_location_list(references_result))

        rename_params = {
            "textDocument": {"uri": uri},
            "position": position.protocol,
            "newName": new_name,
        }

        async def _ask_rename() -> Any:
            return await _cold_tolerant_query(
                manager, "textDocument/rename", rename_params
            )

        edits_by_path = _edits_of(await _ask_rename())
        if not _rename_settled(reference_files, edits_by_path):
            await asyncio.sleep(COLD_RETRY_WAIT_S)
            edits_by_path = _edits_of(await _ask_rename())
            if not _rename_settled(reference_files, edits_by_path):
                raise _rename_inconsistent_error(
                    root, root_norm, reference_files, edits_by_path
                )
        if not edits_by_path:
            return json.dumps(
                {
                    "file": rel,
                    "changed_files": [],
                    "edits_count": 0,
                    "per_file": {},
                    "note": "the server reported no edits for this symbol",
                },
                ensure_ascii=False,
            )
        # Every edit target is reconciled with the server's view of the
        # disk before anything is written: ranges computed against text
        # that has since moved would rewrite the wrong bytes while
        # reporting success.
        edits_by_path = await _reconcile_rename_edits(
            manager, root, root_norm, edits_by_path, reference_files, rename_params
        )
        if not edits_by_path:
            return json.dumps(
                {
                    "file": rel,
                    "changed_files": [],
                    "edits_count": 0,
                    "per_file": {},
                    "note": "the server reported no edits for this symbol",
                },
                ensure_ascii=False,
            )
        # The whole read-compute-write span serializes with the other
        # edit tools on the one process-wide lock: a rename racing a
        # replace_in_file against the same file must not interleave
        # read-modify-write cycles, so the batch is prepared (every
        # byte read and computed) inside the lock, not just written.
        with _EDIT_LOCK:
            prepared = _prepare_rename_writes(
                root, root_norm, edits_by_path, manager, old_name
            )
            for resolved, _rel, blob, _count in prepared:
                _atomic_write_bytes(root, root_norm, resolved, blob)
        envelope = {
            "file": rel,
            "changed_files": sorted(rel for _r, rel, _b, _c in prepared),
            "edits_count": sum(count for _r, _rl, _b, count in prepared),
            "per_file": {rel: count for _r, rel, _b, count in prepared},
            "note": None,
        }
        return json.dumps(envelope, ensure_ascii=False)

    definition_tool = StructuredTool(
        name="lsp_definition",
        description=(
            "Jump to the definition of the symbol at a 1-based line and column of "
            "a Python file (local language server, works offline). Lines and "
            "columns are 1-based; the column may be omitted, which targets the "
            'first non-blank text of the line. Returns a JSON object: {"file", '
            '"definitions": [{"path", "line", "character", "end_line", '
            '"end_character"}], "count", "truncated", "note"} (workspace-relative '
            "posix paths, 1-based again; definitions outside the workspace, like "
            'stdlib, are absolute) or {"error": {"code", "message"}}. Prefer this '
            "over grep when you need where a name truly comes from."
        ),
        args_schema=_FileArgs,
        coroutine=lsp_definition,
        handle_tool_error=True,
    )
    references_tool = StructuredTool(
        name="lsp_references",
        description=(
            "List every reference to the symbol at a 1-based line and column of a "
            "Python file (call sites and assignments; the declaration only with "
            "include_declaration). Lines and columns are 1-based; the column may "
            'be omitted. Returns a JSON object: {"file", "references": [{"path", '
            '"line", "character", "end_line", "end_character"}], "count", '
            '"truncated", "note"} or {"error": {"code", "message"}}. Cheaper and '
            "exact where search_text would need several rounds."
        ),
        args_schema=_ReferencesArgs,
        coroutine=lsp_references,
        handle_tool_error=True,
    )
    diagnostics_tool = StructuredTool(
        name="lsp_diagnostics",
        description=(
            "Type-aware diagnostics for one Python file (local language server, "
            "works offline; reads the workspace's own configuration). Syncs the "
            "file's current bytes first, so it sees edits just made. Returns a "
            'JSON object: {"file", "diagnostics": [{"line", "character", '
            '"end_line", "end_character", "severity", "message", "source"}], '
            '"count", "fresh", "truncated", "note"} - severity is one of error, '
            "warning, info, hint; a note discloses stale-cache answers and "
            'capping - or {"error": {"code", "message"}}. Use it to verify a '
            "Python edit: a clean result (or only the errors that predated the "
            "edit) is real verification, not a guess."
        ),
        args_schema=_DiagnosticsArgs,
        coroutine=lsp_diagnostics,
        handle_tool_error=True,
    )
    rename_tool = StructuredTool(
        name="lsp_rename",
        description=(
            "Rename a symbol at a 1-based line and column of a Python file "
            "everywhere it appears across the workspace's Python files (local "
            "language server). Lines and columns are 1-based; the column may be "
            "omitted. All files are computed first, checked to cover every "
            "reference to the symbol, and written atomically as one batch; a "
            "target outside the workspace (or into .git or key material), or an "
            "incomplete edit set, refuses the whole rename with nothing written. "
            'Returns a JSON object: {"file", "changed_files", "edits_count", '
            '"per_file", "note"} or {"error": {"code", "message"}}. This edits '
            "files: it needs edit approval."
        ),
        args_schema=_RenameArgs,
        coroutine=lsp_rename,
        handle_tool_error=True,
    )
    return [definition_tool, references_tool, diagnostics_tool, rename_tool]
