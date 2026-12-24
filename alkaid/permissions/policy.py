"""Permission policy: where every proposed tool call's fate is decided.

The model proposes tool calls, this module decides whether each may run,
and the executor only consumes the recorded decisions - it never
re-decides. Three verdicts exist: "allow" executes, "deny" refuses with
the rule and reason stated, and "ask" needs a human decision. In
non-interactive runs "ask" is recorded as a refusal whose reason says how
to obtain approval (an interactive approval prompt, or a less restrictive
permission mode).

Evaluation order, first match wins, with deny sources outranking allow
sources:

1. dangerous-command patterns (run_command only) - a remembered
   "always allow" can never bypass them;
2. remembered allowances loaded from the permissions file (the "always
   allow" choice of an earlier approval);
3. the mode's per-tool defaults::

       default      read=allow   write=ask   command=ask
       accept-edits read=allow   write=allow command=ask
       yolo         read=allow   write=allow command=allow

   (dangerous patterns still deny under yolo: they are a guardrail
   against footguns, not a permission grant to withhold). Read-only and
   agent-state tools are mode-independent and allowed everywhere:
   observing the workspace and updating the task list touch nothing
   that approval exists to guard;
4. unknown tool names fail closed as denied.

The permissions file lives OUTSIDE any workspace (by default
``~/.alkaid/permissions.json``) on purpose: an agent equipped with
file-edit tools must not be able to grant itself permissions by editing
the file. The file is plain JSON and safe to hand-edit; it is read once
per run.
"""

from __future__ import annotations

import contextlib
import fnmatch
import json
import os
import re
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path, PurePath
from typing import Literal, NamedTuple

PermissionMode = Literal["default", "accept-edits", "yolo"]
"""The three permission modes, from ask-for-everything to allow-all-but-danger."""

Decision = Literal["allow", "ask", "deny"]
"""The three verdicts a proposed tool call can receive."""

READ_TOOL_NAMES = frozenset(
    {"read_file", "list_files", "search_text", "glob_files", "git_status", "git_diff"}
)
"""Tools that only observe the workspace - filesystem reads and read-only
git views over fixed argv: always allowed in every mode."""

STATE_TOOL_NAMES = frozenset({"todo_write", "memory_save", "memory_search"})
"""Tools that mutate only agent-internal state (never the workspace):
the task list and the cross-thread memory store. Their durability comes
from the graph checkpoint or the store itself, not the intent journal;
always allowed in every mode."""

WRITE_TOOL_NAMES = frozenset({"write_file", "replace_in_file", "multi_edit"})
"""Tools that modify workspace files: ask by default, allowed under
accept-edits and yolo."""

COMMAND_TOOL_NAMES = frozenset({"run_command"})
"""The shell tool: ask unless a mode or a remembered entry allows it."""

MODES = frozenset({"default", "accept-edits", "yolo"})
"""Every valid permission mode."""

DENY_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "format-volume",
        re.compile(r"(?:^|[|;&]\s*)format(?:\.com)?\b[^|;&]*[a-z]:|format-volume", re.I),
        "formatting a volume",
    ),
    (
        "cleanmgr-verylowdisk",
        re.compile(r"(?:^|[|;&]\s*)cleanmgr\b[^|;&]*verylowdisk", re.I),
        "a one-shot drive-cleanup invocation",
    ),
)
"""Standalone dangerous shapes refused in every mode. The delete-family
guardrails below cannot be expressed as single patterns (PowerShell
accepts combined, split, and abbreviated flags in any order), so they are
checked structurally per pipeline segment instead."""

_DELETE_FAMILY = re.compile(r"\b(?:rm|remove-item|rd|ri|del|erase)\b", re.I)
"""Any delete command, PowerShell cmdlet or unix-style alias."""

_RECURSE_FLAG = re.compile(r"(?:^|\s)-{1,2}(?:r|rec(?:urse)?|rf|fr)(?::\w+)?\b", re.I)
"""A recursion flag: -r, -Recurse (with abbreviations), -rf/-fr clusters,
and the -Flag:Value spelling. Matched as exact flag tokens, not as "any
flag containing an r" - a plain -Force must not read as recursion."""

_FORCE_FLAG = re.compile(r"(?:^|\s)-{1,2}(?:f|fo|for|forc|force|fr|rf)(?::\w+)?\b", re.I)
"""A force flag: -f, -Force with abbreviations, -fr/-rf clusters, and the
-Flag:Value spelling."""

_ROOT_TARGET = re.compile(r"""(?:\s|^)['\"]?(?:\.(?:\\|/)?|\*)['\"]?\s*$""", re.I)
"""A delete whose target is the working directory itself: ``.``, ``.\\``,
``*``, in plain or quoted form, at the end of the segment."""

PERMISSIONS_FILE = Path.home() / ".alkaid" / "permissions.json"
"""Default location of the remembered-allowances file, outside every
workspace so the agent's own file tools cannot reach it."""

LOCK_STALE_S = 10.0
"""A lock file older than this is considered abandoned by a crashed
holder and gets broken; legitimate writes take milliseconds."""

LOCK_WAIT_S = 5.0
"""How long a writer waits for the permissions lock before failing."""


class PermissionVerdict(NamedTuple):
    """One decision for one proposed tool call, with its provenance."""

    decision: Decision
    rule_id: str
    reason: str


class AllowEntry(NamedTuple):
    """One remembered allowance ("always allow") from the permissions file."""

    tool: str
    path: str | None
    command: str | None


def _danger_hit(command: str) -> tuple[str, str] | None:
    """The first dangerous shape the command contains, if any.

    Statements are split on ``;`` and each statement's pipeline on ``|``:
    recursion and force in the SAME segment as a delete mean a
    recursive-force delete; recursion UPSTREAM of a piped delete means the
    enumeration feeds the delete; and a recursive delete whose target is
    the working directory itself is refused however it is spelled.
    """
    for rule_id, pattern, why in DENY_PATTERNS:
        if pattern.search(command):
            return rule_id, why
    for statement in re.split(r";", command):
        segments = statement.split("|")
        deletes = [i for i, seg in enumerate(segments) if _DELETE_FAMILY.search(seg)]
        if not deletes:
            continue
        recurses = [i for i, seg in enumerate(segments) if _RECURSE_FLAG.search(seg)]
        forces = [i for i, seg in enumerate(segments) if _FORCE_FLAG.search(seg)]
        if any(i in recurses and i in forces for i in deletes):
            return (
                "delete-recursive-force",
                "a delete command with both recursion and force",
            )
        if recurses and any(_ROOT_TARGET.search(segments[i]) for i in deletes):
            return (
                "recursive-delete-at-root",
                "a recursive delete aimed at the working directory itself",
            )
        if any(r < d for r in recurses for d in deletes):
            return (
                "recursive-piped-delete",
                "a recursive enumeration piped into a delete",
            )
    return None


def remember_entry_for(tool_name: str, args: Mapping) -> AllowEntry | None:
    """The exact-value allowance entry an "always allow" choice produces.

    Write tools remember the path as given, the shell remembers the
    command text as given - never a guessed wildcard: widening a
    remembered scope is a deliberate human edit of the permissions file.
    """
    if tool_name in WRITE_TOOL_NAMES:
        path = str(args.get("path") or "")
        return AllowEntry(tool=tool_name, path=path, command=None) if path else None
    if tool_name in COMMAND_TOOL_NAMES:
        command = str(args.get("command") or "")
        return AllowEntry(tool=tool_name, path=None, command=command) if command else None
    return None


@contextlib.contextmanager
def _exclusive_lock(lock_path: Path):
    """Best-effort cross-process mutual exclusion via an O_EXCL lock file.

    Two processes remembering allowances concurrently must not run their
    read-merge-write passes interleaved (the last snapshot would silently
    drop the other's entry). Creation with O_EXCL is atomic; a holder
    that crashed without cleanup leaves a stale lock, which is broken
    once older than the stale window.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + LOCK_WAIT_S
    fd = -1
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                stale = time.time() - lock_path.stat().st_mtime > LOCK_STALE_S
                if stale:
                    lock_path.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError(f"permissions lock {lock_path} stayed busy over {LOCK_WAIT_S}s")
            time.sleep(0.05)
    try:
        yield
    finally:
        os.close(fd)
        with contextlib.suppress(OSError):
            lock_path.unlink()


def _append_permissions_entry(entry: AllowEntry, file: Path) -> None:
    """Persist one allowance entry, creating or updating the file atomically.

    The whole read-merge-write pass runs under an exclusive lock file, so
    concurrent writers merge instead of overwriting each other's entries;
    each writer uses its own temporary file and the final rename is
    atomic. A present-but-unparseable file is refused, never silently
    replaced: it is hand-edited configuration, and destroying it would
    quietly change what the agent may do.
    """
    with _exclusive_lock(file.with_name(file.name + ".lock")):
        data: dict = {"version": 1, "allow": []}
        if file.is_file():
            try:
                loaded = json.loads(file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as e:
                raise ValueError(f"cannot read permissions file {file}: {e}") from None
            if not isinstance(loaded, dict) or not isinstance(loaded.get("allow"), list):
                raise ValueError(f"permissions file {file} must hold an object with an 'allow' list")
            data = loaded
        allow = data["allow"]
        candidate = {"tool": entry.tool, "path": entry.path, "command": entry.command}
        if candidate not in [dict(item) for item in allow if isinstance(item, dict)]:
            allow.append(candidate)
        file.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=file.name + ".", dir=str(file.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(data, ensure_ascii=False, indent=2))
            os.replace(tmp_name, file)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise


class PermissionPolicy:
    """The rule table plus mode that turns tool calls into verdicts."""

    def __init__(
        self,
        mode: PermissionMode = "default",
        allow_entries: list[AllowEntry] | None = None,
        source_path: Path | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown permission mode {mode!r}; expected one of {sorted(MODES)}")
        self.mode = mode
        self.allow_entries: list[AllowEntry] = allow_entries or []
        # Where "always allow" choices persist: the file the allowances
        # were loaded from, so a policy pointed at a custom file keeps a
        # single store instead of splitting across two.
        self.source_path: Path = source_path if source_path is not None else PERMISSIONS_FILE

    @classmethod
    def from_file(
        cls, mode: PermissionMode = "default", path: Path | None = None
    ) -> PermissionPolicy:
        """Load the remembered allowances; a missing file is an empty list.

        A present-but-broken file raises: the file is hand-edited
        configuration, and silently ignoring it would quietly change what
        the agent may do.
        """
        file = path or PERMISSIONS_FILE
        if not file.is_file():
            return cls(mode=mode, source_path=file)
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise ValueError(f"cannot read permissions file {file}: {e}") from None
        if not isinstance(data, dict) or not isinstance(data.get("allow", []), list):
            raise ValueError(f"permissions file {file} must hold an object with an 'allow' list")
        entries: list[AllowEntry] = []
        for item in data["allow"]:
            if not isinstance(item, dict):
                raise ValueError(f"permissions file {file}: every allow entry must be an object")
            entry_path = item.get("path")
            entry_command = item.get("command")
            if entry_path is not None and not isinstance(entry_path, str):
                raise ValueError(f"permissions file {file}: entry 'path' must be a string")
            if entry_command is not None and not isinstance(entry_command, str):
                raise ValueError(f"permissions file {file}: entry 'command' must be a string")
            entries.append(
                AllowEntry(tool=str(item.get("tool", "")), path=entry_path, command=entry_command)
            )
        return cls(mode=mode, allow_entries=entries, source_path=file)

    def _remembered(self, tool_name: str, args: Mapping) -> AllowEntry | None:
        """The first remembered entry that covers this call, if any."""
        for entry in self.allow_entries:
            if entry.tool != tool_name:
                continue
            if entry.path is not None:
                target = str(args.get("path", ""))
                # ``..`` components are not matched: glob semantics would
                # let "src/**" cover "src/../anywhere", widening a
                # remembered scope to the whole workspace.
                if ".." not in PurePath(target).parts and PurePath(target).full_match(entry.path):
                    return entry
            elif entry.command is not None:
                if fnmatch.fnmatch(str(args.get("command", "")), entry.command):
                    return entry
            else:
                return entry  # a tool-wide entry: no finer key to match
        return None

    def remember(self, entry: AllowEntry) -> None:
        """Make one allowance permanent: effective immediately in this
        run and persisted to the permissions file for every later one."""
        if entry not in self.allow_entries:
            self.allow_entries.append(entry)
        _append_permissions_entry(entry, self.source_path)

    def decide(self, tool_name: str, args: Mapping) -> PermissionVerdict:
        """Decide one proposed tool call; pure, no state changes."""
        if tool_name in COMMAND_TOOL_NAMES:
            hit = _danger_hit(str(args.get("command", "")))
            if hit is not None:
                rule_id, why = hit
                return PermissionVerdict(
                    "deny",
                    f"danger:{rule_id}",
                    f"refused: {why} is on the dangerous-command list and is denied in every mode",
                )
        remembered = self._remembered(tool_name, args)
        if remembered is not None:
            return PermissionVerdict(
                "allow",
                "remembered",
                "always allowed by the permissions file",
            )
        if tool_name in READ_TOOL_NAMES:
            return PermissionVerdict(
                "allow", "read-tools", "read-only tools are always allowed"
            )
        if tool_name in STATE_TOOL_NAMES:
            return PermissionVerdict(
                "allow",
                "state-tools",
                "agent-state tools are always allowed; they never touch the workspace",
            )
        if tool_name in WRITE_TOOL_NAMES:
            if self.mode in ("accept-edits", "yolo"):
                return PermissionVerdict(
                    "allow",
                    f"mode:{self.mode}",
                    f"file edits are allowed under the {self.mode} permission mode",
                )
            return PermissionVerdict(
                "ask",
                "mode:default",
                "file edits need approval in the default permission mode "
                "(interactive approval, --permission-mode accept-edits, or an "
                "always-allow entry in the permissions file)",
            )
        if tool_name in COMMAND_TOOL_NAMES:
            if self.mode == "yolo":
                return PermissionVerdict(
                    "allow", "mode:yolo", "commands are allowed under the yolo permission mode"
                )
            return PermissionVerdict(
                "ask",
                f"mode:{self.mode}",
                "commands need approval in this permission mode (interactive "
                "approval, --permission-mode yolo, or an always-allow entry in "
                "the permissions file)",
            )
        return PermissionVerdict(
            "deny",
            "unknown-tool",
            f"refused: {tool_name!r} is not a registered tool",
        )
