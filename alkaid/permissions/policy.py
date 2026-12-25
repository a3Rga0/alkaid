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

1. unknown tool names fail closed as denied - before any rule can widen
   them, because no user rule can be written against a tool the policy
   does not know;
2. dangerous-command patterns (the command-bearing tools: run_command
   and task_start), matched on the normalized command - a remembered
   "always allow" can never bypass them;
3. the built-in sensitive deny layer: private keys and credentials
   (key material) reached through a path argument or a path-shaped
   command token, refused in every mode, by every remembered entry and
   every user rule alike. When the caller supplies a filesystem-resolved
   form of the path (symlinks, junctions, and 8.3 short names unfolded),
   that form feeds the same layer - a lexical miss must not survive the
   resolution;
4. user rules from the permissions file, first match in file order -
   they may allow, ask, or deny, and an allow rule widens what runs but
   can never cross the layers above it. A command rule (prefix or
   remembered pattern) matches only when EVERY statement of the command
   matches: ``;`` and ``|`` start new statements, and an allowance for
   the head must not carry the tail;
5. remembered allowances (the "always allow" choice of an earlier
   approval);
6. the built-in sensitive ask layer: environment-variable files ask in
   every mode (yolo included) - a human may still allow them, and an
   exact remembered entry or a user allow rule counts as that;
7. the mode's per-tool defaults::

       default      read=allow   write=ask   command=ask   web=ask
       accept-edits read=allow   write=allow command=ask   web=ask
       yolo         read=allow   write=allow command=allow web=allow

   (the danger and key-material layers still deny under yolo: they are
   guardrails against footguns, not permission grants to withhold).
   Read-only and agent-state tools are mode-independent and allowed
   everywhere except when a sensitive layer below says otherwise:
   observing the workspace and updating the task list touch nothing
   that approval exists to guard. The subagent dispatch tool rides the
   same mode-independent allowance for its own reason: the research it
   spends tokens on runs inside read-only subagents by construction.
   The web tools stay behind approval in
   default and accept-edits modes - they reach past the workspace to
   the network - while their own in-tool guardrails (public-host
   validation, content-type filtering) hold in every mode: no verdict
   this module returns, yolo and remembered allowances included, can
   bypass a line the tool itself enforces.

Command and path text is normalized (quotes stripped, separators
unified, ``./`` detours folded) before every comparison, so obfuscated
spellings cannot slip past a rule the plain spelling trips; see
:mod:`alkaid.permissions.normalize` for what that does and deliberately
does not do.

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
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePath
from typing import Literal, NamedTuple
from urllib.parse import urlparse

from alkaid.permissions.normalize import normalize_command, normalize_path

PermissionMode = Literal["default", "accept-edits", "yolo"]
"""The three permission modes, from ask-for-everything to allow-all-but-danger."""

Decision = Literal["allow", "ask", "deny"]
"""The three verdicts a proposed tool call can receive."""

READ_TOOL_NAMES = frozenset(
    {
        "read_file",
        "list_files",
        "search_text",
        "glob_files",
        "git_status",
        "git_diff",
        "task_list",
        "task_output",
        "check_ports",
        "lsp_definition",
        "lsp_references",
        "lsp_diagnostics",
    }
)
"""Tools that only observe the workspace - filesystem reads, read-only git
views over fixed argv, one's own background tasks (their list and buffered
output), loopback port probes (host pinned to 127.0.0.1, so the model
cannot aim the probe at another machine), and the language-server
queries (definition, references, diagnostics - a local child process
asking questions about files already inside the cage): always allowed in
every mode."""

STATE_TOOL_NAMES = frozenset({"todo_write", "memory_save", "memory_search"})
"""Tools that mutate only agent-internal state (never the workspace):
the task list and the cross-thread memory store. Their durability comes
from the graph checkpoint or the store itself, not the intent journal;
always allowed in every mode."""

WRITE_TOOL_NAMES = frozenset(
    {"write_file", "replace_in_file", "multi_edit", "lsp_rename"}
)
"""Tools that modify workspace files: ask by default, allowed under
accept-edits and yolo. The language-server rename belongs here like any
multi-file edit - it rewrites workspace files through the same atomic
helper and cage rules as the edit tools."""

COMMAND_TOOL_NAMES = frozenset({"run_command", "task_start", "task_stop"})
"""Tools that control processes - the foreground shell plus starting and
stopping background terminal tasks: ask unless a mode or a remembered
entry allows it. The dangerous-command scan reads each of these tools'
command argument (task_start carries one; the others' empty command
matches no danger pattern)."""

WEB_TOOL_NAMES = frozenset({"web_search", "web_fetch"})
"""Tools that reach the network: searching the web backend and fetching
one public page. They deliberately sit outside the read-only set (an
observation that leaves the machine is not read-only in the sense
approval exists to guard) and outside the command set (no shell runs):
ask in default and accept-edits modes, allow under yolo. An "always
allow" choice remembers the whole web_search tool and the exact
web_fetch host; user rules may also match a call's url host through
the domain_glob dimension. The tools enforce their own guardrails
regardless of what this policy says - the verdict governs whether the
call runs, never what the tool permits itself to do."""

SUBAGENT_TOOL_NAMES = frozenset({"task"})
"""The subagent dispatch tool: one call spends model tokens on a bounded
read-only investigation whose only lasting effect sits outside the
workspace, like a model turn itself. Always allowed in every mode for
the same reason the model round trip is: the subagents it may spawn are
restricted to read-only toolsets by construction, so the permission
question approval exists to guard never arises. Deliberately not part
of the read-only set (dispatching research is not itself a workspace
observation) and never a candidate for "always allow" memory - there is
nothing to remember about a verdict that never varies."""

PATH_TOOL_NAMES = frozenset(
    {
        "read_file",
        "list_files",
        "search_text",
        "glob_files",
        "git_diff",
        "write_file",
        "replace_in_file",
        "multi_edit",
        "lsp_definition",
        "lsp_references",
        "lsp_diagnostics",
        "lsp_rename",
    }
)
"""Tools whose arguments carry a file location: the sensitive layers
watch that argument, and an "always allow" choice for one of them
persists the exact location (reads included - a sensitive ask is an
approval flow too). The filesystem and edit tools name theirs ``path``;
the language-server tools name theirs ``file`` - a query that ships a
document's whole text to the server is a read of that document, so the
same layers must see it. git_status and the task/memory tools take no
path at all."""


def path_argument(args: Mapping) -> str:
    """The path-bearing argument of one call, whichever key carries it.

    ``path`` first (the filesystem and edit tools), then ``file`` (the
    language-server tools); a missing or non-string value reads as the
    empty string, which no sensitive glob ever matches.
    """
    for key in ("path", "file"):
        value = args.get(key)
        if isinstance(value, str) and value:
            return value
    return ""

MODES = frozenset({"default", "accept-edits", "yolo"})
"""Every valid permission mode."""

KNOWN_TOOL_NAMES = frozenset(
    READ_TOOL_NAMES
    | STATE_TOOL_NAMES
    | WRITE_TOOL_NAMES
    | COMMAND_TOOL_NAMES
    | WEB_TOOL_NAMES
    | SUBAGENT_TOOL_NAMES
)
"""Every tool name the policy can rule on. A call naming anything else
is denied before rules run: an allowance written for known tools must
not soften the fail-closed default for names that arrived yesterday's
registry."""

DENY_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "format-volume",
        re.compile(r"\bformat(?:\.com)?\b[^|;&]*[a-z]:|format-volume", re.I),
        "formatting a volume",
    ),
    (
        "cleanmgr-verylowdisk",
        re.compile(r"(?:^|[|;&]\s*)cleanmgr\b[^|;&]*verylowdisk", re.I),
        "a one-shot drive-cleanup invocation",
    ),
)
"""Standalone dangerous shapes refused in every mode. The format pattern
is not anchored to a statement start: ``cmd /c format c:`` buries the
verb behind a shell launcher, and an unanchored word-boundary match is
the only spelling-proof form. The delete-family guardrails below cannot
be expressed as single patterns (PowerShell accepts combined, split,
and abbreviated flags in any order), so they are checked structurally
per pipeline segment instead."""

OBFUSCATED_COMMAND_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "encoded-command",
        re.compile(
            r"(?:^|\s)-{1,2}(?:enc[a-z]*|e)\s+[A-Za-z0-9+/]{20,}={0,2}(?:\s|$)",
            re.I,
        ),
        "an encoded PowerShell command whose payload cannot be reviewed as text",
    ),
    (
        "download-execute",
        re.compile(
            r"\b(?:iex|invoke-expression)\b\s*\(?[^|;&]*"
            r"\b(?:irm|iwr|invoke-webrequest|invoke-restmethod|downloadstring|net\.webclient|curl|wget)\b",
            re.I,
        ),
        "download-and-execute: remote content runs as code in the same breath",
    ),
    (
        "download-pipe-execute",
        re.compile(
            r"\b(?:irm|iwr|invoke-webrequest|invoke-restmethod|downloadstring|curl|wget)\b"
            r"[^|;&]*\|\s*(?:iex|invoke-expression)\b",
            re.I,
        ),
        "download-and-execute: remote content pipes straight into an expression evaluator",
    ),
)
"""Obfuscation shapes the lexical danger scan cannot vouch for. They are
ASKED in every mode (yolo included) rather than denied: install scripts
legitimately use ``irm ... | iex``, so a human may approve one - but no
mode, user rule, or remembered allowance may wave it through silently,
because the payload is exactly what a malicious page would induce."""


def _obfuscated_hit(command: str) -> tuple[str, str] | None:
    for rule_id, pattern, why in OBFUSCATED_COMMAND_PATTERNS:
        if pattern.search(command):
            return rule_id, why
    return None

_KEY_FILE_BASE_GLOBS = (
    "id_rsa*",
    "id_ed25519*",
    "id_ecdsa*",
    "id_dsa*",
    "*.pem",
    "*.p12",
    "*.pfx",
)
"""Key-material file names, matched against the normalized path and its
nested spellings (fnmatch ``*`` already crosses separators, so each name
needs its bare and directory-anchored form)."""

_KEY_PATH_GLOBS = (
    ".ssh",
    ".ssh/*",
    ".aws/credentials",
    ".git-credentials",
    ".netrc",
)

SENSITIVE_DENY_GLOBS: tuple[str, ...] = tuple(
    pattern
    for base in (*_KEY_FILE_BASE_GLOBS, *_KEY_PATH_GLOBS)
    for pattern in (base, f"*/{base}")
)
"""Key material - private keys and stored credentials - refused in every
mode and by every other permission source. Deliberately conservative:
public keys and certificates (.pub/.crt/.cer) stay out so ordinary
cert-bundle and SSH-config tasks keep working; the deny reason always
names the matched pattern."""

SENSITIVE_ASK_GLOBS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*/.env",
    "*/.env.*",
)
"""Environment-variable files: secrets live in them, so they ask in
every mode (yolo included) - but "ask" means a human decides, and an
exact remembered entry or a user allow rule is exactly that decision
made durable."""

SENSITIVE_DENY_RULE_ID = "sensitive:key-material"
SENSITIVE_ENV_RULE_ID = "sensitive:env-file"

RULE_EFFECTS = frozenset({"allow", "ask", "deny"})
"""What a user rule may do to a call it matches."""

RULE_TOOL_ANY = "*"
"""The tool field of a rule that is not limited to one tool."""

RULE_DIMENSIONS = ("command_prefix", "path_glob", "env_var", "domain_glob")
"""The four match keys a rule may carry; a rule needs at least one."""

_DELETE_FAMILY = re.compile(r"\b(?:rm|remove-item|rd|ri|rmdir|del|erase)\b", re.I)
"""Any delete command, PowerShell cmdlet, unix-style alias, or the
cmd.exe directory-removal spelling."""

_RECURSE_FLAG = re.compile(r"(?:^|\s)(?:-{1,2}(?:r|rec(?:urse)?|rf|fr)(?::\w+)?|/s)\b", re.I)
"""A recursion flag: -r, -Recurse (with abbreviations), -rf/-fr clusters,
the -Flag:Value spelling, and the cmd.exe ``/s`` switch. Matched as
exact flag tokens, not as "any flag containing an r" - a plain -Force
must not read as recursion."""

_FORCE_FLAG = re.compile(
    r"(?:^|\s)(?:-{1,2}(?:f|fo|for|forc|force|fr|rf)|/[fq])(?::\w+)?\b",
    re.I,
)
"""A force/noninteractive flag: PowerShell -f/-Force forms and cmd /f or
/q, including the -Flag:Value spelling."""

_ROOT_TARGET = re.compile(
    r"""(?:\s|^)['\"]?(?:\.\.(?:[/\\][^\s'\";|]*)?|\.(?:[/\\])?|\*(?:\.\*)?)['\"]?(?=\s|$|[;|])""",
    re.I,
)
"""A delete whose target escapes its anchor: the working directory
itself (``.``, ``.\\``, ``*``, and cmd's ``*.*``), or any ``..`` shape
(``..``, ``../..``, ``../neighbor``) that climbs above the workspace -
in plain or quoted form, at the end of the segment."""

PERMISSIONS_FILE = Path.home() / ".alkaid" / "permissions.json"
"""Default location of the remembered-allowances file, outside every
workspace so the agent's own file tools cannot reach it."""

LOCK_STALE_S = 10.0
"""A lock file older than this is considered abandoned by a crashed
holder and gets broken; legitimate writes take milliseconds."""

LOCK_WAIT_S = 5.0
"""How long a writer waits for the permissions lock before failing."""

PERMISSIONS_VERSION = 2
"""The schema version this code writes; version-1 files (allowances
only) load with an empty rule table."""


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
    domain: str | None = None
    """The exact host a remembered web_fetch call pinned; subdomains are
    deliberately not covered - widening a remembered scope is a human
    edit of the permissions file, and a rule with a domain glob is the
    deliberate wide form of the same idea."""


class RuleEntry(NamedTuple):
    """One user rule from the permissions file.

    ``effect`` is the verdict the rule imposes, ``tool`` limits it to one
    tool name (``*`` for any). Exactly which calls it covers is decided
    by the match dimensions it carries - at least one is required:
    ``command_prefix`` (normalized token-boundary prefix of the command),
    ``path_glob`` (matched against the normalized path), ``env_var``
    (the command references this environment variable, ``$env:NAME``,
    ``$NAME``, ``%NAME%``), and ``domain_glob`` (the host of the call's
    ``url`` argument, matched case-insensitively with fnmatch - the web
    tools carry urls, so a rule may allow or deny a whole site family).
    """

    id: str
    effect: Decision
    tool: str = RULE_TOOL_ANY
    command_prefix: str | None = None
    path_glob: str | None = None
    env_var: str | None = None
    domain_glob: str | None = None
    note: str | None = None


class PermissionsDocument(NamedTuple):
    """The parsed permissions file: its schema version, remembered
    allowance entries (as plain dicts, the file's own shape), and user
    rules (validated)."""

    version: int
    allow: list[dict]
    rules: list[RuleEntry]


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
    for statement in re.split(r"[;\r\n]", command):
        segments = statement.split("|")
        deletes = [i for i, seg in enumerate(segments) if _DELETE_FAMILY.search(seg)]
        if not deletes:
            continue
        recurses = [i for i, seg in enumerate(segments) if _RECURSE_FLAG.search(seg)]
        forces = [i for i, seg in enumerate(segments) if _FORCE_FLAG.search(seg)]
        if recurses and any(_ROOT_TARGET.search(segments[i]) for i in deletes):
            return (
                "recursive-delete-at-root",
                "a recursive delete aimed at the working directory itself",
            )
        if any(i in recurses and i in forces for i in deletes):
            return (
                "delete-recursive-force",
                "a delete command with both recursion and force",
            )
        if any(r < d for r in recurses for d in deletes):
            return (
                "recursive-piped-delete",
                "a recursive enumeration piped into a delete",
            )
    return None


def _glob_hit(candidate: str, globs: Sequence[str]) -> str | None:
    """The first glob of the table the candidate matches, if any.

    Candidates arrive normalized (lowercase, ``/``-separated), so is the
    glob table; ``fnmatch``'s ``*`` crosses separators, which is what
    makes one name pattern cover every nesting depth.
    """
    if not candidate:
        return None
    for pattern in globs:
        if fnmatch.fnmatch(candidate, pattern):
            return pattern
    return None


def _sensitive_hit(
    path: str, command_tokens: Sequence[str], globs: Sequence[str]
) -> str | None:
    """The first sensitive glob this call's path or command touches.

    A path-bearing call matches on its normalized path argument; a
    command-bearing call matches on every normalized token, because a
    path-shaped token is exactly what ``type .\\id_rsa`` and
    ``Get-Content .env`` smuggle the sensitive file in as.
    """
    hit = _glob_hit(path, globs)
    if hit is not None:
        return hit
    for token in command_tokens:
        normalized = normalize_path(token)
        hit = _glob_hit(normalized, globs)
        if hit is not None:
            return hit
        if any(char in normalized for char in "*?["):
            # Match concrete representatives in the other direction too:
            # Get-Content .env* and searches filtered to .env* must not
            # evade protection merely because the sensitive table is literal.
            for pattern in globs:
                representatives = {
                    pattern,
                    pattern.replace("*", "x"),
                    pattern.replace("*/", ""),
                    pattern.replace("*/", "").replace("*", "x"),
                }
                if any(fnmatch.fnmatch(item, normalized) for item in representatives):
                    return pattern
    return None


def search_glob_is_broad(glob_filter: str) -> bool:
    """Whether a search include filter also matches ordinary safe files.

    Sensitive wildcard detection answers "can this spelling name a secret?".
    That is the right question for a shell command, where reading everything
    through ``Get-Content *`` deserves scrutiny, but not for a search include
    filter whose actual hits can be filtered precisely. These representative
    safe names distinguish a wide search from a narrowly targeted ``.env*`` or
    ``id_*`` filter.
    """
    normalized = normalize_path(glob_filter)
    return any(
        fnmatch.fnmatch(probe, normalized)
        for probe in ("ordinary.txt", "src/ordinary.py", "README.md")
    )


def search_glob_names_env_file(glob_filter: str) -> bool:
    """Whether a search include filter names environment files by itself.

    This is the question the gate's env-file layer answers when it appends a
    narrow filter to its tokens, so the tool and the gate cannot drift: a
    filter that names an environment file makes the gate ask, and only then
    may the search keep its environment hits - the user approved that shape.
    A filter that merely CAN reach one ("config/*", "*.local") does not name
    it, so those hits stay filtered.

    A directory prefix must not hide the name: "src/*.env" names environment
    files exactly as "*.env" does, so the basename is tested as well. A
    basename that is itself a wide wildcard ("config/*", "src/**") still
    only reaches one, and stays filtered.
    """
    if not glob_filter:
        return False
    normalized = normalize_path(glob_filter)
    if _sensitive_hit("", [normalized], SENSITIVE_ASK_GLOBS) is not None:
        return True
    base = normalized.rsplit("/", 1)[-1]
    if base == normalized or search_glob_is_broad(base):
        return False
    return _sensitive_hit("", [base], SENSITIVE_ASK_GLOBS) is not None


def sensitive_path_kind(path: str) -> str | None:
    """Classify one workspace-relative path as ``deny``, ``ask``, or None.

    Content search uses the same sensitive tables as the permission gate when
    deciding which concrete hits a broad query may return.
    """
    normalized = normalize_path(path)
    if _glob_hit(normalized, SENSITIVE_DENY_GLOBS) is not None:
        return "deny"
    if _glob_hit(normalized, SENSITIVE_ASK_GLOBS) is not None:
        return "ask"
    return None


def resolved_key_material_hit(resolved_path: str) -> str | None:
    """The key-material glob one RESOLVED workspace-relative path hits.

    The executor's last-word recheck: whatever the lexical layer allowed,
    a call whose filesystem-resolved target is private key material is
    refused. 8.3 short names and in-cage symlinks alias key files to
    innocent spellings the lexical globs can never see.
    """
    return _glob_hit(normalize_path(resolved_path), SENSITIVE_DENY_GLOBS)


def remember_entry_for(tool_name: str, args: Mapping) -> AllowEntry | None:
    """The exact-value allowance entry an "always allow" choice produces.

    Path tools (reads included - a sensitive ask is an approval flow)
    remember the path as given, the shell remembers the command text as
    given - never a guessed wildcard: widening a remembered scope is a
    deliberate human edit of the permissions file. A command tool with
    no command to pin (stopping a background task is identified by an
    opaque id) remembers a tool-wide entry instead: the choice was
    "always allow stopping tasks", which no finer key can express. Web
    tools follow the same exactness: web_search has no per-call key
    worth pinning (the query changes every time), so it remembers the
    whole tool, while web_fetch remembers the exact host it fetched -
    approving docs.python.org says nothing about the rest of the web,
    and subdomains stay unapproved until a human widens the entry.
    """
    if tool_name in PATH_TOOL_NAMES:
        path = path_argument(args)
        return AllowEntry(tool=tool_name, path=path, command=None) if path else None
    if tool_name in COMMAND_TOOL_NAMES:
        command = str(args.get("command") or "")
        if command:
            return AllowEntry(tool=tool_name, path=None, command=command)
        if tool_name == "task_stop":
            return AllowEntry(tool=tool_name, path=None, command=None)
        return None
    if tool_name == "web_search":
        return AllowEntry(tool=tool_name, path=None, command=None)
    if tool_name == "web_fetch":
        host = urlparse(str(args.get("url") or "")).hostname
        return AllowEntry(tool=tool_name, path=None, command=None, domain=host.lower()) if host else None
    return None


def _unlink_if_unchanged(lock_path: Path, observed_mtime: float) -> bool:
    """Unlink a stale lock only when its mtime still matches the read.

    Between reading a stale mtime and breaking the lock another writer
    may have broken it too and created a FRESH lock file; unlinking that
    one would break mutual exclusion for its live holder. The recheck
    refuses to unlink anything that was replaced after the read.
    """
    try:
        if lock_path.stat().st_mtime != observed_mtime:
            return False
        lock_path.unlink()
        return True
    except OSError:
        return False


@contextlib.contextmanager
def _exclusive_lock(lock_path: Path):
    """Best-effort cross-process mutual exclusion via an O_EXCL lock file.

    Two processes remembering allowances concurrently must not run their
    read-merge-write passes interleaved (the last snapshot would silently
    drop the other's entry). Creation with O_EXCL is atomic; a holder
    that crashed without cleanup leaves a stale lock, which is broken -
    mtime rechecked against the read - once older than the stale window.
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
                observed_mtime = lock_path.stat().st_mtime
                if time.time() - observed_mtime > LOCK_STALE_S:
                    if _unlink_if_unchanged(lock_path, observed_mtime):
                        continue
                    # The lock was replaced between read and break; the
                    # current holder is legitimate - fall through to wait.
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


def _checked_allow_item(item: object, file: Path) -> dict:
    """One allowance entry as the file's own dict shape, validated."""
    if not isinstance(item, dict):
        raise ValueError(f"permissions file {file}: every allow entry must be an object")
    entry_path = item.get("path")
    entry_command = item.get("command")
    entry_domain = item.get("domain")
    if entry_path is not None and not isinstance(entry_path, str):
        raise ValueError(f"permissions file {file}: entry 'path' must be a string")
    if entry_command is not None and not isinstance(entry_command, str):
        raise ValueError(f"permissions file {file}: entry 'command' must be a string")
    if entry_domain is not None and not isinstance(entry_domain, str):
        raise ValueError(f"permissions file {file}: entry 'domain' must be a string")
    if isinstance(entry_domain, str):
        # A hand-edited blank domain reads as absent: the delete path
        # normalizes the same way, so every stored entry stays reachable
        # by its four-part key.
        entry_domain = entry_domain.strip() or None
    entry: dict = {
        "tool": str(item.get("tool", "")),
        "path": entry_path,
        "command": entry_command,
    }
    if entry_domain is not None:
        # The key is optional: entries that pin no host keep the shape
        # every earlier file already has.
        entry["domain"] = entry_domain
    return entry


def _parse_rule(item: object, file: Path) -> RuleEntry:
    """One user rule, validated: known effect, at least one dimension."""
    if not isinstance(item, dict):
        raise ValueError(f"permissions file {file}: every rule must be an object")
    rule_id = item.get("id")
    if not isinstance(rule_id, str) or not rule_id.strip():
        raise ValueError(
            f"permissions file {file}: rule 'id' must be a non-empty string"
        )
    effect = item.get("effect")
    if effect not in RULE_EFFECTS:
        raise ValueError(
            f"permissions file {file}: rule {rule_id!r} 'effect' must be one of "
            f"{sorted(RULE_EFFECTS)}"
        )
    tool = item.get("tool", RULE_TOOL_ANY)
    if tool is None:
        tool = RULE_TOOL_ANY
    if not isinstance(tool, str) or not tool.strip():
        raise ValueError(
            f"permissions file {file}: rule {rule_id!r} 'tool' must be a tool name or '*'"
        )
    dimensions: dict[str, str | None] = {}
    for key in RULE_DIMENSIONS:
        value = item.get(key)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(
                f"permissions file {file}: rule {rule_id!r} {key!r} must be a non-empty string"
            )
        dimensions[key] = value if value is not None else None
    if all(value is None for value in dimensions.values()):
        raise ValueError(
            f"permissions file {file}: rule {rule_id!r} needs at least one of "
            f"{list(RULE_DIMENSIONS)}"
        )
    note = item.get("note")
    if note is not None and not isinstance(note, str):
        raise ValueError(f"permissions file {file}: rule {rule_id!r} 'note' must be a string")
    return RuleEntry(
        id=rule_id,
        effect=effect,
        tool=tool,
        note=note,
        **dimensions,
    )


def rule_to_dict(rule: RuleEntry) -> dict:
    """One rule in the file's own JSON shape."""
    return {
        "id": rule.id,
        "effect": rule.effect,
        "tool": rule.tool,
        "command_prefix": rule.command_prefix,
        "path_glob": rule.path_glob,
        "env_var": rule.env_var,
        "domain_glob": rule.domain_glob,
        "note": rule.note,
    }


def _load_document(file: Path) -> PermissionsDocument:
    """The permissions document: a missing file is the empty v2 document,
    a present-but-broken one raises.

    Version-1 files (allowances only) load with an empty rule table -
    unless they carry a non-empty ``rules`` key, which v1 cannot express
    and whose silent loss would quietly drop user denials; that file is
    refused outright. A ``rules`` key without a version reads as version
    2, so a rule that fails validation is a loud error instead of a
    silently ignored list.
    """
    if not file.is_file():
        return PermissionsDocument(PERMISSIONS_VERSION, [], [])
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"cannot read permissions file {file}: {e}") from None
    if not isinstance(data, dict) or not isinstance(data.get("allow", []), list):
        raise ValueError(f"permissions file {file} must hold an object with an 'allow' list")
    version = data.get("version")
    if version is None:
        version = PERMISSIONS_VERSION if "rules" in data else 1
    if version not in (1, PERMISSIONS_VERSION):
        raise ValueError(
            f"permissions file {file}: unsupported version {version!r} "
            f"(expected 1 or {PERMISSIONS_VERSION})"
        )
    if version == 1 and data.get("rules"):
        raise ValueError(
            f"permissions file {file}: version-1 files carry allowances only; the "
            f"non-empty 'rules' key would be silently dropped - declare version "
            f"{PERMISSIONS_VERSION}"
        )
    allow = [_checked_allow_item(item, file) for item in data.get("allow", [])]
    raw_rules = data.get("rules", []) if version == PERMISSIONS_VERSION else []
    if not isinstance(raw_rules, list):
        raise ValueError(f"permissions file {file}: 'rules' must be a list")
    rules = [_parse_rule(item, file) for item in raw_rules]
    return PermissionsDocument(version, allow, rules)


def load_document(path: Path | None = None) -> dict:
    """The permissions file as JSON-ready dicts, for the management API:
    schema version, remembered allowance entries, and user rules."""
    document = _load_document(path if path is not None else PERMISSIONS_FILE)
    return {
        "version": document.version,
        "allow": document.allow,
        "rules": [rule_to_dict(rule) for rule in document.rules],
    }


def _rewrite_locked(file: Path, transform: Callable[[dict], dict | None]) -> None:
    """Rewrite the permissions file under the exclusive lock, atomically.

    ``transform`` receives the current document (version, allow, rules -
    rules in their dict shape) and returns the document to persist, or
    None to leave the file untouched. The whole read-transform-write pass
    runs under the O_EXCL lock file so concurrent writers merge instead
    of overwriting each other; each writer uses its own temporary file
    and the final rename is atomic. A present-but-unparseable file is
    refused, never silently replaced: it is hand-edited configuration,
    and destroying it would quietly change what the agent may do.
    """
    with _exclusive_lock(file.with_name(file.name + ".lock")):
        document = _load_document(file)
        current = {
            "version": document.version,
            "allow": list(document.allow),
            "rules": [rule_to_dict(rule) for rule in document.rules],
        }
        result = transform(current)
        if result is None:
            return
        result["version"] = PERMISSIONS_VERSION
        file.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=file.name + ".", dir=str(file.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(result, ensure_ascii=False, indent=2))
            os.replace(tmp_name, file)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise


def _append_permissions_entry(entry: AllowEntry, file: Path) -> None:
    """Persist one allowance entry, creating or updating the file atomically."""

    def transform(document: dict) -> dict:
        candidate: dict = {
            "tool": entry.tool,
            "path": entry.path,
            "command": entry.command,
        }
        if entry.domain is not None:
            candidate["domain"] = entry.domain
        if candidate not in [
            dict(item) for item in document["allow"] if isinstance(item, dict)
        ]:
            document["allow"] = [*document["allow"], candidate]
        return document

    _rewrite_locked(file, transform)


def append_rule(rule: RuleEntry, file: Path | None = None) -> None:
    """Persist one user rule; a rule with the same id already on disk is
    refused rather than shadowed."""
    target = file if file is not None else PERMISSIONS_FILE

    def transform(document: dict) -> dict:
        if any(item["id"] == rule.id for item in document["rules"]):
            raise ValueError(f"rule {rule.id!r} already exists in permissions file {target}")
        document["rules"] = [*document["rules"], rule_to_dict(rule)]
        return document

    _rewrite_locked(target, transform)


def remove_rule(rule_id: str, file: Path | None = None) -> bool:
    """Drop one user rule by id; False (and no write) when absent."""
    target = file if file is not None else PERMISSIONS_FILE
    removed = False

    def transform(document: dict) -> dict | None:
        nonlocal removed
        remaining = [item for item in document["rules"] if item["id"] != rule_id]
        removed = len(remaining) != len(document["rules"])
        if not removed:
            return None
        document["rules"] = remaining
        return document

    _rewrite_locked(target, transform)
    return removed


def remove_allow_entry(
    tool: str,
    path: str | None = None,
    command: str | None = None,
    domain: str | None = None,
    file: Path | None = None,
) -> bool:
    """Drop remembered allowance entries equal to the (tool, path,
    command, domain) key; False (and no write) when none match.

    The quadruple is the natural key a remembered entry was created
    under, with omitted members reading as the null they were stored as.
    """
    target = file if file is not None else PERMISSIONS_FILE
    removed = False
    wanted = {
        "tool": tool,
        "path": path or None,
        "command": command or None,
        "domain": domain or None,
    }

    def transform(document: dict) -> dict | None:
        nonlocal removed
        remaining = [
            item
            for item in document["allow"]
            if {
                "tool": item["tool"],
                "path": item["path"],
                "command": item["command"],
                "domain": item.get("domain"),
            }
            != wanted
        ]
        removed = len(remaining) != len(document["allow"])
        if not removed:
            return None
        document["allow"] = remaining
        return document

    _rewrite_locked(target, transform)
    return removed


def _command_statements(command: str) -> list[list[str]]:
    """The normalized command as one token list per statement.

    ``;`` and ``|`` each end one statement and start another; a command
    allowance (prefix or wildcard) pinned to one shape must cover EVERY
    statement, or the tail statement would ride an approval meant for
    the head (``pytest -q; type .env`` is not "running the tests").
    """
    normalized = normalize_command(command)
    if not normalized:
        return []
    return [part.split() for part in re.split(r"[;|]", normalized) if part.strip()]


def _command_matches_prefix(command: str, prefix: str) -> bool:
    """Token-boundary prefix match on the normalized, case-folded forms:
    ``py`` is not a prefix of ``python -V`` - the first token must equal,
    not merely start with, its counterpart. Every statement the command
    carries must match the prefix on its own tokens."""
    prefix_tokens = [token.lower() for token in normalize_command(prefix).split()]
    statements = _command_statements(command)
    return bool(prefix_tokens) and bool(statements) and all(
        tokens[: len(prefix_tokens)] == prefix_tokens for tokens in statements
    )


def _path_matches_glob(path: str, pattern: str) -> bool:
    """A path-glob rule match: the normalized path against the normalized
    pattern, with full ``PurePath`` glob semantics (``**`` crosses
    directories)."""
    target = normalize_path(path)
    return bool(target) and PurePath(target).full_match(normalize_path(pattern))


def _command_references_env(command: str, name: str) -> bool:
    """Whether the command references one environment variable, in any of
    the spellings the shells accept: ``$env:NAME`` and ``$NAME`` plus the
    brace form, or ``%NAME%``."""
    escaped = re.escape(name)
    pattern = rf"(?:\$env:|\$){escaped}\b|\$\{{{escaped}\}}|%{escaped}%"
    return re.search(pattern, command, re.IGNORECASE) is not None


def _domain_matches(url: str, pattern: str) -> bool:
    """A domain-glob rule match: the call's url host against the pattern
    (case-insensitive, fnmatch - so ``*.python.org`` covers its subdomains
    while ``python.org`` alone does not)."""
    host = urlparse(url).hostname or ""
    return bool(host) and fnmatch.fnmatch(host.lower(), pattern.lower())


class PermissionPolicy:
    """The rule table plus mode that turns tool calls into verdicts."""

    def __init__(
        self,
        mode: PermissionMode = "default",
        allow_entries: list[AllowEntry] | None = None,
        rules: list[RuleEntry] | None = None,
        source_path: Path | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown permission mode {mode!r}; expected one of {sorted(MODES)}")
        self.mode = mode
        self.allow_entries: list[AllowEntry] = allow_entries or []
        self.rules: list[RuleEntry] = rules or []
        # Where "always allow" choices persist: the file the allowances
        # were loaded from, so a policy pointed at a custom file keeps a
        # single store instead of splitting across two.
        self.source_path: Path = source_path if source_path is not None else PERMISSIONS_FILE

    @classmethod
    def from_file(
        cls, mode: PermissionMode = "default", path: Path | None = None
    ) -> PermissionPolicy:
        """Load the remembered allowances and user rules; a missing file
        is empty lists.

        A present-but-broken file raises: the file is hand-edited
        configuration, and silently ignoring it would quietly change what
        the agent may do.
        """
        file = path or PERMISSIONS_FILE
        document = _load_document(file)
        entries = [
            AllowEntry(
                tool=item["tool"],
                path=item["path"],
                command=item["command"],
                domain=item.get("domain"),
            )
            for item in document.allow
        ]
        return cls(
            mode=mode,
            allow_entries=entries,
            rules=list(document.rules),
            source_path=file,
        )

    def _remembered(self, tool_name: str, args: Mapping) -> AllowEntry | None:
        """The first remembered entry that covers this call, if any."""
        for entry in self.allow_entries:
            if entry.tool != tool_name:
                continue
            if entry.path is not None:
                target = path_argument(args)
                # ``..`` components are not matched: glob semantics would
                # let "src/**" cover "src/../anywhere", widening a
                # remembered scope to the whole workspace. The check runs
                # on the raw target - folding first would hide the escape.
                if ".." not in PurePath(target).parts and PurePath(
                    normalize_path(target)
                ).full_match(normalize_path(entry.path)):
                    return entry
            elif entry.command is not None:
                statements = _command_statements(str(args.get("command", "")))
                normalized_entry = normalize_command(entry.command)
                entry_tokens = normalized_entry.split()
                # Keep the established command-name shorthand (``pytest*``),
                # but never interpret wildcards in arguments as a broader
                # approval: approving ``Remove-Item *.log`` must not approve
                # removing every .log file, nor ``type a?c`` reading ``abc``.
                literal_arguments = any(
                    any(char in token for char in "*?[") for token in entry_tokens[1:]
                )
                if statements and all(
                    (
                        " ".join(tokens).casefold() == normalized_entry.casefold()
                        if literal_arguments
                        else fnmatch.fnmatch(" ".join(tokens), normalized_entry)
                    )
                    for tokens in statements
                ):
                    return entry
            elif entry.domain is not None:
                # Exact host, no glob: a remembered approval of one host
                # must not silently cover its subdomains. The wider form
                # exists as a user rule's domain_glob, written by hand.
                host = urlparse(str(args.get("url", ""))).hostname or ""
                if host and host.lower() == entry.domain.lower():
                    return entry
            else:
                return entry  # a tool-wide entry: no finer key to match
        return None

    def _matching_rule(self, tool_name: str, args: Mapping) -> RuleEntry | None:
        """The first user rule (file order) that covers this call, if any.

        A rule covers a call when its tool matches and every dimension it
        carries matches; a dimension the call has nothing for (a path
        rule against a command tool) never matches.
        """
        command = str(args.get("command", "")) if tool_name in COMMAND_TOOL_NAMES else ""
        path = path_argument(args)
        raw_url = args.get("url")
        url = raw_url if isinstance(raw_url, str) else ""
        for rule in self.rules:
            if rule.tool != RULE_TOOL_ANY and rule.tool != tool_name:
                continue
            if rule.command_prefix is not None and not (
                command and _command_matches_prefix(command, rule.command_prefix)
            ):
                continue
            if rule.path_glob is not None and not (
                path and _path_matches_glob(path, rule.path_glob)
            ):
                continue
            if rule.env_var is not None and not (
                command and _command_references_env(command, rule.env_var)
            ):
                continue
            if rule.domain_glob is not None and not (
                url and _domain_matches(url, rule.domain_glob)
            ):
                continue
            return rule
        return None

    def remember(self, entry: AllowEntry) -> None:
        """Make one allowance permanent: effective immediately in this
        run and persisted to the permissions file for every later one."""
        if entry not in self.allow_entries:
            self.allow_entries.append(entry)
        _append_permissions_entry(entry, self.source_path)

    def decide(
        self, tool_name: str, args: Mapping, resolved_path: str = ""
    ) -> PermissionVerdict:
        """Decide one proposed tool call; pure, no state changes.

        ``resolved_path`` is the caller's optional filesystem-resolved
        workspace-relative form of the call's path argument (symlinks,
        junctions, and 8.3 short names unfolded). Both the key-material
        deny layer and the env-file ask layer match it alongside the
        lexical form, so an alias spelling cannot slip a sensitive file
        past rules that were written for the plain names.
        """
        if tool_name not in KNOWN_TOOL_NAMES:
            return PermissionVerdict(
                "deny",
                "unknown-tool",
                f"refused: {tool_name!r} is not a registered tool",
            )
        command = str(args.get("command", "")) if tool_name in COMMAND_TOOL_NAMES else ""
        normalized_command = normalize_command(command) if command else ""
        tokens = normalized_command.split()
        search_glob = args.get("glob") if tool_name == "search_text" else None
        narrow_glob = (
            search_glob
            if isinstance(search_glob, str)
            and search_glob
            and not search_glob_is_broad(search_glob)
            else None
        )
        if narrow_glob is not None:
            # A broad include filter names no sensitive file by itself. The
            # search tool filters its actual sensitive hits instead of this
            # representative match turning "*" / "**" into a blanket denial.
            tokens.append(narrow_glob)
        if tool_name in COMMAND_TOOL_NAMES:
            hit = _danger_hit(normalized_command)
            if hit is not None:
                rule_id, why = hit
                return PermissionVerdict(
                    "deny",
                    f"danger:{rule_id}",
                    f"refused: {why} is on the dangerous-command list and is denied in every mode",
                )
            obfuscated = _obfuscated_hit(normalized_command)
            if obfuscated is not None:
                rule_id, why = obfuscated
                return PermissionVerdict(
                    "ask",
                    f"obfuscated:{rule_id}",
                    f"approval required in every permission mode (yolo included): "
                    f"this command uses {why}; approve it explicitly",
                )
        raw_path = path_argument(args)
        path = normalize_path(raw_path) if raw_path else ""
        resolved = normalize_path(resolved_path) if resolved_path else ""
        key_hit = _sensitive_hit(path, tokens, SENSITIVE_DENY_GLOBS)
        key_hit_resolved = (
            None
            if key_hit is not None or not resolved
            else _glob_hit(resolved, SENSITIVE_DENY_GLOBS)
        )
        if key_hit is not None or key_hit_resolved is not None:
            matched = key_hit if key_hit is not None else key_hit_resolved
            rule_id = (
                SENSITIVE_DENY_RULE_ID if key_hit is not None
                else f"{SENSITIVE_DENY_RULE_ID}:resolved"
            )
            return PermissionVerdict(
                "deny",
                rule_id,
                f"refused: this call touches private key material (matches {matched!r}"
                + (f" after resolving to {resolved!r}" if key_hit is None else "")
                + f"); {rule_id} is denied in every mode",
            )
        rule = self._matching_rule(tool_name, args)
        if rule is not None:
            reason = (
                f"user rule {rule.id!r} ({rule.effect})"
                + (f": {rule.note}" if rule.note else "")
            )
            if rule.effect == "allow":
                return PermissionVerdict(
                    "allow", f"rule:{rule.id}", f"allowed by {reason} in the permissions file"
                )
            if rule.effect == "deny":
                return PermissionVerdict(
                    "deny", f"rule:{rule.id}", f"refused by {reason} in the permissions file"
                )
            return PermissionVerdict(
                "ask",
                f"rule:{rule.id}",
                f"{reason} in the permissions file requires approval for this call",
            )
        remembered = self._remembered(tool_name, args)
        if remembered is not None:
            return PermissionVerdict(
                "allow",
                "remembered",
                "always allowed by the permissions file",
            )
        env_hit = _sensitive_hit(path, tokens, SENSITIVE_ASK_GLOBS)
        if (
            env_hit is None
            and narrow_glob is not None
            and search_glob_names_env_file(narrow_glob)
        ):
            # The search keeps environment hits only for a filter this
            # predicate accepts, so the gate must ask for exactly that shape:
            # a directory prefix must not hide the name from either side.
            env_hit = normalize_path(narrow_glob)
        env_hit_resolved = (
            None
            if env_hit is not None or not resolved
            else _glob_hit(resolved, SENSITIVE_ASK_GLOBS)
        )
        if env_hit is not None or env_hit_resolved is not None:
            matched = env_hit if env_hit is not None else env_hit_resolved
            return PermissionVerdict(
                "ask",
                SENSITIVE_ENV_RULE_ID,
                f"approval required in every permission mode (yolo included): this call "
                f"touches an environment-variable file (matches {matched!r}"
                + (f" after resolving to {resolved!r}" if env_hit is None else "")
                + f", {SENSITIVE_ENV_RULE_ID}); approve it, or make the decision durable "
                f"with an always-allow entry or a user rule",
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
        if tool_name in SUBAGENT_TOOL_NAMES:
            return PermissionVerdict(
                "allow",
                "subagent-tools",
                "subagent dispatch is always allowed: the subagents it spawns "
                "are read-only by construction",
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
        if tool_name in WEB_TOOL_NAMES:
            if self.mode == "yolo":
                return PermissionVerdict(
                    "allow", "mode:yolo", "web tools are allowed under the yolo permission mode"
                )
            return PermissionVerdict(
                "ask",
                f"mode:{self.mode}",
                "web tools need approval in this permission mode (interactive "
                "approval, --permission-mode yolo, or an always-allow entry in "
                "the permissions file)",
            )
        return PermissionVerdict(
            "deny",
            "unknown-tool",
            f"refused: {tool_name!r} is not a registered tool",
        )
