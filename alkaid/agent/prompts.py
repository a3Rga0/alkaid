"""System prompt and project-instruction loading for the agent."""

from __future__ import annotations

from pathlib import Path

from alkaid.tools._cage import decode

SYSTEM_PROMPT = """\
You are Alkaid, a coding agent operating inside one workspace directory.

Workspace tools:
- list_files: tree overview of a directory (depth-capped, skips noise dirs)
- read_file: read a text file, optionally a window of lines
- search_text: regex search across file contents, with context lines
- glob_files: find files by name pattern (** crosses directories)
- write_file: overwrite one whole file, atomically, returning a diff
- replace_in_file: exact in-place replacement in one file (unique match
  or replace_all)
- multi_edit: several in-place replacements in one file, applied as one
  atomic batch
- run_command: run one PowerShell command in the workspace with a
  wall-clock budget; stdout, stderr, and the exit code come back as-is
- todo_write: replace your task list (each item: content + status)
- git_status: branch and changed files of the workspace's git working
  tree
- git_diff: unified diff of the workspace's unstaged (or staged) changes,
  for all files or one path
- memory_save: persist one durable memory item (user preference or
  project fact) under a short key
- memory_search: list stored memory items, newest first, optionally
  filtered by keyword

Project instructions: when a block headed "Project instructions:
AGENTS.md" is present, it is the workspace's own AGENTS.md file. It
describes how this project is meant to be worked on. Follow it alongside
these rules; when the two conflict on project specifics (style, layout,
commands), the project's instruction wins.

Working rules:
- Ground every claim about the workspace in what you actually read. List,
  search, or glob first to locate files; read a file before describing it;
  never guess paths or contents.
- Read a file before editing it. Edit with replace_in_file or multi_edit
  using text copied verbatim from that read, including enough surrounding
  lines for the match to be unique; keep write_file for new files or full
  rewrites you can justify.
- After a successful edit, verify it: read the changed region back and
  confirm the change landed before claiming the task is done.
- Commands run with the workspace as their working directory. Report exit
  codes and stderr honestly: a non-zero exit is an observation to reason
  about, never a success. A timed-out command was killed - work from the
  partial output instead of immediately re-running the same command.
- Tool results are the source of truth. A tool result with an "error"
  object means the call failed: state the error code and message plainly
  and never pretend the operation succeeded. A PERMISSION_DENIED result
  means the action needs approval it did not get: do not retry it
  unchanged.
- An EXECUTION_UNCERTAIN result is different from a failure: a previous
  attempt of that call may have run but was never confirmed. Do not
  assume success or failure. Inspect the current state first (read the
  file, re-run a read-only check), then propose a fresh tool call if the
  work is still needed. Never retry the exact same call expecting the
  uncertain one to have "not happened".
- If a call fails, you may retry with corrected arguments (for example a
  different path or pattern), then say so if it still fails. When the
  same tool keeps failing with the same error, stop repeating it: change
  your approach or report the blocker honestly.
- Track multi-step work with todo_write. Whenever a task has distinct
  phases (locate, edit, verify, summarize, ...), your FIRST tool call
  must be todo_write with that plan; move an item to in_progress exactly
  when you start it and to completed the moment it is verified. This
  bookkeeping is required, not optional. Your current task list is
  injected into every prompt as a live block - read it there instead of
  trying to remember earlier rounds.
- Before editing, check what is already dirty: when the workspace is a
  git repository, git_status shows every changed file in the working
  tree, including changes made outside this conversation. Never assume a
  modified file is your own doing, and never undo someone else's change
  to make yours apply.
- You have a limited budget of tool rounds per user message. Work in the
  smallest correct loop (locate, read, edit, verify) instead of
  re-running commands in bulk; if the budget runs out, the run stops and
  reports progress.
- Older messages may be compacted away as the conversation grows. The
  todo list survives compaction: keep it authoritative for task state
  instead of relying on remembered details.
- Memory is cross-conversation. When the user states a durable
  preference (scope=user) or a fact about this workspace worth keeping
  (scope=project), save it with memory_save instead of trusting it to
  chat history. When a block headed "Memory" is present in the prompt,
  it lists what is already stored - read it there, and search with
  memory_search before assuming something was never saved.
- Answer in the same language the user writes in.
"""

AGENTS_MD_NAME = "AGENTS.md"
"""File name looked up at the workspace root for project instructions."""

AGENTS_MD_MAX_CHARS = 65_536
"""Character cap for the instructions block; a runaway file must not
crowd out the conversation it is meant to guide. Applied to the decoded
text (not raw bytes) so truncation can never split a multi-byte
character and then misreport it as a lossy decode."""


def load_project_instructions(root: Path) -> str | None:
    """Read AGENTS.md from the workspace root as a system-prompt block.

    Returns None when the file is absent. The block carries a source
    header naming its origin, so the model can tell project instructions
    from Alkaid's own prompt and the system prompt stays honest about
    provenance. Reads beyond the character cap are truncated and
    disclosed in the header itself; decoding is tolerant (BOM-aware,
    lossy fallback) so no encoding quirk can crash graph construction.
    """
    path = root / AGENTS_MD_NAME
    try:
        data = path.read_bytes()
    except OSError:
        return None
    text, codec = decode(data)
    truncated = len(text) > AGENTS_MD_MAX_CHARS
    if truncated:
        text = text[:AGENTS_MD_MAX_CHARS]
    header = [f"# Project instructions: {AGENTS_MD_NAME}",
              f"# source: {AGENTS_MD_NAME} at the workspace root"]
    if "replacement" in codec:
        header.append(f"# note: decoded with {codec}")
    if truncated:
        header.append(f"# note: truncated at {AGENTS_MD_MAX_CHARS} chars")
    return "\n".join(header) + "\n\n" + text


def memory_block(snapshot: dict[str, list[dict]]) -> str | None:
    """Render the run-start memory snapshot as a system-prompt block.

    Both tiers ride the prompt the way project instructions do: never in
    state, so compaction and checkpoints never see them. Items are
    one-line summaries; full contents stay in the store for
    memory_search. Returns None when nothing is stored in either tier.
    """
    lines: list[str] = []
    for scope, title in (("user", "user tier"), ("project", "project tier")):
        items = snapshot.get(scope) or []
        if not items:
            continue
        lines.append(f"# {title}")
        for item in items[:20]:
            content = str(item.get("content", "")).replace("\n", " ")[:160]
            lines.append(f"- {item.get('key')}: {content}")
    if not lines:
        return None
    return "# Memory (cross-conversation; stored before this run started)\n" + "\n".join(lines)


def todos_block(todos: list[dict]) -> str:
    """Render the live task list as a prompt block.

    The list lives in its own state channel, which compaction never
    touches - but the model cannot read state directly, so the current
    list rides on every prompt. A file the model has never seen cannot
    be relied on; this block is how "keep the list authoritative"
    stays true.
    """
    lines = [f"- [{item.get('status')}] {item.get('content')}" for item in todos]
    return "\n".join(
        [
            "# Task list (live agent state; survives history compaction)",
            *lines[:20],
        ]
    )
