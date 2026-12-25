"""Shell execution tool: run one command in the workspace, honestly reported.

The command runs under PowerShell with the workspace as its working
directory; stdout and stderr are captured separately and reported as-is:
a non-zero exit code is an observation in the envelope, not a tool
failure, and nothing may ever be reported as successful when it was not.

Output encoding is handled in three layers, each covering what the others
cannot:

- The child environment forces ``PYTHONUTF8=1`` (and
  ``PYTHONIOENCODING=utf-8``, plus ``PYTHONUNBUFFERED=1``): Python
  subprocesses otherwise encode piped output with the machine locale,
  which on this platform is not UTF-8, and block-buffer their pipes - so
  output printed but not yet flushed would die with a killed process
  instead of reaching the capture.
- A PowerShell preamble sets ``$OutputEncoding`` and
  ``[Console]::OutputEncoding`` to UTF-8, covering BOTH directions of
  PowerShell's own text handling: strings PowerShell writes to the pipe,
  and strings PowerShell pipes into a native command's stdin (which
  PowerShell otherwise transcodes as ASCII, turning non-ASCII input into
  question marks). Bytes written by native child processes pass through
  unchanged. The console's input encoding is deliberately left alone: it
  cannot be set under redirected stdin.
- Whatever still arrives in another encoding is decoded on this side:
  strict UTF-8 first (a leading BOM accepted and dropped), strict GBK
  second for programs that emit locale-encoded bytes regardless, and for
  bytes valid in neither a lossy decode with fewer replacement characters
  wins. Every non-UTF-8 choice is disclosed via the envelope's
  encoding_note.

Timeouts kill the whole process tree (``taskkill /T /F``): a command that
spawns children must not leave them running. A descendant orphaned by an
already-exited parent can survive that walk, and because children inherit
the pipe handles, a survivor can keep the pipe from ever reaching EOF -
so the post-kill capture runs under a second, short deadline and is
abandoned (with a disclosed note) rather than blocking the call forever.
Either way, the output captured on a timeout is whatever had already
reached the pipe - buffered-but-unflushed output dies with the process,
and the envelope says so rather than pretending the capture is complete.

Errors follow the shared wire format:

    {"error": {"code": "SPAWN_ERROR", "message": "..."}}

INVALID_ARGUMENT rejects malformed commands and out-of-range timeouts,
SPAWN_ERROR reports a shell that could not be started (missing binary or
an unusable working directory), and IO_ERROR covers output collection
failures.

The tool reaches the model only through the agent graph's permission
gate: a command can touch anything, so the gate - not tool absence -
disciplines it, and every proposed command needs a verdict before it may
run. Unit tests call the module-level body directly, without the gate.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from langchain_core.tools import StructuredTool

from alkaid.runtime.process_env import sanitized_child_env
from alkaid.tools._cage import tool_error

SHELL_PATH = "powershell.exe"
"""Windows PowerShell (5.1): ships with the OS, so behavior does not vary
by which machines have newer shells installed."""

SHELL_ARGS = ("-NoProfile", "-NonInteractive")
"""PowerShell behavioral flags: no profile scripts (determinism) and no
interactive prompts (a command that would prompt fails instead of hanging
the run). The command text is passed as a separate -Command argument."""

UTF8_PREAMBLE = (
    "$OutputEncoding=[Console]::OutputEncoding="
    "New-Object System.Text.UTF8Encoding($false); "
)
"""Prepended to every command so BOTH of PowerShell's own text directions
are UTF-8: strings PowerShell writes to the pipe, and strings it pipes
into a native command's stdin (each has an independent encoding, and the
stdin direction defaults to ASCII)."""

DEFAULT_TIMEOUT_S = 120
"""Wall-clock budget when the model does not pass timeout_s."""

MAX_TIMEOUT_S = 600
"""Upper bound for the timeout_s argument itself."""

MAX_COMMAND_CHARS = 8000
"""Upper bound for the command text itself (it travels as one argv
element; PowerShell's own limit is 32767 characters)."""

CAPTURE_GRACE_S = 5.0
"""Second deadline for collecting output after a timeout kill. A process
that survived the tree kill can hold the pipe open forever; past this
grace the capture is abandoned and disclosed instead of blocking."""

MAX_OUTPUT_CHARS = 20_000
"""Per-stream (stdout and stderr each) character cap in the envelope."""

OUTPUT_HEAD_RATIO = 0.6
"""Share of the cap kept from the head when truncating; the rest keeps
the tail, and a marker between them states how much was cut."""

SHELL_TOOL_NAME = "run_command"
"""Name of the one tool this module builds."""


def utf8_child_env() -> dict[str, str]:
    """A copy of this process's environment forcing UTF-8 Python pipes.

    Credential-shaped parent variables are removed first; the server may
    hold provider keys that an arbitrary child command must not inherit.
    ``PYTHONUTF8``/``PYTHONIOENCODING`` then make Python subprocesses encode
    piped output as UTF-8 regardless of the machine locale (which on this
    platform is not UTF-8), and ``PYTHONUNBUFFERED`` stops block buffering
    so partial output survives a killed process. Harmless to anything that
    is not Python. Every PowerShell subprocess this toolset spawns,
    foreground or background, inherits this environment.
    """
    env = sanitized_child_env()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def decode_output(data: bytes) -> tuple[str, str | None]:
    """Decode captured command output deterministically, preferring UTF-8.

    Strict UTF-8 first (the contract the environment injection and the
    PowerShell preamble establish; a leading BOM is accepted and dropped),
    strict GBK second for programs that emit locale-encoded bytes
    regardless - both attempts run on the FULL byte stream, so GBK text
    whose first bytes coincide with the UTF-8 BOM decodes intact. When
    neither decodes cleanly, the lossy variant with fewer replacement
    characters wins. Returns (text, note) where note discloses every
    non-clean-UTF-8 choice.
    """
    try:
        return data.decode("utf-8-sig").lstrip("\ufeff"), None
    except UnicodeDecodeError:
        pass
    try:
        return data.decode("gbk"), "decoded as GBK (not valid UTF-8)"
    except UnicodeDecodeError:
        pass
    utf8_lossy = data.decode("utf-8", errors="replace")
    gbk_lossy = data.decode("gbk", errors="replace")
    utf8_replacements = utf8_lossy.count("�")
    gbk_replacements = gbk_lossy.count("�")
    if utf8_replacements <= gbk_replacements:
        return utf8_lossy, (
            f"not valid UTF-8 or GBK; lossy UTF-8 decode with {utf8_replacements} "
            "replacement characters"
        )
    return gbk_lossy, (
        f"not valid UTF-8 or GBK; lossy GBK decode with {gbk_replacements} "
        "replacement characters"
    )


def _truncate_middle(text: str) -> tuple[str, bool]:
    """Cap text at MAX_OUTPUT_CHARS, keeping head and tail.

    The middle is cut and a marker naming the omitted character count is
    inserted at the cut, so the model sees the start and the end of long
    output (where errors usually are) and knows exactly what is missing.
    """
    if len(text) <= MAX_OUTPUT_CHARS:
        return text, False
    head = int(MAX_OUTPUT_CHARS * OUTPUT_HEAD_RATIO)
    tail = MAX_OUTPUT_CHARS - head
    omitted = len(text) - head - tail
    marker = f"\n… [{omitted} chars truncated] …\n"
    return text[:head] + marker + text[len(text) - tail :], True


async def kill_tree(pid: int) -> None:
    """Kill a process and everything it spawned, best-effort.

    ``taskkill /T /F`` walks the spawn tree and terminates it hard; any
    failure here stays silent because the caller falls back to killing
    the shell itself and the story worth reporting is the timeout, not
    the kill.
    """
    try:
        kill = await asyncio.create_subprocess_exec(
            "taskkill",
            "/T",
            "/F",
            "/PID",
            str(pid),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            env=sanitized_child_env(),
        )
        await kill.wait()
    except OSError:
        pass


async def _run_command(root: Path, command: str, timeout_s: int | None) -> tuple[str, dict]:
    """Run one command under the workspace root and build its envelope."""
    if not command or not command.strip():
        raise tool_error("INVALID_ARGUMENT", "command must not be empty")
    if "\x00" in command:
        raise tool_error("INVALID_ARGUMENT", "command contains a NUL byte")
    if len(command) > MAX_COMMAND_CHARS:
        raise tool_error(
            "INVALID_ARGUMENT",
            f"command is {len(command)} chars, above the {MAX_COMMAND_CHARS}-char ceiling",
        )
    effective_timeout = DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s
    if not 1 <= effective_timeout <= MAX_TIMEOUT_S:
        raise tool_error(
            "INVALID_ARGUMENT",
            f"timeout_s must be between 1 and {MAX_TIMEOUT_S}, got {effective_timeout}",
        )

    # Layer 1: force Python children onto UTF-8 pipes regardless of the
    # machine locale, and unbuffered so partial output survives a timeout
    # kill; harmless to anything that is not Python.
    env = utf8_child_env()

    try:
        proc = await asyncio.create_subprocess_exec(
            SHELL_PATH,
            *SHELL_ARGS,
            "-Command",
            UTF8_PREAMBLE + command,
            cwd=str(root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
    except OSError as e:
        raise tool_error("SPAWN_ERROR", f"cannot start {SHELL_PATH}: {e.strerror or e}") from None

    # The communicate() future must survive the timeout: cancelling and
    # re-calling it loses everything already read. Waiting on the task
    # with a timeout leaves it running; after the kill the pipes close,
    # and awaiting the SAME task delivers whatever had reached the pipe.
    comm = asyncio.ensure_future(proc.communicate())
    started = time.monotonic()
    try:
        done, _pending = await asyncio.wait({comm}, timeout=effective_timeout)
        timed_out = comm not in done
        capture_abandoned = False
        if timed_out:
            await kill_tree(proc.pid)
            if not comm.done():
                # The tree kill could not reap the shell (unusual); kill the
                # shell itself so the pipes close and the capture below ends.
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            # A descendant orphaned by an exited parent survives the tree
            # walk and keeps the pipe write end open, so the pipes may never
            # reach EOF. The budget must still hold: past a short grace our
            # end of the pipes is closed - which also completes the capture
            # task with whatever was already read - and the capture is marked
            # abandoned rather than awaited forever.
            done, _pending = await asyncio.wait({comm}, timeout=CAPTURE_GRACE_S)
            if comm not in done:
                # Process._transport is not public API; the guarded getattr
                # keeps the cleanup best-effort rather than load-bearing.
                transport = getattr(proc, "_transport", None)
                if transport is not None:
                    transport.close()
                done, _pending = await asyncio.wait({comm}, timeout=1.0)
                if comm not in done:
                    comm.cancel()
                capture_abandoned = True
    except asyncio.CancelledError:
        # The run was cancelled while the command executed (during the
        # initial wait or the post-timeout capture grace): reap the whole
        # tree so no orphan keeps running (or holds the pipes) after the
        # driving task is gone, then let the cancellation continue on its
        # way. The kill is itself protected: a second cancellation must
        # not skip it.
        try:
            await kill_tree(proc.pid)
        except asyncio.CancelledError:
            try:
                await kill_tree(proc.pid)
            except BaseException:
                pass
        except BaseException:
            pass
        comm.cancel()
        raise
    try:
        out_bytes, err_bytes = comm.result()
    except asyncio.CancelledError:
        raise
    except OSError as e:
        if capture_abandoned:
            out_bytes, err_bytes = b"", b""
        else:
            raise tool_error("IO_ERROR", f"cannot collect command output: {e.strerror or e}") from None
    duration_s = time.monotonic() - started

    stdout_text, stdout_note = decode_output(out_bytes)
    stderr_text, stderr_note = decode_output(err_bytes)
    decode_notes: list[str] = []
    if stdout_note:
        decode_notes.append(f"stdout {stdout_note}")
    if stderr_note:
        decode_notes.append(f"stderr {stderr_note}")
    notes: list[str] = []
    if timed_out:
        notes.append(
            f"timed out after {effective_timeout}s and the process tree was killed; "
            "stdout/stderr hold whatever had reached the pipe - output still buffered "
            "by the command died with it"
        )
    if capture_abandoned:
        notes.append(
            f"output capture abandoned after a further {CAPTURE_GRACE_S}s grace: a process "
            "that survived the tree kill still holds the pipe, so what it wrote after the "
            "kill is unknown"
        )
    stdout, stdout_truncated = _truncate_middle(stdout_text)
    stderr, stderr_truncated = _truncate_middle(stderr_text)

    return (
        _envelope(
            {
                "command": command,
                "shell": " ".join((SHELL_PATH, *SHELL_ARGS)),  # behavioral flags only
                "exit_code": None if timed_out else proc.returncode,
                "timed_out": timed_out,
                "duration_s": round(duration_s, 3),
                "timeout_s": effective_timeout,
                "stdout": stdout,
                "stdout_truncated": stdout_truncated,
                "stderr": stderr,
                "stderr_truncated": stderr_truncated,
                "encoding_note": "; ".join(decode_notes) or None,
                "note": "; ".join(notes) or None,
            }
        )
    )


def _envelope(payload: dict) -> tuple[str, dict]:
    """Package an envelope as the (content, artifact) pair the tool returns."""
    return json.dumps(payload, ensure_ascii=False), payload


def make_run_command_tool(root: str | Path) -> StructuredTool:
    """Build the run_command tool bound to a workspace root.

    Both invocation paths are wired: the coroutine is what an async graph
    will call; the sync bridge runs it through asyncio.run for callers
    without an event loop. The schema and docstring are shared.
    """
    root_path = Path(root).resolve()

    def run_command(command: str, timeout_s: int | None = None) -> tuple[str, dict]:
        """Run one shell command in the workspace and report it honestly.

        Returns a JSON object: command, shell, exit_code (null when the
        command timed out), timed_out, duration_s, timeout_s, stdout,
        stdout_truncated, stderr, stderr_truncated, encoding_note, note.
        stdout and stderr are captured separately. A non-zero exit code
        is an observation, not a failure: state it plainly, read stderr
        for the reason, and never claim a command succeeded when it did
        not. On timeout the whole process tree is killed and the output
        shown is whatever had reached the pipe. Failures to even start
        come back as {"error": {"code": ..., "message": ...}} - report
        them honestly.

        Args:
            command: The PowerShell command to run, with the workspace as
                working directory. Prefer writing results to files or
                stdout over relying on interactive behavior; prompts
                fail immediately instead of waiting.
            timeout_s: Wall-clock budget in seconds. Defaults to 120;
                values above 600 are rejected. On expiry the process
                tree is killed.
        """
        return asyncio.run(_run_command(root_path, command, timeout_s))

    async def run_command_async(
        command: str, timeout_s: int | None = None
    ) -> tuple[str, dict]:
        """Async path over the same executor; the sync bridge and this
        coroutine share one schema and docstring."""
        return await _run_command(root_path, command, timeout_s)

    return StructuredTool.from_function(
        func=run_command,
        coroutine=run_command_async,
        name=SHELL_TOOL_NAME,
        handle_tool_error=True,
        parse_docstring=True,
        error_on_invalid_docstring=True,
        response_format="content_and_artifact",
    )
