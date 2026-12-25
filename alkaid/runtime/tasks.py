"""Background terminal tasks: spawn, buffered output, stop, port probes.

A terminal task is one PowerShell process started on behalf of a workspace
and left running past the tool call that created it - a dev server, a
watch loop, a long test. :class:`TerminalTaskManager` owns the whole
in-process lifecycle: it spawns through the same three-layer encoding
contract the foreground shell tool uses (forced UTF-8 child environment,
PowerShell UTF-8 preamble, deterministic local decode), pumps stdout and
stderr into bounded per-view byte logs addressed by absolute cursors,
mirrors every state transition into the persistent ``terminal_tasks``
table, and kills whole process trees on stop. Every operation returns in
seconds; nothing waits for the child, and liveness is re-derived from the
processes and buffers on every query rather than from any remembered
claim.

Honesty rules that hold throughout:

- Statuses come from observation. A row says ``running`` only while the
  manager's own supervision task has not observed the process end; the
  first terminal status recorded is the one that stands, forever.
- Output loss is disclosed, never hidden: bytes dropped by a bounded
  buffer are counted in ``discarded_bytes``, an increment sliced at a
  cursor that predates the drop says so, truncation names what it cut,
  and a capture abandoned past its grace (a descendant holding the pipe)
  is flagged instead of blocking forever.
- Orphaned rows (running rows from a process that died) disclose their
  pid but can never be stopped through this manager: a reused pid on
  this platform would make a blind kill unsafe, so cleanup of true
  orphans is a human decision.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import os
import sys
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from alkaid.runtime.storage import (
    TASK_STATUS_EXITED,
    TASK_STATUS_RUNNING,
    TASK_STATUS_STOPPED,
    TerminalTaskRecord,
    TerminalTaskStore,
)
from alkaid.runlog import ev
from alkaid.tools.shell import (
    CAPTURE_GRACE_S,
    MAX_COMMAND_CHARS,
    SHELL_ARGS,
    SHELL_PATH,
    UTF8_PREAMBLE,
    decode_output,
    kill_tree,
    utf8_child_env,
)

log = logging.getLogger("alkaid.runtime.tasks")

STREAM_BUFFER_BYTES = 256 * 1024
"""Per-view byte budget (stdout, stderr, and the combined view each).
Past it the older half of the log is dropped and counted."""

TAIL_SNAPSHOT_BYTES = 16 * 1024
"""Bytes of each stream persisted as a decoded snapshot at exit."""

READ_CHUNK_BYTES = 64 * 1024
"""Read size of the pump loop; a chunk lands whole in every view."""

PORT_PROBE_TIMEOUT_S = 0.5
"""Per-port connect budget for loopback probes."""

MAX_PROBE_PORTS = 32
"""Ports one probe call may ask about; bounds the call's worst case."""

MAX_TASK_OUTPUT_CHARS = 20_000
"""Character cap on one output read; the newest characters survive."""

MAX_NAME_CHARS = 200
"""Label cap for the optional human-facing task name."""

PORT_HOST = "127.0.0.1"
"""The only host port probes may touch; the caller cannot aim it."""


class TerminalTaskError(Exception):
    """Base class of the manager's refusals."""


class TaskUnknownError(TerminalTaskError):
    """No task exists under the requested id."""


class TaskNotRunningError(TerminalTaskError):
    """The task exists but is not running, so it cannot be stopped."""

    def __init__(self, task_id: str, status: str) -> None:
        super().__init__(f"task {task_id!r} is not running (status: {status})")
        self.task_id = task_id
        self.status = status


class SpawnUnavailableError(RuntimeError):
    """The running event loop cannot host subprocesses at all."""


class ManagerClosedError(TerminalTaskError):
    """The manager was closed; starting or stopping tasks is refused.

    Shutdown closes the store connection, so a call that slips in past
    :meth:`TerminalTaskManager.aclose` must be refused with this error -
    never allowed to touch the dead connection and surface some raw
    driver failure as an unstructured tool error.
    """


@dataclass
class _StreamLog:
    """Bounded byte log addressed by an absolute write cursor.

    Appends are counted by a monotonically growing cursor even after the
    head is dropped, so a consumer holding an earlier ``next_cursor``
    asks for "everything since then" and learns from ``discarded`` how
    much of that past is no longer retrievable. When the log outgrows its
    budget the older half is dropped at once (amortized trimming, keeping
    the retained region contiguous).
    """

    capacity: int = STREAM_BUFFER_BYTES
    _data: bytearray = field(default_factory=bytearray, repr=False)
    _write_cursor: int = field(default=0, repr=False)
    _discarded: int = field(default=0, repr=False)

    def append(self, chunk: bytes) -> None:
        if not chunk:
            return
        self._data.extend(chunk)
        self._write_cursor += len(chunk)
        if len(self._data) > self.capacity:
            drop = len(self._data) - self.capacity // 2
            del self._data[:drop]
            self._discarded += drop

    def read_after(self, after: int) -> tuple[bytes, int, int]:
        """(bytes appended past ``after``, current cursor, discarded total).

        A cursor older than the retained region is clamped to it: the
        caller compares ``after`` against the returned ``discarded`` to
        learn the slice starts later than asked.
        """
        start = min(max(after, self._discarded), self._write_cursor)
        offset = start - self._discarded
        return bytes(self._data[offset:]), self._write_cursor, self._discarded

    def tail(self, max_bytes: int) -> bytes:
        """The newest at most ``max_bytes`` bytes, for exit snapshots."""
        return bytes(self._data[-max_bytes:])


def _decode_increment(data: bytes) -> tuple[str, int, str | None, bool]:
    """Decode one byte-cursor increment without consuming partial UTF-8.

    Returns text, the number of bytes safe to consume, an encoding note,
    and whether an incomplete trailing code point was held for the next
    read. Other encodings and malformed interior bytes keep the existing
    deterministic full-slice decoding behavior.
    """
    try:
        data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        if exc.end == len(data) and "unexpected end of data" in exc.reason:
            text, note = decode_output(data[:exc.start])
            return text, exc.start, note, True
    text, note = decode_output(data)
    return text, len(data), note, False


@dataclass
class _LiveTask:
    """The in-process half of one task: process handles and byte logs."""

    task_id: str
    workspace: str
    name: str | None
    command: str
    pid: int
    started_at: float
    started_by_run: str | None
    started_by_thread: str | None
    proc: asyncio.subprocess.Process
    stdout: _StreamLog = field(default_factory=_StreamLog, repr=False)
    stderr: _StreamLog = field(default_factory=_StreamLog, repr=False)
    combined: _StreamLog = field(default_factory=_StreamLog, repr=False)
    status: str = TASK_STATUS_RUNNING
    exit_code: int | None = None
    ended_at: float | None = None
    stopping: bool = False
    stop_reason: str | None = None
    capture_abandoned: bool = False
    stdout_task: asyncio.Task | None = field(default=None, repr=False)
    stderr_task: asyncio.Task | None = field(default=None, repr=False)
    reaper: asyncio.Task | None = field(default=None, repr=False)

    def log_for(self, stream: str) -> _StreamLog:
        if stream == "stdout":
            return self.stdout
        if stream == "stderr":
            return self.stderr
        return self.combined

    def record(self) -> TerminalTaskRecord:
        """The persisted shape of this task's current state."""
        return TerminalTaskRecord(
            task_id=self.task_id,
            workspace=self.workspace,
            name=self.name,
            command=self.command,
            pid=self.pid,
            status=self.status,
            exit_code=self.exit_code,
            started_at=self.started_at,
            ended_at=self.ended_at,
            stdout_tail=None,
            stderr_tail=None,
            started_by_run=self.started_by_run,
            started_by_thread=self.started_by_thread,
            stop_reason=self.stop_reason,
        )


class TerminalTaskManager:
    """Owns every background terminal task of one process.

    Construct it inside the event loop that will run the tools (subprocess
    support on this platform needs the proactor loop; when the running
    loop cannot host subprocesses, starts fail with a structured
    spawn-unavailable error instead of crashing the run). One manager
    holds one store connection and is the store's single writer.
    """

    def __init__(self, store: TerminalTaskStore | None = None) -> None:
        self._store = store if store is not None else TerminalTaskStore(None)
        self._tasks: dict[str, _LiveTask] = {}
        self._exit_callbacks: list[Callable[[TerminalTaskRecord], Any]] = []
        self._closed = False

    # -- lifecycle ---------------------------------------------------------

    def on_exit(self, callback: Callable[[TerminalTaskRecord], Any]) -> None:
        """Register a callback fired once per task when its process ends.

        The callback receives the terminal record (status ``exited`` or
        ``stopped``, exit code, timing, provenance); it may be a plain
        function or a coroutine function. Callback failures are logged
        and never break the bookkeeping around them.
        """
        self._exit_callbacks.append(callback)

    async def start(
        self,
        workspace: str | Path,
        command: str,
        *,
        name: str | None = None,
        record_workspace: str | Path | None = None,
        started_by_run: str | None = None,
        started_by_thread: str | None = None,
    ) -> TerminalTaskRecord:
        """Spawn one PowerShell task and return its running record at once.

        The child gets the workspace as working directory, the shared
        UTF-8 child environment, and a null stdin (nothing will ever feed
        it); its pipes feed the per-task byte logs. ``record_workspace``
        keys the row to a directory other than the working directory: an
        isolated run starts tasks with the worktree as cwd but the base
        workspace as the record key, so the REST task endpoints and the
        project-removal sweep - which key on the base workspace - still
        see, stop, and clear them. None keys the row to the working
        directory, exactly as before the parameter existed. Raises
        ValueError for malformed commands, SpawnUnavailableError when
        the event loop cannot host subprocesses, and OSError when the
        shell itself cannot start.
        """
        if not command or not command.strip():
            raise ValueError("command must not be empty")
        if "\x00" in command:
            raise ValueError("command contains a NUL byte")
        if len(command) > MAX_COMMAND_CHARS:
            raise ValueError(
                f"command is {len(command)} chars, above the {MAX_COMMAND_CHARS}-char ceiling"
            )
        if self._closed:
            raise ManagerClosedError(
                "the terminal task manager is closed (server shutdown); "
                "no background task can start now"
            )
        label = name.strip() if name is not None else None
        if label == "":
            label = None
        if label is not None and len(label) > MAX_NAME_CHARS:
            raise ValueError(f"name is {len(label)} chars, above the {MAX_NAME_CHARS}-char ceiling")

        loop = asyncio.get_running_loop()
        if sys.platform == "win32" and not isinstance(loop, asyncio.ProactorEventLoop):
            raise SpawnUnavailableError(
                "subprocesses need the Proactor event loop on this platform; "
                "the running loop cannot host background tasks"
            )
        workspace_key = os.path.normcase(
            str(record_workspace if record_workspace is not None else workspace)
        )
        try:
            proc = await asyncio.create_subprocess_exec(
                SHELL_PATH,
                *SHELL_ARGS,
                "-Command",
                UTF8_PREAMBLE + command,
                cwd=str(workspace),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=utf8_child_env(),
            )
        except NotImplementedError as e:
            raise SpawnUnavailableError(f"the running event loop cannot host subprocesses: {e}") from None

        task_id = uuid.uuid4().hex
        live = _LiveTask(
            task_id=task_id,
            workspace=workspace_key,
            name=label,
            command=command,
            pid=proc.pid,
            started_at=time.time(),
            started_by_run=started_by_run,
            started_by_thread=started_by_thread,
            proc=proc,
        )
        self._tasks[task_id] = live
        # The running row lands before any watcher exists, so a process
        # that dies instantly is finalized against a row that exists.
        # Should registration itself fail, the child must not outlive its
        # missing bookkeeping: the tree dies here and the start fails.
        try:
            self._store.insert(live.record())
        except BaseException:
            self._tasks.pop(task_id, None)
            with contextlib.suppress(Exception):
                await kill_tree(proc.pid)
            raise
        # The child is always started with both pipes.
        assert proc.stdout is not None
        assert proc.stderr is not None
        live.stdout_task = asyncio.create_task(
            self._pump(proc.stdout, live.stdout, live.combined),
            name=f"alkaid-task-{task_id[:8]}-stdout",
        )
        live.stderr_task = asyncio.create_task(
            self._pump(proc.stderr, live.stderr, live.combined),
            name=f"alkaid-task-{task_id[:8]}-stderr",
        )
        live.reaper = asyncio.create_task(
            self._supervise(live), name=f"alkaid-task-{task_id[:8]}-reap"
        )
        ev(log, "task.started", task_id=task_id, pid=proc.pid, workspace=workspace_key)
        return live.record()

    async def stop(self, task_id: str, *, reason: str = "requested") -> dict:
        """Kill one running task's whole process tree and finalize it.

        Returns the terminal envelope (status, exit code, note). Stopping
        a task this process does not own - unknown, already terminal, or
        orphaned by a dead predecessor - is an honest refusal, never a
        pretend success; the kill itself is ``taskkill /T /F``, with a
        bounded grace for the pumps to drain what already reached the
        pipes.
        """
        if self._closed:
            raise ManagerClosedError(
                "the terminal task manager is closed (server shutdown); "
                "tasks can no longer be stopped through it"
            )
        live = self._tasks.get(task_id)
        if live is None:
            record = self._store.get(task_id)
            if record is None:
                raise TaskUnknownError(f"no task {task_id!r}")
            raise TaskNotRunningError(task_id, record.status)
        if live.status != TASK_STATUS_RUNNING:
            raise TaskNotRunningError(task_id, live.status)
        live.stop_reason = reason
        live.stopping = True
        await kill_tree(live.pid)
        finalized = True
        if live.reaper is not None:
            try:
                await asyncio.wait_for(
                    asyncio.shield(live.reaper), timeout=CAPTURE_GRACE_S + 2.0
                )
            except asyncio.TimeoutError:
                finalized = False
        note = f"process tree killed ({reason})"
        if not finalized:
            note += (
                "; finalization still in progress past the grace window - "
                "the row may report running until the pipes close"
            )
        if live.capture_abandoned:
            note += "; output capture abandoned: a survivor of the tree kill holds the pipe"
        envelope = {
            "task_id": task_id,
            "status": live.status,
            "exit_code": live.exit_code,
            "note": note,
        }
        ev(log, "task.stopped", task_id=task_id, reason=reason, finalized=finalized)
        return envelope

    def reap_orphaned(self) -> int:
        """Mark every persisted running row orphaned (startup sweep).

        At startup no task can be genuinely live, so every running row
        belongs to a process whose driver died; the pids stay recorded
        for manual cleanup, and the ids can never be stopped through this
        manager.
        """
        moved = self._store.mark_running_orphaned()
        if moved:
            ev(log, "task.reaped_orphans", count=moved)
        return moved

    def clear_workspace(self, workspace: str | Path) -> int:
        """Forget every task of one workspace; returns how many went.

        The project-removal path: the caller guarantees nothing in the
        workspace is running (terminal rows only remain), so dropping the
        in-memory views alongside the persisted rows leaves nothing
        behind for a workspace recreated at the same path.
        """
        key = os.path.normcase(str(workspace))
        for task_id, live in list(self._tasks.items()):
            if live.workspace == key:
                self._tasks.pop(task_id, None)
        return self._store.remove_for_workspace(key)

    async def shutdown_all(self) -> int:
        """Stop every live running task (server shutdown); count them."""
        stopped = 0
        for live in list(self._tasks.values()):
            if live.status != TASK_STATUS_RUNNING:
                continue
            try:
                await self.stop(live.task_id, reason="server shutdown")
                stopped += 1
            except TerminalTaskError:
                continue
        return stopped

    async def aclose(self) -> None:
        """Stop everything still running and close the store.

        Closed is one-way: starts and stops past this point fail with a
        structured :class:`ManagerClosedError` instead of reaching into a
        connection that no longer exists.
        """
        await self.shutdown_all()
        self._closed = True
        self._store.close()

    # -- queries -----------------------------------------------------------

    def snapshot(self, task_id: str) -> TerminalTaskRecord | None:
        """One task's current record, live state first, or None."""
        live = self._tasks.get(task_id)
        if live is not None:
            return live.record()
        if self._closed:
            raise ManagerClosedError(
                "the terminal task manager is closed; task records are unavailable"
            )
        return self._store.get(task_id)

    def list_tasks(self, workspace: str | Path) -> list[TerminalTaskRecord]:
        """Every task of one workspace, oldest first, liveness re-derived.

        Live tasks report from the process-side state (the store row and
        the live view agree because the manager itself writes both), and
        rows only in the store - tasks of previous processes - report as
        recorded.
        """
        if self._closed:
            raise ManagerClosedError(
                "the terminal task manager is closed; task records are unavailable"
            )
        key = os.path.normcase(str(workspace))
        merged: dict[str, TerminalTaskRecord] = {
            row.task_id: row for row in self._store.list_for_workspace(key)
        }
        for task_id, live in self._tasks.items():
            if live.workspace == key:
                merged[task_id] = live.record()
        return sorted(merged.values(), key=lambda r: (r.started_at, r.task_id))

    def read_output(
        self,
        task_id: str,
        *,
        stream: str = "combined",
        after: int = 0,
        max_chars: int = MAX_TASK_OUTPUT_CHARS,
    ) -> dict:
        """Read one task's output increment past a byte cursor.

        Returns task_id, status, output, next_cursor, discarded_bytes,
        encoding_note, truncated_chars, and note. The cursor is scoped to
        the chosen view (stdout, stderr, or the combined interleave):
        pass the returned next_cursor back with the same stream. For a
        task this process no longer owns, the output is the persisted
        terminal snapshot and the note says so - there is no live pipe to
        read.
        """
        if stream not in ("stdout", "stderr", "combined"):
            raise ValueError("stream must be one of stdout, stderr, combined")
        if after < 0:
            raise ValueError(f"after must be >= 0, got {after}")
        if not 1 <= max_chars <= MAX_TASK_OUTPUT_CHARS:
            raise ValueError(f"max_chars must be between 1 and {MAX_TASK_OUTPUT_CHARS}")
        if self._closed:
            raise ManagerClosedError(
                "the terminal task manager is closed; output is unavailable"
            )

        live = self._tasks.get(task_id)
        if live is not None:
            byte_log = live.log_for(stream)
            data, cursor, discarded = byte_log.read_after(after)
            text, consumed, encoding_note, held_partial = _decode_increment(data)
            cursor -= len(data) - consumed
            notes: list[str] = []
            if held_partial:
                notes.append(
                    "incomplete trailing UTF-8 bytes held for the next read; "
                    "next_cursor stops before them"
                )
            if after < discarded:
                notes.append(
                    f"{discarded - after} bytes asked for were already dropped "
                    "by the bounded output log; the slice starts at the oldest "
                    "retained byte"
                )
            if live.capture_abandoned:
                notes.append(
                    "output capture was abandoned after the process ended: a "
                    "survivor of the kill still holds the pipe, so later output "
                    "is unknown"
                )
            payload = self._capped(text, max_chars)
            return {
                "task_id": task_id,
                "status": live.status,
                "output": payload["output"],
                "next_cursor": cursor,
                "discarded_bytes": discarded,
                "encoding_note": encoding_note,
                "truncated_chars": payload["truncated_chars"],
                "note": "; ".join(notes) or None,
            }

        record = self._store.get(task_id)
        if record is None:
            raise TaskUnknownError(f"no task {task_id!r}")
        if stream == "stdout":
            text = record.stdout_tail or ""
        elif stream == "stderr":
            text = record.stderr_tail or ""
        else:
            parts = [part for part in (record.stdout_tail, record.stderr_tail) if part]
            text = "\n".join(parts)
        payload_note = (
            "process no longer owned by this manager; showing the persisted "
            "terminal snapshot (combined joins the two stream tails, "
            "interleaving lost)"
            if stream == "combined"
            else "process no longer owned by this manager; showing the persisted terminal snapshot"
        )
        # The snapshot is served with the same byte-cursor semantics the
        # live view used: a consumer holding an earlier cursor gets only the
        # snapshot's bytes past it. A cursor beyond the snapshot (the live
        # log was longer than the retained tail) reads as fully consumed,
        # and the returned cursor legitimately moves backward - consumers
        # treat a non-advancing cursor as "nothing new".
        data = text.encode("utf-8")
        next_cursor = len(data)
        if after >= len(data):
            output, truncated = "", 0
        else:
            increment, consumed, _encoding_note, held_partial = _decode_increment(data[after:])
            # Keep the cursor before an incomplete code point so the next
            # read can decode it once its remaining bytes are available.
            capped = self._capped(increment, max_chars)
            output, truncated = capped["output"], capped["truncated_chars"]
            if truncated == 0:
                next_cursor = after + consumed
            if held_partial:
                payload_note += (
                    "; incomplete trailing UTF-8 bytes held for the next read; "
                    "next_cursor stops before them"
                )
        return {
            "task_id": task_id,
            "status": record.status,
            "output": output,
            "next_cursor": next_cursor,
            "discarded_bytes": 0,
            "encoding_note": None,
            "truncated_chars": truncated,
            "note": payload_note,
        }

    async def check_ports(self, ports: Iterable[int]) -> list[dict]:
        """Probe loopback ports; every result is {port, listening}.

        The host is pinned to 127.0.0.1 and each connect gets a short
        budget, so the probe can only ever answer "is something listening
        here on this machine". Port values outside 1-65535 (or more than
        the cap at once) are rejected as invalid.
        """
        values = list(ports)
        if not 1 <= len(values) <= MAX_PROBE_PORTS:
            raise ValueError(f"probe between 1 and {MAX_PROBE_PORTS} ports at once")
        for port in values:
            if isinstance(port, bool) or not isinstance(port, int):
                raise ValueError(f"port numbers must be integers, got {port!r}")
            if not 1 <= port <= 65535:
                raise ValueError(f"port numbers must be between 1 and 65535, got {port}")
        return [
            {"port": port, "listening": await self._probe_port(port)}
            for port in values
        ]

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _capped(text: str, max_chars: int) -> dict:
        """Cap decoded text at max_chars keeping the newest characters."""
        if len(text) <= max_chars:
            return {"output": text, "truncated_chars": 0}
        return {"output": text[-max_chars:], "truncated_chars": len(text) - max_chars}

    async def _probe_port(self, port: int) -> bool:
        try:
            _reader, writer = await asyncio.wait_for(
                asyncio.open_connection(PORT_HOST, port), timeout=PORT_PROBE_TIMEOUT_S
            )
        except (OSError, asyncio.TimeoutError):
            return False
        writer.close()
        with contextlib.suppress(OSError, asyncio.TimeoutError):
            await asyncio.wait_for(writer.wait_closed(), timeout=PORT_PROBE_TIMEOUT_S)
        return True

    async def _pump(
        self, reader: asyncio.StreamReader, *targets: _StreamLog
    ) -> None:
        """Move bytes from one pipe into every interested log until EOF."""
        while True:
            chunk = await reader.read(READ_CHUNK_BYTES)
            if not chunk:
                return
            for byte_log in targets:
                byte_log.append(chunk)

    async def _supervise(self, live: _LiveTask) -> None:
        """Watch one task's process and finalize its record when it ends.

        After the process exits, the pumps get a short grace to drain what
        already reached the pipes; a survivor of a tree kill can hold a
        pipe open forever, so past the grace the stragglers are cancelled
        and the capture is flagged abandoned instead of awaited. The first
        terminal status recorded wins: natural exit marks ``exited``, a
        stop in flight marks ``stopped``.
        """
        await live.proc.wait()
        stragglers = {
            task
            for task in (live.stdout_task, live.stderr_task)
            if task is not None and not task.done()
        }
        if stragglers:
            _done, still = await asyncio.wait(stragglers, timeout=CAPTURE_GRACE_S)
            if still:
                for task in still:
                    task.cancel()
                await asyncio.gather(*still, return_exceptions=True)
                live.capture_abandoned = True
        live.status = TASK_STATUS_STOPPED if live.stopping else TASK_STATUS_EXITED
        live.exit_code = live.proc.returncode
        live.ended_at = time.time()
        stdout_tail, _ = decode_output(live.stdout.tail(TAIL_SNAPSHOT_BYTES))
        stderr_tail, _ = decode_output(live.stderr.tail(TAIL_SNAPSHOT_BYTES))
        self._store.finish(
            live.task_id,
            status=live.status,
            exit_code=live.exit_code,
            stdout_tail=stdout_tail,
            stderr_tail=stderr_tail,
        )
        ev(
            log,
            "task.exited",
            task_id=live.task_id,
            status=live.status,
            exit_code=live.exit_code,
        )
        await self._notify_exit(live)
        # The live view has nothing left to supervise: the process handle
        # and the byte logs would otherwise pin memory (and the process
        # object) for the process's whole life. Reads still answer from
        # the persisted terminal snapshot the finish above wrote.
        self._tasks.pop(live.task_id, None)

    async def _notify_exit(self, live: _LiveTask) -> None:
        record = live.record()
        for callback in list(self._exit_callbacks):
            try:
                result = callback(record)
                if inspect.isawaitable(result):
                    await result
            except Exception as e:  # noqa: BLE001 - one bad bridge never breaks bookkeeping
                ev(log, "task.exit_callback_error", task_id=live.task_id, error=repr(e))
