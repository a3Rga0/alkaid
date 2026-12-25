"""Terminal task tools: background start, list, output, stop, port probes.

The five tools are the model-facing surface of one
:class:`~alkaid.runtime.tasks.TerminalTaskManager`, bound to a workspace
in a closure: the workspace is the working directory every task starts
in and the visibility scope of every query - a task id of another
workspace is indistinguishable from an unknown id. Starting and stopping
processes are real side effects, so those two tools travel the ordinary
permission and intent-journal path; listing, reading buffered output, and
probing loopback ports are observation.

Every tool returns in seconds: starting registers a process and returns
its id at once, reading returns an increment past a byte cursor, and the
whole truth about a task (is it alive, what did it print) is always
re-derived by the query - never remembered from the call that started
it.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from alkaid.runtime.tasks import (
    MAX_PROBE_PORTS,
    MAX_TASK_OUTPUT_CHARS,
    ManagerClosedError,
    SpawnUnavailableError,
    TaskNotRunningError,
    TaskUnknownError,
    TerminalTaskManager,
)
from alkaid.tools._cage import tool_error

TERMINAL_TASK_TOOL_NAMES = frozenset(
    {"task_start", "task_list", "task_output", "task_stop", "check_ports"}
)
"""Tools this module contributes to the agent toolset."""


def annotate_replayed_start(content: str) -> str:
    """Mark one persisted task_start envelope as a crash-replay reuse.

    A recovered run that re-executes a recorded task_start call gets the
    stored envelope verbatim; the envelope's ``status`` says ``running``
    because that is what was true when it was recorded, which would have
    the model believe the task is live right now. Stamping
    ``"replayed": true`` (and a note) keeps the honesty rule: the content
    is history, not a live observation. Non-envelope or unparseable
    content passes through unchanged - annotation must never invent a
    result.
    """
    try:
        payload = json.loads(content)
    except (TypeError, ValueError):
        return content
    if not isinstance(payload, dict) or "task_id" not in payload:
        return content
    payload["replayed"] = True
    payload.setdefault(
        "note",
        "recorded result replayed after a crash; the status above was true "
        "when it was recorded - re-derive the current state with task_list "
        "or task_output",
    )
    return json.dumps(payload, ensure_ascii=False)


class _TaskStartArgs(BaseModel):
    command: str = Field(
        description=(
            "the PowerShell command to run in the background, with the "
            "workspace as working directory; it keeps running after this call"
        )
    )
    name: str | None = Field(
        default=None,
        description="optional short label shown in the task list",
    )


class _TaskOutputArgs(BaseModel):
    task_id: str = Field(description="the task whose output to read")
    stream: Literal["stdout", "stderr", "combined"] = Field(
        default="combined",
        description="which view to read; the cursor is scoped to this choice",
    )
    after: int = Field(
        default=0,
        ge=0,
        description=(
            "absolute byte cursor returned by an earlier read of the same "
            "stream; only bytes past it come back (0 reads from the start)"
        ),
    )
    max_chars: int = Field(
        default=MAX_TASK_OUTPUT_CHARS,
        ge=1,
        le=MAX_TASK_OUTPUT_CHARS,
        description="character cap on the returned text; the newest survive",
    )


class _TaskStopArgs(BaseModel):
    task_id: str = Field(description="the running task to stop")


class _TaskListArgs(BaseModel):
    """The listing takes no arguments (workspace scope rides the closure)."""


class _CheckPortsArgs(BaseModel):
    ports: list[int] = Field(
        min_length=1,
        max_length=MAX_PROBE_PORTS,
        description="port numbers to probe on 127.0.0.1",
    )


def make_terminal_task_tools(
    manager: TerminalTaskManager,
    workspace_path: str | Path,
    *,
    record_workspace: str | Path | None = None,
    started_by: tuple[str, str] | None = None,
) -> list[StructuredTool]:
    """Build the terminal task tools bound to one manager and workspace.

    The manager is shared infrastructure (one per process); the workspace
    root is captured here and never appears in a model-visible schema -
    the same discipline the filesystem tools follow. ``record_workspace``
    keys the task ROWS to a directory other than the working directory
    the tasks get: an isolated run starts its tasks with the worktree as
    cwd but rows keyed to the base workspace, so the panels and sweeps
    that key on the base see them. None keys rows to the workspace root
    itself, exactly as before the parameter existed. ``started_by`` is
    the ``(run_id, thread_id)`` pair stamped onto every task these tools
    start, so a task that outlives its run stays attributable to the
    thread that spawned it even after in-memory origin tables are gone.
    """
    root = Path(workspace_path).resolve()
    record_root = (
        Path(record_workspace).resolve()
        if record_workspace is not None
        else root
    )
    scope = os.path.normcase(str(record_root))

    def _scoped(task_id: str) -> None:
        """Refuse ids that are unknown or belong to another workspace."""
        record = manager.snapshot(task_id)
        if record is None or record.workspace != scope:
            raise tool_error("TASK_NOT_FOUND", f"no task {task_id!r} in this workspace")

    async def task_start(command: str, name: str | None = None) -> str:
        try:
            record = await manager.start(
                root,
                command,
                name=name,
                record_workspace=record_root,
                started_by_run=started_by[0] if started_by is not None else None,
                started_by_thread=started_by[1] if started_by is not None else None,
            )
        except ValueError as e:
            raise tool_error("INVALID_ARGUMENT", str(e)) from None
        except (SpawnUnavailableError, ManagerClosedError) as e:
            raise tool_error("SPAWN_ERROR", str(e)) from None
        except OSError as e:
            raise tool_error(
                "SPAWN_ERROR", f"cannot start the background shell: {e.strerror or e}"
            ) from None
        return json.dumps(
            {
                "task_id": record.task_id,
                "name": record.name,
                "command": record.command,
                "pid": record.pid,
                "status": record.status,
                "started_at": record.started_at,
            },
            ensure_ascii=False,
        )

    async def task_list() -> str:
        now = time.time()
        tasks = [
            {
                "task_id": record.task_id,
                "name": record.name,
                "command": record.command,
                "status": record.status,
                "pid": record.pid,
                "exit_code": record.exit_code,
                "started_at": record.started_at,
                "duration_s": round((record.ended_at or now) - record.started_at, 3),
            }
            for record in manager.list_tasks(record_root)
        ]
        return json.dumps({"tasks": tasks}, ensure_ascii=False)

    async def task_output(
        task_id: str,
        stream: str = "combined",
        after: int = 0,
        max_chars: int = MAX_TASK_OUTPUT_CHARS,
    ) -> str:
        try:
            _scoped(task_id)
            payload = manager.read_output(
                task_id, stream=stream, after=after, max_chars=max_chars
            )
        except ValueError as e:
            raise tool_error("INVALID_ARGUMENT", str(e)) from None
        except ManagerClosedError as e:
            raise tool_error("TASK_NOT_FOUND", str(e)) from None
        except TaskUnknownError:
            raise tool_error("TASK_NOT_FOUND", f"no task {task_id!r}") from None
        return json.dumps(payload, ensure_ascii=False)

    async def task_stop(task_id: str) -> str:
        try:
            _scoped(task_id)
            payload = await manager.stop(task_id)
        except TaskUnknownError:
            raise tool_error("TASK_NOT_FOUND", f"no task {task_id!r}") from None
        except ManagerClosedError as e:
            # The manager is gone (server shutdown): the task cannot be
            # reached through it anymore, disclosed as a structured
            # refusal rather than a raw closed-store failure.
            raise tool_error("TASK_NOT_FOUND", str(e)) from None
        except TaskNotRunningError as e:
            raise tool_error(
                "TASK_NOT_RUNNING",
                f"task {task_id!r} is not running (status: {e.status}); "
                "only a running task can be stopped",
            ) from None
        return json.dumps(payload, ensure_ascii=False)

    async def check_ports(ports: list[int]) -> str:
        try:
            results = await manager.check_ports(ports)
        except ValueError as e:
            raise tool_error("INVALID_ARGUMENT", str(e)) from None
        return json.dumps({"results": results}, ensure_ascii=False)

    start_tool = StructuredTool(
        name="task_start",
        description=(
            "Start one command as a background terminal task and return at "
            "once: dev servers, watch loops, long test runs. The command "
            "runs under PowerShell with the workspace as working directory "
            "and keeps running after this call; read it with task_output, "
            "end it with task_stop. Returns a JSON object: {task_id, name, "
            "command, pid, status, started_at} - plus \"replayed\": true "
            "when this is a recorded result replayed after a crash, in "
            "which case the status describes the past, not the present - "
            "or {\"error\": {\"code\", \"message\"}}. A task_id is valid "
            "across the workspace's conversations."
        ),
        args_schema=_TaskStartArgs,
        coroutine=task_start,
        handle_tool_error=True,
    )
    list_tool = StructuredTool(
        name="task_list",
        description=(
            "List this workspace's background terminal tasks with live "
            "status (running, exited with exit code, stopped, orphaned), "
            "re-derived from the processes on every call. Returns a JSON "
            "object: {tasks: [{task_id, name, command, status, pid, "
            "exit_code, started_at, duration_s}]} or {\"error\": {\"code\", "
            "\"message\"}}."
        ),
        coroutine=task_list,
        args_schema=_TaskListArgs,
        handle_tool_error=True,
    )
    output_tool = StructuredTool(
        name="task_output",
        description=(
            "Read one task's captured output incrementally. Pass the "
            "next_cursor from an earlier read as after (same stream choice) "
            "to get only the bytes since then; discarded_bytes counts output "
            "the bounded log has already dropped. Returns a JSON object: "
            "{task_id, status, output, next_cursor, discarded_bytes, "
            "encoding_note, truncated_chars, note} or {\"error\": {\"code\", "
            "\"message\"}}."
        ),
        args_schema=_TaskOutputArgs,
        coroutine=task_output,
        handle_tool_error=True,
    )
    stop_tool = StructuredTool(
        name="task_stop",
        description=(
            "Stop one running background task by killing its whole process "
            "tree. Already-finished or unknown tasks come back as TASK_NOT_"
            "RUNNING / TASK_NOT_FOUND errors - never a pretend success. "
            "Returns a JSON object: {task_id, status, exit_code, note} or "
            "{\"error\": {\"code\", \"message\"}}."
        ),
        args_schema=_TaskStopArgs,
        coroutine=task_stop,
        handle_tool_error=True,
    )
    ports_tool = StructuredTool(
        name="check_ports",
        description=(
            "Probe ports on 127.0.0.1 and report whether something is "
            "listening - the host is fixed, the model cannot aim the probe "
            "elsewhere. Returns a JSON object: {results: [{port, "
            "listening}]} or {\"error\": {\"code\", \"message\"}}."
        ),
        args_schema=_CheckPortsArgs,
        coroutine=check_ports,
        handle_tool_error=True,
    )
    return [start_tool, list_tool, output_tool, stop_tool, ports_tool]
