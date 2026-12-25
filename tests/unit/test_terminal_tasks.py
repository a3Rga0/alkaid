"""Unit tests for background terminal tasks (store, manager, cursors, ports).

The invariants under test: terminal store rows are written once and never
rewritten, task visibility is scoped per workspace case-insensitively, a
start returns in seconds while the command keeps running, output reads
are incremental past an absolute cursor, stops kill the whole process
tree and finalize honestly (real exit codes as observations), and port
probes touch the loopback only with validated ports.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import time
from pathlib import Path

import pytest

from alkaid.runtime.storage import TerminalTaskRecord, TerminalTaskStore
from alkaid.runtime.tasks import (
    ManagerClosedError,
    TaskNotRunningError,
    TaskUnknownError,
    TerminalTaskManager,
)
from alkaid.tools.tasks import make_terminal_task_tools

pytestmark = pytest.mark.skipif(os.name != "nt", reason="terminal tasks target PowerShell")


def _record(task_id: str, workspace: str, **overrides: object) -> TerminalTaskRecord:
    base: dict[str, object] = {
        "task_id": task_id,
        "workspace": workspace,
        "name": "demo",
        "command": "ping -n 30 127.0.0.1",
        "pid": 4242,
        "status": "running",
        "exit_code": None,
        "started_at": 1000.0,
        "ended_at": None,
        "stdout_tail": None,
        "stderr_tail": None,
        "started_by_run": None,
        "started_by_thread": None,
    }
    base.update(overrides)
    return TerminalTaskRecord(**base)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# the persistent store
# ---------------------------------------------------------------------------


def test_store_lifecycle_scoping_and_terminal_immutability(tmp_path: Path):
    db = tmp_path / "tasks.db"
    ws = os.path.normcase("E:/Demo/Project")
    other = os.path.normcase("E:/Other")
    store = TerminalTaskStore(db)
    try:
        store.insert(_record("aaa", ws))
        # the same directory spelled differently is the same workspace
        store.insert(_record("bbb", os.path.normcase("e:\\demo\\project")))
        store.insert(_record("ccc", other))
        assert [r.task_id for r in store.list_for_workspace(ws)] == ["aaa", "bbb"]
        assert [r.task_id for r in store.list_for_workspace(other)] == ["ccc"]

        # the terminal transition lands once, with the snapshot tails
        assert (
            store.finish(
                "aaa", status="exited", exit_code=0, stdout_tail="done", stderr_tail=""
            )
            is True
        )
        row = store.get("aaa")
        assert (row.status, row.exit_code, row.stdout_tail) == ("exited", 0, "done")
        assert row.ended_at is not None
        # ...and is then immutable: a racing second opinion changes nothing
        assert (
            store.finish(
                "aaa", status="stopped", exit_code=1, stdout_tail="x", stderr_tail="y"
            )
            is False
        )
        assert store.get("aaa").status == "exited"
        with pytest.raises(ValueError, match="terminal task status"):
            store.finish("bbb", status="running", exit_code=0, stdout_tail="", stderr_tail="")

        # the orphan sweep flips only still-running rows
        assert store.mark_running_orphaned() == 2
        assert store.get("bbb").status == "orphaned"
        assert store.get("ccc").status == "orphaned"
        assert store.get("aaa").status == "exited"  # untouched by the sweep
        assert (
            store.finish(
                "bbb", status="stopped", exit_code=0, stdout_tail="", stderr_tail=""
            )
            is False
        )  # orphaned is terminal too
    finally:
        store.close()

    reopened = TerminalTaskStore(db)
    try:
        assert reopened.get("aaa").exit_code == 0
        assert [r.task_id for r in reopened.list_for_workspace(other)] == ["ccc"]
    finally:
        reopened.close()


def test_store_memory_mode_keeps_rows_for_the_process_only():
    store = TerminalTaskStore(None)
    try:
        store.insert(_record("m1", "e:\\ws"))
        assert store.get("m1").status == "running"
        assert (
            store.finish(
                "m1", status="exited", exit_code=3, stdout_tail="", stderr_tail="boom"
            )
            is True
        )
        assert (store.get("m1").exit_code, store.get("m1").stderr_tail) == (3, "boom")
        assert (
            store.finish(
                "m1", status="stopped", exit_code=0, stdout_tail="", stderr_tail=""
            )
            is False
        )
        assert store.mark_running_orphaned() == 0
    finally:
        store.close()


# ---------------------------------------------------------------------------
# the manager: real processes
# ---------------------------------------------------------------------------


async def _poll_output(
    manager: TerminalTaskManager, task_id: str, want: str, budget_s: float
) -> dict:
    """Read combined output until `want` shows up or the budget is spent."""
    deadline = time.monotonic() + budget_s
    payload = manager.read_output(task_id)
    while want not in payload["output"] and time.monotonic() < deadline:
        await asyncio.sleep(0.1)
        payload = manager.read_output(task_id)
    return payload


async def test_manager_start_returns_fast_then_output_and_stop(tmp_path: Path):
    db = tmp_path / "tasks.db"
    manager = TerminalTaskManager(TerminalTaskStore(db))
    try:
        started = time.monotonic()
        record = await manager.start(tmp_path, "echo hi; Start-Sleep 30", name="demo")
        assert time.monotonic() - started < 2.0  # registering is instant
        assert record.status == "running"
        assert record.pid > 0
        assert record.name == "demo"
        assert record.workspace == os.path.normcase(str(tmp_path))

        payload = await _poll_output(manager, record.task_id, "hi", 5.0)
        assert "hi" in payload["output"]
        assert payload["status"] == "running"
        assert payload["next_cursor"] > 0

        stop_payload = await manager.stop(record.task_id)
        assert stop_payload["status"] == "stopped"
        row = manager.snapshot(record.task_id)
        assert row is not None and row.status == "stopped"
        assert row.ended_at is not None
        # stopping a finished task is an honest refusal, not a second kill
        with pytest.raises(TaskNotRunningError):
            await manager.stop(record.task_id)

        # a short-lived command reports its real exit code as an observation
        exited = await manager.start(tmp_path, "exit 3")
        deadline = time.monotonic() + 10.0
        while manager.snapshot(exited.task_id).status == "running":
            assert time.monotonic() < deadline, "command 'exit 3' never finished"
            await asyncio.sleep(0.1)
        final = manager.snapshot(exited.task_id)
        assert (final.status, final.exit_code) == ("exited", 3)

        # the durable rows say the same thing a fresh reader would see
        verify = TerminalTaskStore(db)
        try:
            stopped_row = verify.get(record.task_id)
            assert stopped_row is not None and stopped_row.status == "stopped"
            assert "hi" in (stopped_row.stdout_tail or "")
            assert verify.get(exited.task_id).exit_code == 3
        finally:
            verify.close()
    finally:
        await manager.aclose()


async def test_output_cursor_is_incremental_per_stream(tmp_path: Path):
    manager = TerminalTaskManager(TerminalTaskStore(tmp_path / "tasks.db"))
    try:
        record = await manager.start(
            tmp_path,
            "Write-Output 'line1'; Start-Sleep -Seconds 4; "
            "Write-Output 'line2'; Start-Sleep -Seconds 30",
        )
        first = await _poll_output(manager, record.task_id, "line1", 8.0)
        assert "line1" in first["output"]
        assert "line2" not in first["output"]  # line2 is still seconds away
        cursor = first["next_cursor"]

        # the increment past the cursor holds line2 but never re-serves line1
        deadline = time.monotonic() + 12.0
        second = manager.read_output(record.task_id, after=cursor)
        while "line2" not in second["output"] and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
            second = manager.read_output(record.task_id, after=cursor)
        assert "line2" in second["output"]
        assert "line1" not in second["output"]
        assert second["next_cursor"] > cursor

        await manager.stop(record.task_id)
    finally:
        await manager.aclose()


async def test_check_ports_probes_loopback_only_and_validates():
    manager = TerminalTaskManager()
    try:
        held = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        freed = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        held.bind(("127.0.0.1", 0))
        held.listen(1)
        freed.bind(("127.0.0.1", 0))
        open_port = held.getsockname()[1]
        closed_port = freed.getsockname()[1]
        freed.close()  # a port that just stopped listening reads as closed
        try:
            results = await manager.check_ports([open_port, closed_port])
            assert results[0] == {"port": open_port, "listening": True}
            assert results[1] == {"port": closed_port, "listening": False}
        finally:
            held.close()

        for bad in (0, -1, 65536, 70000):
            with pytest.raises(ValueError, match="between 1 and 65535"):
                await manager.check_ports([bad])
        with pytest.raises(ValueError, match="must be integers"):
            await manager.check_ports([8000.5])
        with pytest.raises(ValueError, match="between 1 and"):
            await manager.check_ports([])
        with pytest.raises(ValueError, match="between 1 and"):
            await manager.check_ports(list(range(1, 40)))
    finally:
        await manager.aclose()


async def test_check_ports_tool_maps_bad_ports_to_structured_error(tmp_path: Path):
    """The model-facing tool answers invalid ports with the shared error wire."""
    tools = {tool.name: tool for tool in make_terminal_task_tools(TerminalTaskManager(), tmp_path)}
    assert set(tools) == {
        "task_start",
        "task_list",
        "task_output",
        "task_stop",
        "check_ports",
    }
    for tool in tools.values():
        assert tool.handle_tool_error is True, tool.name
    result = await tools["check_ports"].ainvoke(
        {"name": "check_ports", "args": {"ports": [0]}, "id": "c1", "type": "tool_call"}
    )
    assert result.status == "error"
    error = json.loads(result.content)["error"]
    assert error["code"] == "INVALID_ARGUMENT"
    assert "65535" in error["message"]


async def test_unknown_task_ids_are_refused_not_pretended(tmp_path: Path):
    manager = TerminalTaskManager(TerminalTaskStore(tmp_path / "tasks.db"))
    try:
        with pytest.raises(TaskUnknownError):
            manager.read_output("deadbeef")
        with pytest.raises(TaskUnknownError):
            await manager.stop("deadbeef")
    finally:
        await manager.aclose()


async def test_terminal_task_is_evicted_and_reads_answer_from_the_snapshot(
    tmp_path: Path,
):
    """Once a task is terminal its live view is dropped: the byte logs and
    the process handle no longer stay pinned for the process's life, and
    output reads fall to the persisted snapshot - with byte-cursor
    semantics, so a consumer holding an earlier cursor gets only the
    snapshot's bytes past it, never the whole tail again."""
    manager = TerminalTaskManager(TerminalTaskStore(tmp_path / "tasks.db"))
    try:
        record = await manager.start(
            tmp_path, "Write-Output 'part1'; Start-Sleep -Milliseconds 300; Write-Output 'part2'"
        )
        first = await _poll_output(manager, record.task_id, "part1", 5.0)
        cursor = first["next_cursor"]
        assert "part1" in first["output"]

        deadline = time.monotonic() + 10.0
        while manager.snapshot(record.task_id).status == "running":
            assert time.monotonic() < deadline, "command never finished"
            await asyncio.sleep(0.1)

        # terminal: the live view is gone, the store row answers
        assert record.task_id not in manager._tasks  # noqa: SLF001 - the eviction itself is the fact under test
        row = manager.snapshot(record.task_id)
        assert row is not None and row.status == "exited"

        tail = manager.read_output(record.task_id, after=cursor)
        assert tail["status"] == "exited"
        assert "part2" in tail["output"]
        assert "part1" not in tail["output"]  # only the increment past the cursor
        full = manager.read_output(record.task_id, after=0)
        assert "part1" in full["output"] and "part2" in full["output"]
        # a cursor at or past the snapshot reads as fully consumed
        spent = manager.read_output(record.task_id, after=tail["next_cursor"])
        assert spent["output"] == ""
        assert spent["next_cursor"] == tail["next_cursor"]
    finally:
        await manager.aclose()


async def test_closed_manager_refuses_structured_not_raw(tmp_path: Path):
    """Past aclose, starts, stops, and reads fail with the manager's own
    error - never a raw failure from the closed store connection."""
    manager = TerminalTaskManager(TerminalTaskStore(tmp_path / "tasks.db"))
    await manager.aclose()
    with pytest.raises(ManagerClosedError):
        await manager.start(tmp_path, "Write-Output never")
    with pytest.raises(ManagerClosedError):
        await manager.stop("anywhere")
    with pytest.raises(ManagerClosedError):
        manager.snapshot("anywhere")
    with pytest.raises(ManagerClosedError):
        manager.list_tasks(tmp_path)
    with pytest.raises(ManagerClosedError):
        manager.read_output("anywhere")

    # the model-facing tools translate the refusal into their error wire
    tools = {tool.name: tool for tool in make_terminal_task_tools(manager, tmp_path)}
    started = await tools["task_start"].ainvoke(
        {"name": "task_start", "args": {"command": "Write-Output x"}, "id": "c1", "type": "tool_call"}
    )
    assert started.status == "error"
    assert json.loads(started.content)["error"]["code"] == "SPAWN_ERROR"
    stopped = await tools["task_stop"].ainvoke(
        {"name": "task_stop", "args": {"task_id": "ghost"}, "id": "c2", "type": "tool_call"}
    )
    assert stopped.status == "error"
    assert json.loads(stopped.content)["error"]["code"] == "TASK_NOT_FOUND"
