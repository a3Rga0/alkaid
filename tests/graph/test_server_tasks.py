"""The REST surface of background terminal tasks over the real bridge.

Human stops through the API are not tool calls: no stream carries them,
so the manager's exit bridge is the only thing that can turn them into
task events. These tests pin that contract - exactly one terminal event
per task, attributed to the thread that spawned the task even when a
different thread of the same workspace does the stopping - plus the
default-workspace resolution of the task endpoints and the removal race
sweep that keeps a project delete from leaking tasks or runs started
mid-window.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from alkaid.server import app as app_module
from alkaid.server.app import create_app
from tests.graph.test_server_api import _client

pytestmark = pytest.mark.skipif(os.name != "nt", reason="terminal tasks target PowerShell")


@pytest.fixture
def api(workspace: Path, tmp_path: Path, monkeypatch):
    """A lifespan-running app + model holder bound to a scratch database."""
    db = tmp_path / "tasks-api.db"
    app = create_app(db_path=db, workspace=str(workspace))

    holder = {"model": None}

    def fake_build(settings=None):  # noqa: ARG001 - seam for a model double
        return holder["model"]

    monkeypatch.setattr("alkaid.server.app.build_chat_model", fake_build)
    return app, holder


class _SlowModel(BaseChatModel):
    """Answers after a delay so a run stays active across the test."""

    hold_s: float = 6.0

    @property
    def _llm_type(self) -> str:
        return "slow"

    def bind_tools(self, tools, **kwargs):  # noqa: ARG002 - no tool calls scripted
        return self

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ARG002
        from langchain_core.messages import AIMessageChunk
        from langchain_core.outputs import ChatGenerationChunk

        await asyncio.sleep(self.hold_s)
        yield ChatGenerationChunk(message=AIMessageChunk(content="slow answer"))

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ARG002
        return ChatResult(generations=[ChatGeneration(message=AIMessage("slow answer"))])


async def _thread_events(client, thread_id: str) -> list[dict]:
    body = (await client.get(f"/api/threads/{thread_id}/events")).json()
    return body["events"]


async def _poll(factory: Callable[[], Awaitable[Any]], budget_s: float = 10.0) -> Any:
    """Run a probe until it returns something truthy or the budget is spent."""
    deadline = asyncio.get_event_loop().time() + budget_s
    while asyncio.get_event_loop().time() < deadline:
        result = await factory()
        if result:
            return result
        await asyncio.sleep(0.05)
    return None


async def test_rest_stop_emits_exactly_one_stopped_event(api, workspace: Path):
    """A human stop through the API is reported by the exit bridge alone:
    one task.stopped(requested) under the spawning run, never doubled,
    and never an exited event for the same task."""
    app, holder = api
    manager, client = await _client(app)
    try:
        runner = app.state.runner
        record = await runner.terminals.start(
            workspace,
            "Write-Output 'hold'; Start-Sleep -Seconds 30",
            started_by_run="r-rest-stop",
            started_by_thread="t-origin",
        )

        stopped = await client.post(
            f"/api/threads/t-origin/tasks/{record.task_id}/stop"
        )
        assert stopped.status_code == 200
        assert stopped.json()["status"] == "stopped"

        async def terminal_events():
            events = await _thread_events(client, "t-origin")
            return [
                e
                for e in events
                if e["type"] in ("task.exited", "task.stopped")
                and e["task_id"] == record.task_id
            ]

        terminals = await _poll(terminal_events)
        assert terminals, "the stop never produced a terminal task event"
        assert len(terminals) == 1
        assert terminals[0]["type"] == "task.stopped"
        assert terminals[0]["reason"] == "requested"
        assert terminals[0]["run_id"] == "r-rest-stop"
        assert terminals[0]["thread_id"] == "t-origin"
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_stop_from_another_thread_attributes_to_the_origin(api, workspace: Path):
    """Thread A spawns, thread B (same workspace) stops: the event lands
    in A's stream - the task's origin owns the story, not the stopper."""
    app, holder = api
    manager, client = await _client(app)
    try:
        runner = app.state.runner
        record = await runner.terminals.start(
            workspace,
            "Start-Sleep -Seconds 30",
            started_by_run="r-cross",
            started_by_thread="t-spawner",
        )

        stopped = await client.post(
            f"/api/threads/t-stopper/tasks/{record.task_id}/stop"
        )
        assert stopped.status_code == 200

        async def origin_stops():
            events = await _thread_events(client, "t-spawner")
            return [
                e
                for e in events
                if e["type"] == "task.stopped" and e["task_id"] == record.task_id
            ]

        stops = await _poll(origin_stops)
        assert stops and len(stops) == 1
        assert stops[0]["run_id"] == "r-cross"
        # the stopper's own stream stays silent about it
        stopper_events = await _thread_events(client, "t-stopper")
        assert not [e for e in stopper_events if e.get("task_id") == record.task_id]
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_task_endpoints_resolve_a_relative_default_workspace(
    api, workspace: Path, tmp_path: Path, monkeypatch
):
    """With the app default workspace spelled ".", the task endpoints still
    see the workspace's tasks: the scoping comparison resolves both sides,
    so listing finds tasks, output reads work, and stopping does not 404."""
    monkeypatch.chdir(tmp_path)
    dot_app = create_app(db_path=tmp_path / "dot.db", workspace=".")
    manager, client = await _client(dot_app)
    try:
        runner = dot_app.state.runner
        record = await runner.terminals.start(
            tmp_path, "Write-Output 'dot'; Start-Sleep -Seconds 30"
        )

        listed = (await client.get("/api/threads/t-dot/tasks")).json()["tasks"]
        match = [t for t in listed if t["task_id"] == record.task_id]
        assert match and match[0]["status"] == "running"

        output = await client.get(f"/api/threads/t-dot/tasks/{record.task_id}/output")
        assert output.status_code == 200

        stopped = await client.post(
            f"/api/threads/t-dot/tasks/{record.task_id}/stop"
        )
        assert stopped.status_code == 200
        assert stopped.json()["status"] == "stopped"
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


def _race_on_thread_removal(app_module_ref, monkeypatch, loop, hook) -> None:
    """Fire ``hook`` (a coroutine) once, at the tail of the thread removal
    the project delete performs - the exact window between its guards and
    its clears. The removal's last act is constructing an EventStore, so a
    one-shot subclass of that class is the seam."""
    fired = False
    real_store = app_module_ref.EventStore

    class _RacingEventStore(real_store):
        def __init__(self, db_path):
            super().__init__(db_path)
            nonlocal fired
            if not fired:
                fired = True
                future = asyncio.run_coroutine_threadsafe(hook(), loop)
                future.result(timeout=15)

    monkeypatch.setattr(app_module_ref, "EventStore", _RacingEventStore)


async def test_project_removal_sweeps_a_task_racing_the_window(
    api, workspace: Path, tmp_path: Path, monkeypatch
):
    """A task that starts between the removal guard and the actual clear is
    swept out: stopped (not merely un-bookkept), its rows dropped, and no
    ghost event rows survive for the deleted thread."""
    app, holder = api
    manager, client = await _client(app)
    try:
        runner = app.state.runner
        proj = tmp_path / "race-proj"
        proj.mkdir()
        made = await client.post(
            "/api/threads", json={"workspace": str(proj), "title": "p"}
        )
        assert made.status_code == 201
        tid = made.json()["thread_id"]

        async def start_racing_task():
            await runner.terminals.start(
                proj,
                "Start-Sleep -Seconds 30",
                started_by_run="r-race",
                started_by_thread=tid,
            )

        _race_on_thread_removal(
            app_module, monkeypatch, asyncio.get_running_loop(), start_racing_task
        )

        removed = await client.delete("/api/projects", params={"workspace": str(proj)})
        assert removed.status_code == 200

        # nothing of the project survives: no thread rows, no task rows,
        # no running process bookkeeping, no ghost events for the thread
        threads = (await client.get("/api/threads")).json()["threads"]
        assert not [t for t in threads if t["workspace"] == str(proj)]
        assert runner.terminals.list_tasks(proj) == []
        assert await _thread_events(client, tid) == []

        fresh = await client.post(
            "/api/threads", json={"workspace": str(proj), "title": "re"}
        )
        assert fresh.status_code == 201
        after = (
            await client.get(f"/api/threads/{fresh.json()['thread_id']}/tasks")
        ).json()["tasks"]
        assert after == []
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_project_removal_cancels_a_run_racing_the_window(
    api, workspace: Path, tmp_path: Path, monkeypatch
):
    """A run that starts in the removal window is cancelled by the sweep
    and leaves no resurrected thread row behind."""
    app, holder = api
    holder["model"] = _SlowModel(hold_s=10.0)
    manager, client = await _client(app)
    try:
        runner = app.state.runner
        proj = tmp_path / "race-run-proj"
        proj.mkdir()
        made = await client.post(
            "/api/threads", json={"workspace": str(proj), "title": "p"}
        )
        assert made.status_code == 201
        tid = made.json()["thread_id"]

        async def start_racing_run():
            response = await client.post(
                f"/api/threads/{tid}/runs", json={"task": "race"}
            )
            assert response.status_code == 201

        _race_on_thread_removal(
            app_module, monkeypatch, asyncio.get_running_loop(), start_racing_run
        )

        removed = await client.delete("/api/projects", params={"workspace": str(proj)})
        assert removed.status_code == 200

        threads = (await client.get("/api/threads")).json()["threads"]
        assert not [t for t in threads if t["workspace"] == str(proj)]
        assert not runner.active_runs(tid)
        assert await _thread_events(client, tid) == []
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)
