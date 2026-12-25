"""The runner: stream consumption turned into the run event protocol.

One durable runner drives the real graph with a streaming fake model;
the assertions pin the event vocabulary end to end - order, sequence
discipline, the tool-fact single-report rule (the same ToolMessage
reaches the stream up to three times), approval answering across the
waiter, failure recording, and replay from a cursor.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from alkaid.agent.events import EventStore
from alkaid.agent.graph import MAX_STEER_ROUNDS
from alkaid.agent.runner import (
    RunRunner,
    SteerTargetNotActiveError,
    ThreadBusyError,
)
from alkaid.permissions.policy import PermissionPolicy
from alkaid.runtime.storage import TaskQueueStore
from fakes import FakeToolCallingModel, StreamingFakeModel, streamed_turn


def _call(call_id: str, name: str, **args: object) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _types(events: list[dict]) -> list[str]:
    return [e["type"] for e in events]


def _of(events: list[dict], etype: str) -> list[dict]:
    return [e for e in events if e["type"] == etype]


def _usage_turn(
    usage: dict, message_id: str, tool_calls: list[dict] | None = None, text: str = ""
) -> list[AIMessageChunk]:
    """One streamed turn whose final chunk also carries the usage block
    (the provider shape: usage rides the last delta, after the text)."""
    chunks = streamed_turn(text=text, tool_calls=tool_calls, message_id=message_id)
    return chunks[:-1] + [chunks[-1].model_copy(update={"usage_metadata": usage})]


async def test_event_order_and_single_reported_tool_fact(
    workspace: Path, tmp_path: Path
):
    db = tmp_path / "runner.db"
    model = StreamingFakeModel(
        turns=[
            streamed_turn(
                thinking="Plan the write.",
                text="Writing now.",
                tool_calls=[_call("c1", "write_file", path="note.txt", content="line\n")],
            ),
            streamed_turn(text="Done."),
        ]
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "write the note",
            model=model,
            policy=PermissionPolicy(mode="accept-edits"),
            workspace=str(workspace),
            thread_id="t-run",
        )
        outcome = await runner.wait(handle.run_id)
        assert outcome["duration_s"] >= 0

        events = runner.replay_thread("t-run")
        types = _types(events)
        markers = [t for t in types if t not in ("message.delta", "todo.updated")]
        assert markers == [
            "run.started",
            "snapshot.created",
            "tool.proposed",
            "tool.started",
            "tool.output",
            "file.changed",
            "run.completed",
        ]
        deltas = _of(events, "message.delta")
        # thinking block, text block, and two tool-call fragments, then the
        # final turn's text - five provider-shaped deltas
        assert len(deltas) == 5
        assert deltas[0]["thinking_text"] == "Plan the write."
        assert deltas[0]["delta_text"] == ""
        assert any(d["delta_text"] == "Writing now." for d in deltas)
        # tool-call fragments pass through for client-side aggregation
        chunk_deltas = [d for d in deltas if d["tool_call_chunks"]]
        assert chunk_deltas, "tool_call_chunks must ride the delta events"
        flat = [c for d in chunk_deltas for c in d["tool_call_chunks"]]
        assert any(c["name"] == "write_file" for c in flat)

        # the tool fact is reported exactly once despite triple arrival
        assert len(_of(events, "tool.started")) == 1
        outputs = _of(events, "tool.output")
        assert len(outputs) == 1 and outputs[0]["tool_call_id"] == "c1"
        assert outputs[0]["status"] == "success"

        changed = _of(events, "file.changed")
        assert len(changed) == 1
        assert changed[0]["path"] == "note.txt"
        assert "+line" in (changed[0]["diff"] or "")

        assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
        assert (workspace / "note.txt").read_text(encoding="utf-8") == "line\n"
        row = runner.run_row(handle.run_id)
        assert row["status"] == "completed"
    finally:
        await runner.aclose()


async def test_replay_cursor_returns_only_the_tail(workspace: Path, tmp_path: Path):
    db = tmp_path / "runner.db"
    model = StreamingFakeModel(turns=[streamed_turn(text="all done")])
    runner = RunRunner(db)
    try:
        await runner.start_run(
            "simple",
            model=model,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-cursor",
        )
        for _ in range(500):
            types_seen = _types(runner.replay_thread("t-cursor"))
            if types_seen and types_seen[-1] in ("run.completed", "run.failed", "run.cancelled"):
                break
            await asyncio.sleep(0.01)
        full = runner.replay_thread("t-cursor")
        assert _types(full)[-1] == "run.completed"
        tail = runner.replay_thread("t-cursor", after=full[0]["seq"])
        assert tail[0]["seq"] == full[1]["seq"]
        assert len(tail) == len(full) - 1
    finally:
        await runner.aclose()


async def test_rename_derives_one_file_changed_event_per_rewritten_file(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The rename's changed_files list is derived into one file.changed
    event per rewritten file, action "renamed", no diff - the UI's
    per-file attribution rides these - and the thread's sequence stays
    a strict 1..N timeline across them."""
    from alkaid.lsp import manager as manager_module
    from alkaid.lsp.manager import LspPool, path_to_uri

    class StubClient:
        """The client surface the manager consumes, canned."""

        def __init__(self, request_results: dict) -> None:
            self.capabilities: dict = {}
            self.handlers: dict[str, object] = {}
            self.request_results = request_results

        def add_notification_handler(self, method: str, callback: object) -> None:
            self.handlers[method] = callback

        async def request(
            self, method: str, params: object = None, *, timeout_s: float | None = None
        ) -> object:
            return self.request_results.get(method)

        async def notify(self, method: str, params: object = None) -> None:
            return None

        async def aclose(self) -> None:
            return None

    (workspace / "app.py").write_text(
        "from lib import helper\n\nvalue = helper(1)\n", encoding="utf-8", newline="\n"
    )
    (workspace / "lib.py").write_text(
        "def helper(value):\n    return value\n", encoding="utf-8", newline="\n"
    )
    references = [
        {
            "uri": path_to_uri(workspace / name),
            "range": {
                "start": {"line": 0, "character": 0},
                "end": {"line": 0, "character": 6},
            },
        }
        for name in ("app.py", "lib.py")
    ]
    rename = {
        "changes": {
            path_to_uri(workspace / "app.py"): [
                {
                    "range": {
                        "start": {"line": 2, "character": 8},
                        "end": {"line": 2, "character": 14},
                    },
                    "newText": "assist",
                }
            ],
            path_to_uri(workspace / "lib.py"): [
                {
                    "range": {
                        "start": {"line": 0, "character": 4},
                        "end": {"line": 0, "character": 10},
                    },
                    "newText": "assist",
                }
            ],
        }
    }
    client = StubClient(
        {
            "textDocument/references": references,
            "textDocument/rename": rename,
        }
    )

    async def factory(root: Path) -> StubClient:
        return client

    pool = LspPool(client_factory=factory)
    monkeypatch.setattr(manager_module, "_POOL", pool)
    db = tmp_path / "runner.db"
    model = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[
                    _call(
                        "r1",
                        "lsp_rename",
                        file="app.py",
                        line=3,
                        column=9,
                        new_name="assist",
                    )
                ]
            ),
            streamed_turn(text="renamed"),
        ]
    )
    runner = RunRunner(db)
    try:
        await runner.start_run(
            "rename the helper",
            model=model,
            policy=PermissionPolicy(mode="accept-edits"),
            workspace=str(workspace),
            thread_id="t-rename",
        )
        for _ in range(500):
            types_seen = _types(runner.replay_thread("t-rename"))
            if types_seen and types_seen[-1] in (
                "run.completed",
                "run.failed",
                "run.cancelled",
            ):
                break
            await asyncio.sleep(0.01)

        events = runner.replay_thread("t-rename")
        assert _types(events)[-1] == "run.completed"
        changed = _of(events, "file.changed")
        assert [e["path"] for e in changed] == ["app.py", "lib.py"]
        assert all(e["action"] == "renamed" for e in changed)
        assert all(e["diff"] is None for e in changed)
        assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
        # The events report a rename that really happened.
        assert (workspace / "lib.py").read_text(encoding="utf-8").startswith(
            "def assist("
        )
    finally:
        await pool.aclose_all()
        await runner.aclose()


async def test_approval_waiter_resumes_and_sequence_continues(
    workspace: Path, tmp_path: Path
):
    db = tmp_path / "runner.db"
    model = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[_call("c9", "write_file", path="ok.txt", content="ok\n")]
            ),
            streamed_turn(text="written"),
        ]
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "needs approval",
            model=model,
            policy=PermissionPolicy(mode="default"),
            workspace=str(workspace),
            thread_id="t-approval",
            approval_wait=True,
        )
        queue = runner.subscribe(handle.run_id)
        for _ in range(500):
            if any(
                e.get("type") == "approval.required"
                for e in runner.replay_thread("t-approval")
            ):
                break
            await asyncio.sleep(0.01)
        asked = _of(runner.replay_thread("t-approval"), "approval.required")
        assert asked and asked[0]["calls"][0]["tool_call_id"] == "c9"
        assert not (workspace / "ok.txt").exists()  # nothing ran unanswered

        accepted = await runner.submit_approval(
            handle.run_id,
            [{"tool_call_id": "c9", "decision": "allow", "remember": False}],
        )
        assert accepted
        await runner.wait(handle.run_id)
        assert (workspace / "ok.txt").read_text(encoding="utf-8") == "ok\n"

        events = runner.replay_thread("t-approval")
        # the pre-approval events keep their seqs; the tail continues
        seqs = [e["seq"] for e in events]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
        assert _types(events)[-1] == "run.completed"
        assert events[-1]["seq"] > asked[0]["seq"]

        # the live subscriber saw the post-approval tail and the terminator
        live: list = []
        while True:
            item = await asyncio.wait_for(queue.get(), timeout=5)
            if item is None:
                break
            live.append(item)
        assert any(e["type"] == "tool.output" for e in live)
        assert any(e["type"] == "run.completed" for e in live)
        runner.unsubscribe(handle.run_id, queue)
    finally:
        await runner.aclose()


async def test_failure_is_recorded_and_wait_reraises(workspace: Path, tmp_path: Path):
    class ExplodingModel(StreamingFakeModel):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            raise RuntimeError("model exploded")
            yield  # pragma: no cover

    db = tmp_path / "runner.db"
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "boom",
            model=ExplodingModel(),
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-fail",
        )
        with pytest.raises(RuntimeError, match="model exploded"):
            await runner.wait(handle.run_id)
        events = runner.replay_thread("t-fail")
        failed = _of(events, "run.failed")
        assert failed and "RuntimeError" in failed[0]["error"]
        assert runner.run_row(handle.run_id)["status"] == "failed"
    finally:
        await runner.aclose()


async def test_cancel_during_command_reaps_tree_and_leaves_replayable_thread(
    workspace: Path, tmp_path: Path
):
    db = tmp_path / "runner.db"
    model = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[
                    _call(
                        "cs",
                        "run_command",
                        command="Start-Sleep -Seconds 8; Add-Content -Path late.txt -Value x",
                    )
                ]
            )
        ]
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "long command",
            model=model,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-cmd",
        )
        for _ in range(500):
            if _of(runner.replay_thread("t-cmd"), "tool.started"):
                break
            await asyncio.sleep(0.01)
        assert _of(runner.replay_thread("t-cmd"), "tool.started")

        assert await runner.cancel(handle.run_id)
        events = runner.replay_thread("t-cmd")
        assert _types(events)[-1] == "run.cancelled"

        # the tree was reaped: the side effect that sleeps for eight
        # seconds must never land after the cancellation
        await asyncio.sleep(1.5)
        assert not (workspace / "late.txt").exists()

        # the interrupted claim stays as an honest tombstone
        from alkaid.runtime.storage import SqliteIntentLedger

        ledger = SqliteIntentLedger(db)
        try:
            assert ledger.lookup("t-cmd", "cs").status == "running"
        finally:
            ledger.close()

        # the thread is not wedged: the replay plus the next task complete
        second = await runner.start_run(
            "after the cancel",
            model=StreamingFakeModel(turns=[streamed_turn(text="recovered")]),
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-cmd",
        )
        await runner.wait(second.run_id)
        events = runner.replay_thread("t-cmd")
        assert _types(events)[-1] == "run.completed"
        assert runner.run_row(second.run_id)["status"] == "completed"
    finally:
        await runner.aclose()


async def test_cancellation_of_approval_wait_records_event(
    workspace: Path, tmp_path: Path
):
    db = tmp_path / "runner.db"
    model = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[_call("cx", "write_file", path="x.txt", content="x\n")]
            )
        ]
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "waiting forever",
            model=model,
            policy=PermissionPolicy(mode="default"),
            workspace=str(workspace),
            thread_id="t-cancel",
            approval_wait=True,
        )
        for _ in range(500):
            if _of(runner.replay_thread("t-cancel"), "approval.required"):
                break
            await asyncio.sleep(0.01)
        assert _of(runner.replay_thread("t-cancel"), "approval.required")

        cancelled = await runner.cancel(handle.run_id)
        assert cancelled
        events = runner.replay_thread("t-cancel")
        assert _types(events)[-1] == "run.cancelled"
        assert runner.run_row(handle.run_id)["status"] == "cancelled"
        # the unanswered call never ran, and the database stayed whole
        assert not (workspace / "x.txt").exists()
        import sqlite3

        conn = sqlite3.connect(str(db))
        try:
            assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        finally:
            conn.close()
        # a late answer finds no waiter to take it
        assert not await runner.submit_approval(handle.run_id, [])
    finally:
        await runner.aclose()


async def test_cached_replay_update_does_not_repropose(workspace: Path):
    """A replayed (cached) model update carries __metadata__ at the part
    top level; tool.proposed must not fire for it a second time."""
    from langchain_core.messages import AIMessage
    from alkaid.agent.runner import RunRunner as R

    runner = R(None)
    interrupted: list[dict] = []
    emitted: list[dict] = []

    def spy(run_id, thread_id, event):
        emitted.append(event.model_dump())
        return event

    runner._emit = spy
    part = {
        "type": "updates",
        "ns": (),
        "data": {
            "model": {
                "messages": [
                    AIMessage(
                        "",
                        tool_calls=[
                            {"name": "write_file", "args": {"path": "x"}, "id": "cx"}
                        ],
                    )
                ]
            },
            "__metadata__": {"cached": True},
        },
    }
    runner._consume_part(part, run_id="r", tid="t", interrupted=interrupted)
    assert not any(e["type"] == "tool.proposed" for e in emitted)
    part["data"]["__metadata__"] = {"cached": False}
    runner._consume_part(part, run_id="r", tid="t", interrupted=interrupted)
    assert sum(1 for e in emitted if e["type"] == "tool.proposed") == 1


async def test_cancel_record_is_run_scoped_across_a_thread(workspace: Path, tmp_path: Path):
    """A thread's earlier cancelled run must not suppress the terminal
    record of a later run cancelled before its driver ever ran."""
    db = tmp_path / "runner.db"
    model = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[_call("c1", "write_file", path="a.txt", content="a\n")]
            )
        ]
    )
    runner = RunRunner(db)
    try:
        first = await runner.start_run(
            "waits", model=model, policy=PermissionPolicy(mode="default"),
            workspace=str(workspace), thread_id="t-scope", approval_wait=True,
        )
        for _ in range(500):
            if _of(runner.replay_thread("t-scope"), "approval.required"):
                break
            await asyncio.sleep(0.01)
        await runner.cancel(first.run_id)

        second_model = StreamingFakeModel(
            turns=[streamed_turn(tool_calls=[_call("c2", "write_file", path="b.txt", content="b\n")])]
        )
        second = await runner.start_run(
            "also waits", model=second_model, policy=PermissionPolicy(mode="default"),
            workspace=str(workspace), thread_id="t-scope", approval_wait=True,
        )
        await asyncio.sleep(0)  # driver may not have run yet
        assert await runner.cancel(second.run_id)
        events = runner.replay_run(second.run_id)
        assert _types(events)[-1] == "run.cancelled"
        assert runner.run_row(second.run_id)["status"] == "cancelled"
    finally:
        await runner.aclose()


async def test_thinking_via_additional_kwargs_streams(workspace: Path, tmp_path: Path):
    """The production GLM shape (reasoning_content in additional_kwargs)
    surfaces as thinking_text in the delta events."""
    db = tmp_path / "runner.db"
    model = StreamingFakeModel(
        turns=[streamed_turn(thinking="ponder", text="answer", thinking_via="kwargs")]
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "think", model=model, policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace), thread_id="t-kw",
        )
        await runner.wait(handle.run_id)
        events = runner.replay_thread("t-kw")
        deltas = _of(events, "message.delta")
        assert deltas[0]["thinking_text"] == "ponder"
        assert any(d["delta_text"] == "answer" for d in deltas)
        completed = _of(events, "run.completed")[0]
        assert completed["final_text"] == "answer"
    finally:
        await runner.aclose()


class _TaskStopCycleModel(FakeToolCallingModel):
    """Starts a long task, then stops it by reading the spawned id."""

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        last = messages[-1]
        if isinstance(last, HumanMessage):
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            "",
                            tool_calls=[
                                {
                                    "name": "task_start",
                                    "args": {
                                        "command": "Write-Output 'holding'; Start-Sleep -Seconds 30",
                                        "name": "demo",
                                    },
                                    "id": "ct0",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    )
                ]
            )
        if (
            isinstance(last, ToolMessage)
            and last.name == "task_start"
            and last.status == "success"
        ):
            task_id = json.loads(last.content)["task_id"]
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            "",
                            tool_calls=[
                                {
                                    "name": "task_stop",
                                    "args": {"task_id": task_id},
                                    "id": "ct1",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    )
                ]
            )
        return ChatResult(generations=[ChatGeneration(message=AIMessage("cycle done"))])


@pytest.mark.skipif(os.name != "nt", reason="terminal tasks target PowerShell")
async def test_task_events_started_exited_and_stopped(workspace: Path, tmp_path: Path):
    """Terminal task facts reach the thread log: task.started derives from
    the task_start result, task.exited arrives through the manager's exit
    bridge (possibly after its run completed), and a task_stop result
    reports task.stopped exactly once - never doubled by the bridge."""
    db = tmp_path / "runner.db"
    exit_command = "Write-Output 'bye'; Start-Sleep -Milliseconds 600; exit 3"
    model = FakeToolCallingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    _call("ce0", "task_start", command=exit_command)
                ],
            ),
            AIMessage("started, moving on"),
        ]
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "start a short task",
            model=model,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-task",
        )
        await runner.wait(handle.run_id)

        # the bridge fires from the process, not the stream: wait for it
        exited = None
        for _ in range(1000):
            exited = _of(runner.replay_thread("t-task"), "task.exited")
            if exited:
                break
            await asyncio.sleep(0.01)
        events = runner.replay_thread("t-task")
        started = _of(events, "task.started")
        assert started, "task.started must derive from the task_start result"
        assert started[0]["command"] == exit_command
        assert started[0]["pid"] > 0
        assert started[0]["run_id"] == handle.run_id
        assert exited, "task.exited must land even with no live subscriber"
        assert exited[0]["exit_code"] == 3
        assert exited[0]["run_id"] == handle.run_id
        assert exited[0]["seq"] > started[0]["seq"]

        seqs = [e["seq"] for e in events]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
        # exactly one terminal task event for the task
        terminals = [
            e for e in events
            if e["type"] in ("task.exited", "task.stopped")
            and e["task_id"] == started[0]["task_id"]
        ]
        assert terminals == exited
    finally:
        await runner.aclose()


@pytest.mark.skipif(os.name != "nt", reason="terminal tasks target PowerShell")
async def test_task_stop_reports_stopped_once(workspace: Path, tmp_path: Path):
    """A stop through the tool reports task.stopped(requested); the exit
    bridge stays silent for it, so the story is told exactly once."""
    db = tmp_path / "runner.db"
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "start and stop",
            model=_TaskStopCycleModel(responses=[]),
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-stop",
        )
        await runner.wait(handle.run_id)
        events = runner.replay_thread("t-stop")
        started = _of(events, "task.started")
        stopped = _of(events, "task.stopped")
        assert started and stopped
        assert stopped[0]["reason"] == "requested"
        assert stopped[0]["task_id"] == started[0]["task_id"]
        terminals = [
            e for e in events
            if e["type"] in ("task.exited", "task.stopped")
            and e["task_id"] == started[0]["task_id"]
        ]
        assert terminals == stopped
        row = runner.terminals.snapshot(started[0]["task_id"])
        assert row is not None and row.status == "stopped"
    finally:
        await runner.aclose()


@pytest.mark.skipif(os.name != "nt", reason="terminal tasks target PowerShell")
async def test_replayed_start_is_reused_without_a_second_started_event(
    workspace: Path, tmp_path: Path
):
    """A crash-recovered run that replays a recorded task_start reuses the
    stored envelope: no second task.started event, no process spawned."""
    from alkaid.runtime.storage import SqliteIntentLedger

    db = tmp_path / "runner.db"
    ledger = SqliteIntentLedger(db)
    try:
        args = {"command": "Start-Sleep -Seconds 30"}
        recorded = json.dumps(
            {
                "task_id": "previously-started",
                "name": "demo",
                "command": args["command"],
                "pid": 1234,
                "status": "running",
                "started_at": 1000.0,
            }
        )
        ledger.enter("t-reuse", "cr0", "task_start", args)
        ledger.done("t-reuse", "cr0", recorded)
    finally:
        ledger.close()
    model = FakeToolCallingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[_call("cr0", "task_start", command=args["command"])],
            ),
            AIMessage("the task was already started earlier"),
        ]
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "replay the start",
            model=model,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-reuse",
        )
        await runner.wait(handle.run_id)
        events = runner.replay_thread("t-reuse")
        assert _of(events, "task.started") == []
        assert runner.terminals.list_tasks(str(workspace)) == []
    finally:
        await runner.aclose()


@pytest.mark.skipif(os.name != "nt", reason="terminal tasks target PowerShell")
async def test_shutdown_emits_one_stopped_event_per_task(workspace: Path, tmp_path: Path):
    """Server shutdown stops live tasks through the exit bridge: each
    terminal task ends with exactly one task.stopped(server shutdown)."""
    db = tmp_path / "runner.db"
    model = FakeToolCallingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    _call(
                        "ch0",
                        "task_start",
                        command="Start-Sleep -Seconds 30",
                    )
                ],
            ),
            AIMessage("holding"),
        ]
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "start and hold",
            model=model,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-hold",
        )
        await runner.wait(handle.run_id)
        started = []
        for _ in range(1000):
            started = _of(runner.replay_thread("t-hold"), "task.started")
            if started:
                break
            await asyncio.sleep(0.01)
        assert started
        task_id = started[0]["task_id"]
        live = runner.terminals.snapshot(task_id)
        assert live is not None and live.status == "running"

        await runner.aclose()
        # the runner's own store is closed by aclose; read the persisted log
        verify = EventStore(db)
        try:
            events = verify.events_for_thread("t-hold")
        finally:
            verify.close()
        terminals = [
            e for e in events
            if e["type"] in ("task.exited", "task.stopped") and e["task_id"] == task_id
        ]
        assert len(terminals) == 1
        assert terminals[0]["type"] == "task.stopped"
        assert terminals[0]["reason"] == "server shutdown"
        assert terminals[0]["run_id"] == handle.run_id
    finally:
        await runner.aclose()


class _SlowAnswerModel(BaseChatModel):
    """Streams nothing for a while, then one answer - keeps its run live."""

    hold_s: float = 8.0

    @property
    def _llm_type(self) -> str:
        return "slow-answer"

    def bind_tools(self, tools, **kwargs):  # noqa: ARG002 - the script drives responses
        return self

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ARG002
        from langchain_core.messages import AIMessageChunk
        from langchain_core.outputs import ChatGenerationChunk

        await asyncio.sleep(self.hold_s)
        yield ChatGenerationChunk(message=AIMessageChunk(content="finally done"))

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ARG002
        return ChatResult(generations=[ChatGeneration(message=AIMessage("finally done"))])


@pytest.mark.skipif(os.name != "nt", reason="terminal tasks target PowerShell")
async def test_task_exit_reaches_a_later_run_of_the_same_thread(
    workspace: Path, tmp_path: Path
):
    """A task that outlives its spawning run stays visible: its terminal
    event is stamped with the spawning run_id, persists into the thread
    log, and is delivered live to subscribers of the thread's NEXT run -
    whose stream would otherwise filter it out by run_id. Provenance
    columns carry the origin even after the in-memory table is gone."""
    from alkaid.runtime.storage import TerminalTaskStore

    db = tmp_path / "runner.db"
    spawner = FakeToolCallingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    _call(
                        "cx0",
                        "task_start",
                        command="Write-Output 'short'; Start-Sleep -Seconds 3",
                    )
                ],
            ),
            AIMessage("started, the run ends now"),
        ]
    )
    runner = RunRunner(db)
    try:
        first = await runner.start_run(
            "spawn a task that outlives this run",
            model=spawner,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-fanout",
        )
        await runner.wait(first.run_id)
        started = []
        for _ in range(1000):
            started = _of(runner.replay_thread("t-fanout"), "task.started")
            if started:
                break
            await asyncio.sleep(0.01)
        assert started
        task_id = started[0]["task_id"]

        # provenance columns are populated through the tool factory
        verify_store = TerminalTaskStore(db)
        try:
            row = verify_store.get(task_id)
        finally:
            verify_store.close()
        assert row is not None
        assert row.started_by_run == first.run_id
        assert row.started_by_thread == "t-fanout"

        # a second run of the same thread streams while the task exits
        second = await runner.start_run(
            "unrelated follow-up",
            model=_SlowAnswerModel(hold_s=8.0),
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-fanout",
        )
        queue = runner.subscribe(second.run_id)
        try:
            delivered = None
            deadline = asyncio.get_event_loop().time() + 15.0
            while asyncio.get_event_loop().time() < deadline:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                if item is None:
                    break
                if (
                    item.get("type") == "task.exited"
                    and item.get("task_id") == task_id
                ):
                    delivered = item
                    break
            assert delivered is not None, (
                "the exit event never reached the later run's live subscriber"
            )
            assert delivered["run_id"] == first.run_id  # stamped by the spawner
            assert delivered["thread_id"] == "t-fanout"
        finally:
            runner.unsubscribe(second.run_id, queue)
            await runner.cancel(second.run_id)

        # and the same event is in the thread's persisted log exactly once
        events = runner.replay_thread("t-fanout")
        exits = [
            e
            for e in events
            if e["type"] in ("task.exited", "task.stopped") and e["task_id"] == task_id
        ]
        assert len(exits) == 1 and exits[0]["type"] == "task.exited"
    finally:
        await runner.aclose()


# ---------------------------------------------------------------------------
# thread exclusivity and steering
# ---------------------------------------------------------------------------


class _GatedFirstTurnModel(BaseChatModel):
    """One read proposal held behind an external gate, then a plain answer.

    The gate parks the FIRST model turn mid-flight, after that turn's
    steer drain has already passed: a test can enqueue a steer in exactly
    the window that must become visible at the NEXT superstep boundary.
    """

    gate: Any = None
    turn: int = 0

    @property
    def _llm_type(self) -> str:
        return "gated-first-turn"

    def bind_tools(self, tools, **kwargs):  # noqa: ARG002 - the script drives responses
        return self

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ARG002
        from langchain_core.outputs import ChatGenerationChunk

        self.turn += 1
        if self.turn == 1:
            if self.gate is not None:
                await self.gate.wait()
            chunks = streamed_turn(
                tool_calls=[_call("cg1", "read_file", path="README.md")]
            )
        else:
            chunks = streamed_turn(text="steered and done")
        for chunk in chunks:
            yield ChatGenerationChunk(message=chunk)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ARG002
        return ChatResult(generations=[ChatGeneration(message=AIMessage("unused"))])


async def test_steer_delivery_end_to_end(workspace: Path, tmp_path: Path):
    """A steer enqueued mid-run surfaces as a thread-level queued event,
    lands in the conversation at the next model turn, reports delivery
    under the run's id with a later seq, and settles its queue row."""
    db = tmp_path / "runner.db"
    gate: asyncio.Event = asyncio.Event()
    model = _GatedFirstTurnModel(gate=gate)
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "read then get steered",
            model=model,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-steer",
        )
        # wait until the first model turn holds on the gate: its drain is
        # behind us, so the steer can only be picked up by the next one
        for _ in range(500):
            if model.turn >= 1:
                break
            await asyncio.sleep(0.01)
        assert model.turn >= 1
        row = await runner.steer(handle.run_id, "also check the second line")
        gate.set()
        await runner.wait(handle.run_id)

        events = runner.replay_thread("t-steer")
        queued = _of(events, "steer.queued")
        delivered = _of(events, "steer.delivered")
        assert len(queued) == 1
        assert queued[0]["item_id"] == row["item_id"]
        assert queued[0]["run_id"] == ""  # thread-level envelope
        assert queued[0]["target_run_id"] == handle.run_id
        assert queued[0]["task"] == "also check the second line"
        assert len(delivered) == 1
        assert delivered[0]["item_id"] == row["item_id"]
        assert delivered[0]["run_id"] == handle.run_id
        assert delivered[0]["seq"] > queued[0]["seq"]
        seqs = [e["seq"] for e in events]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)

        outcome = runner.outcome(handle.run_id)
        steered = [
            m
            for m in outcome["messages"]
            if getattr(m, "id", None) == f"steer-{row['item_id']}"
        ]
        assert len(steered) == 1
        assert steered[0].content == "also check the second line"

        store = TaskQueueStore(db)
        try:
            settled = store.get(row["item_id"])
        finally:
            store.close()
        assert settled is not None
        assert settled["status"] in ("dispatched", "consumed")
    finally:
        gate.set()
        await runner.aclose()


async def test_start_run_rejects_busy_thread(workspace: Path, tmp_path: Path):
    """A second start on a thread with a live run is refused atomically;
    the thread keeps exactly one run and other threads are untouched."""
    db = tmp_path / "runner.db"
    runner = RunRunner(db)
    try:
        first = await runner.start_run(
            "slow work",
            model=_SlowAnswerModel(hold_s=8.0),
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-busy",
        )
        with pytest.raises(ThreadBusyError, match="active run"):
            await runner.start_run(
                "too eager",
                model=_SlowAnswerModel(),
                policy=PermissionPolicy(mode="yolo"),
                workspace=str(workspace),
                thread_id="t-busy",
            )
        assert runner._thread_runs == {first.run_id: "t-busy"}
        # one run per thread, not one per runner: another thread still
        # starts. Its store setup waits for the first run's snapshot event,
        # because two concurrent AsyncSqliteStore migrations on one file
        # race their version insert (a pre-existing setup window, not a
        # steering concern).
        for _ in range(500):
            if _of(runner.replay_thread("t-busy"), "snapshot.created"):
                break
            await asyncio.sleep(0.01)
        other = await runner.start_run(
            "elsewhere",
            model=StreamingFakeModel(turns=[streamed_turn(text="ok")]),
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-other",
        )
        await runner.wait(other.run_id)
        await runner.cancel(first.run_id)
    finally:
        await runner.aclose()


async def test_steer_during_approval_wait_delivered_after_resume(
    workspace: Path, tmp_path: Path
):
    """A steer parked while the run waits on approval drains as soon as
    the answered run reaches its next model turn."""
    db = tmp_path / "runner.db"
    model = StreamingFakeModel(
        turns=[
            streamed_turn(tool_calls=[_call("cw", "write_file", path="s.txt", content="s\n")]),
            streamed_turn(text="approved and steered"),
        ]
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "waits for approval",
            model=model,
            policy=PermissionPolicy(mode="default"),
            workspace=str(workspace),
            thread_id="t-steer-approval",
            approval_wait=True,
        )
        for _ in range(500):
            if _of(runner.replay_thread("t-steer-approval"), "approval.required"):
                break
            await asyncio.sleep(0.01)
        # Gate on the run ROW, not the event: the approval.required event
        # is emitted mid-stream while the interrupt superstep's checkpoint
        # write may still be draining on the async saver's worker. Steer
        # and approval submits in that window run sync SQLite writes on
        # the loop thread that can deadlock against that write until the
        # busy timeout fails them. The row flips to awaiting_approval
        # only after the stream pass has fully ended and writes settled.
        for _ in range(500):
            parked = runner.run_row(handle.run_id)
            if parked is not None and parked["status"] == "awaiting_approval":
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("run never parked on its approval wait")
        row = await runner.steer(handle.run_id, "mention the file path in the summary")
        assert await runner.submit_approval(
            handle.run_id, [{"tool_call_id": "cw", "decision": "allow"}]
        )
        await runner.wait(handle.run_id)
        assert (workspace / "s.txt").read_text(encoding="utf-8") == "s\n"

        events = runner.replay_thread("t-steer-approval")
        delivered = _of(events, "steer.delivered")
        assert delivered and delivered[0]["item_id"] == row["item_id"]
        outcome = runner.outcome(handle.run_id)
        assert any(
            getattr(m, "id", None) == f"steer-{row['item_id']}"
            for m in outcome["messages"]
        )
    finally:
        await runner.aclose()


async def test_steer_after_run_ends_is_refused(workspace: Path, tmp_path: Path):
    """Steering targets a live drain loop: a finished run and an unknown
    id are both refused, and memory mode has no queue to carry a row."""
    db = tmp_path / "runner.db"
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "quick",
            model=StreamingFakeModel(turns=[streamed_turn(text="done")]),
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-late",
        )
        await runner.wait(handle.run_id)
        with pytest.raises(SteerTargetNotActiveError, match="not active"):
            await runner.steer(handle.run_id, "too late")
        with pytest.raises(SteerTargetNotActiveError):
            await runner.steer("never-heard-of@this", "no such run")
        with pytest.raises(ValueError, match="blank"):
            await runner.steer(handle.run_id, "   ")
    finally:
        await runner.aclose()

    memory_runner = RunRunner(None)
    try:
        live = await memory_runner.start_run(
            "in memory",
            model=_SlowAnswerModel(hold_s=8.0),
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-mem",
        )
        with pytest.raises(RuntimeError, match="durable"):
            await memory_runner.steer(live.run_id, "nothing carries this")
        await memory_runner.cancel(live.run_id)
    finally:
        await memory_runner.aclose()


async def test_steer_over_the_cap_stops_the_run_and_requeues_the_rest(
    workspace: Path, tmp_path: Path
):
    """Deliveries past the ceiling are withheld, the run ends with the
    synthesized steering report, and the withheld input flips back into a
    plain queued task instead of being lost."""
    db = tmp_path / "runner.db"
    # a model that keeps proposing reads long enough for every drain
    model = StreamingFakeModel(
        turns=[
            streamed_turn(tool_calls=[_call(f"cap{i}", "read_file", path="README.md")])
            for i in range(6)
        ]
        + [streamed_turn(text="never needed")]
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "steer me a lot",
            model=model,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-cap",
        )
        rows = []
        for i in range(MAX_STEER_ROUNDS + 1):
            rows.append(await runner.steer(handle.run_id, f"adjustment {i}"))
        await runner.wait(handle.run_id)

        events = runner.replay_thread("t-cap")
        assert len(_of(events, "steer.queued")) == MAX_STEER_ROUNDS + 1
        assert len(_of(events, "steer.delivered")) == MAX_STEER_ROUNDS
        outcome = runner.outcome(handle.run_id)
        report = outcome["messages"][-1]
        assert report.additional_kwargs.get("run_termination") == "steer"

        store = TaskQueueStore(db)
        try:
            delivered = [store.get(r["item_id"]) for r in rows[:MAX_STEER_ROUNDS]]
            withheld = store.get(rows[MAX_STEER_ROUNDS]["item_id"])
        finally:
            store.close()
        assert all(r is not None and r["status"] in ("dispatched", "consumed") for r in delivered)
        assert withheld is not None
        assert withheld["kind"] == "after_run"
        assert withheld["target_run_id"] is None
        assert withheld["status"] == "pending"
        assert withheld["task"] == f"adjustment {MAX_STEER_ROUNDS}"
    finally:
        await runner.aclose()


class _CountingReadModel(BaseChatModel):
    """Proposes one read of a big file per turn, forever, counting turns.

    A test polls the counter to steer at a chosen point mid-run; the run
    itself only ends through a designed stop (budget or cap), never by
    running out of script.
    """

    path: str = "big.txt"
    turn: int = 0

    @property
    def _llm_type(self) -> str:
        return "counting-read"

    def bind_tools(self, tools, **kwargs):  # noqa: ARG002 - the script drives responses
        return self

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ARG002
        from langchain_core.outputs import ChatGenerationChunk

        self.turn += 1
        chunks = streamed_turn(
            tool_calls=[_call(f"cr{self.turn}", "read_file", path=self.path)],
            message_id=f"cr-turn-{self.turn}",
        )
        for chunk in chunks:
            yield ChatGenerationChunk(message=chunk)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ARG002
        return ChatResult(generations=[ChatGeneration(message=AIMessage("unused"))])


async def _wait_model_turn(model: _CountingReadModel, turn: int) -> None:
    """Let the run progress until the model has started its nth turn."""
    for _ in range(2_000):
        if model.turn >= turn:
            return
        await asyncio.sleep(0.001)
    raise AssertionError(f"model never reached turn {turn}")


async def test_steer_survives_compaction_delivered_exactly_once(
    workspace: Path, tmp_path: Path, monkeypatch
):
    """A steer delivered in the round whose result alone exceeds the
    compaction target: the cut would drop the message, the drain would
    re-offer the row, and every re-injection re-arms the tool-round
    budget - an unbounded loop of duplicate deliveries. Anchoring keeps
    the message in state, so the item is delivered once, reported once,
    settles as consumed, and never flips into a duplicate queued task."""
    import functools

    from alkaid.agent.graph import build_agent

    (workspace / "big.txt").write_text("b" * 4_000, encoding="utf-8")
    monkeypatch.setattr(
        "alkaid.agent.runner.build_agent",
        functools.partial(
            build_agent, context_threshold_tokens=2_000, context_target_tokens=800
        ),
    )
    db = tmp_path / "runner.db"
    model = _CountingReadModel()
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "read a lot",
            model=model,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-compact-steer",
        )
        row = await runner.steer(handle.run_id, "also grep the notes")
        outcome = await runner.wait(handle.run_id)

        events = runner.replay_thread("t-compact-steer")
        delivered = _of(events, "steer.delivered")
        assert len(delivered) == 1
        assert delivered[0]["item_id"] == row["item_id"]
        steered = [
            m
            for m in outcome["messages"]
            if getattr(m, "id", None) == f"steer-{row['item_id']}"
        ]
        assert len(steered) == 1
        assert steered[0].content == "also grep the notes"
        # the run ended by the designed budget stop, not a recursion blowup
        assert outcome.get("exception") is None
        assert outcome["messages"][-1].additional_kwargs.get("run_termination") == "budget"

        store = TaskQueueStore(db)
        try:
            settled = store.get(row["item_id"])
        finally:
            store.close()
        assert settled is not None
        assert settled["kind"] == "steer"
        assert settled["status"] == "consumed"
    finally:
        await runner.aclose()


async def test_late_steer_then_spent_budget_stops_gracefully(
    workspace: Path, tmp_path: Path
):
    """A steer arriving late re-arms the tool-round budget, so the run may
    legitimately need almost twice the base supersteps: the recursion
    backstop must not fire first - the budget report ends the run."""
    (workspace / "big.txt").write_text("b" * 200, encoding="utf-8")
    db = tmp_path / "runner.db"
    model = _CountingReadModel()
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "keep reading",
            model=model,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-late-steer",
        )
        # let the first budget arm spend most of itself, then steer
        await _wait_model_turn(model, 20)
        row = await runner.steer(handle.run_id, "one more angle")
        outcome = await runner.wait(handle.run_id)

        events = runner.replay_thread("t-late-steer")
        delivered = _of(events, "steer.delivered")
        assert len(delivered) == 1 and delivered[0]["item_id"] == row["item_id"]
        # graceful composite ending: the steer was delivered, the re-armed
        # budget then ran to its limit and the run completed with the report
        assert outcome.get("exception") is None
        report = outcome["messages"][-1]
        assert report.additional_kwargs.get("run_termination") == "budget"
        assert any(
            getattr(m, "id", None) == f"steer-{row['item_id']}"
            for m in outcome["messages"]
        )
    finally:
        await runner.aclose()


class _RecancellingStack(AsyncExitStack):
    """Delivers a second cancellation exactly at the teardown's close."""

    async def aclose(self):
        task = asyncio.current_task()
        if task is not None:
            task.cancel()
        await super().aclose()


class _ParkedSecondTurnModel(BaseChatModel):
    """One committed read round, then a model turn parked on a gate."""

    gate: Any = None
    turn: int = 0

    @property
    def _llm_type(self) -> str:
        return "parked-second-turn"

    def bind_tools(self, tools, **kwargs):  # noqa: ARG002 - the script drives responses
        return self

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ARG002
        from langchain_core.outputs import ChatGenerationChunk

        self.turn += 1
        if self.turn == 1:
            chunks = streamed_turn(
                tool_calls=[_call("p1", "read_file", path="README.md")],
                message_id="park-1",
            )
        else:
            await self.gate.wait()
            chunks = streamed_turn(text="done", message_id="park-2")
        for chunk in chunks:
            yield ChatGenerationChunk(message=chunk)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ARG002
        return ChatResult(generations=[ChatGeneration(message=AIMessage("unused"))])


async def test_settle_survives_a_second_cancellation(
    workspace: Path, tmp_path: Path, monkeypatch
):
    """A second cancel landing during the teardown's stack close must not
    skip the steering settlement: the delivered row still settles and the
    task still ends cancelled."""
    db = tmp_path / "runner.db"
    gate: asyncio.Event = asyncio.Event()
    model = _ParkedSecondTurnModel(gate=gate)
    monkeypatch.setattr(
        "alkaid.agent.runner.AsyncExitStack", _RecancellingStack
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "will be cancelled",
            model=model,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-recancel",
        )
        row = await runner.steer(handle.run_id, "delivered before the cancel")
        await _wait_turn(model, 2)
        assert await runner.cancel(handle.run_id, "test double cancel")
        assert handle.task.cancelled()

        store = TaskQueueStore(db)
        try:
            settled = store.get(row["item_id"])
        finally:
            store.close()
        assert settled is not None
        assert settled["status"] in ("dispatched", "consumed")
        events = runner.replay_thread("t-recancel")
        assert _of(events, "run.cancelled")
    finally:
        gate.set()
        await runner.aclose()


async def _wait_turn(model: _ParkedSecondTurnModel, turn: int) -> None:
    """Let the run progress until the model has started its nth turn."""
    for _ in range(2_000):
        if model.turn >= turn:
            return
        await asyncio.sleep(0.001)
    raise AssertionError(f"model never reached turn {turn}")


async def test_drive_passes_model_limits_to_build_agent(
    workspace: Path, tmp_path: Path, monkeypatch
):
    """The resolved limits reach the graph as derived threshold/target
    values and the start event as the configured window; without limits
    the historic 20k/16k defaults and a null window stay in force."""
    from alkaid.agent.context import context_budget
    from alkaid.agent.graph import build_agent
    from alkaid.config import ModelLimits, Settings

    monkeypatch.setattr(
        "alkaid.agent.runner.get_settings",
        lambda: Settings(context_window=None, max_tool_rounds=24),
    )
    captured: dict = {}
    real_build = build_agent

    def spy(model, root, **kwargs):
        captured.clear()
        captured.update(kwargs)
        return real_build(model, root, **kwargs)

    monkeypatch.setattr("alkaid.agent.runner.build_agent", spy)

    runner = RunRunner(tmp_path / "limits.db")
    try:
        limits = ModelLimits(200_000, 8_192, 0.75)
        handle = await runner.start_run(
            "context-sized run",
            model=FakeToolCallingModel(responses=[AIMessage(content="ok")]),
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-limits",
            model_limits=limits,
        )
        outcome = await runner.wait(handle.run_id)
        assert outcome.get("exception") is None
        threshold, target = context_budget(limits)
        assert captured["context_threshold_tokens"] == threshold
        assert captured["context_target_tokens"] == target
        started = _of(runner.replay_thread("t-limits"), "run.started")[0]
        assert started["context_window"] == 200_000

        handle = await runner.start_run(
            "default run",
            model=FakeToolCallingModel(responses=[AIMessage(content="ok")]),
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-limits-default",
        )
        outcome = await runner.wait(handle.run_id)
        assert outcome.get("exception") is None
        assert captured["context_threshold_tokens"] == 20_000
        assert captured["context_target_tokens"] == 16_000
        started = _of(runner.replay_thread("t-limits-default"), "run.started")[0]
        assert started["context_window"] is None
    finally:
        await runner.aclose()


async def test_recursion_limit_scales_with_max_tool_rounds(
    workspace: Path, tmp_path: Path, monkeypatch
):
    """A larger configured tool-round budget lifts the step budget with it
    (four supersteps per round plus replay headroom) and the build
    validation accepts the pair instead of refusing the raise."""
    from alkaid.agent.graph import RECURSION_LIMIT, build_agent
    from alkaid.config import Settings

    monkeypatch.setattr(
        "alkaid.agent.runner.get_settings",
        lambda: Settings(context_window=None, max_tool_rounds=40),
    )
    captured: dict = {}
    real_build = build_agent

    def spy(model, root, **kwargs):
        captured.clear()
        captured.update(kwargs)
        return real_build(model, root, **kwargs)

    monkeypatch.setattr("alkaid.agent.runner.build_agent", spy)

    runner = RunRunner(tmp_path / "rounds.db")
    try:
        handle = await runner.start_run(
            "forty rounds of headroom",
            model=FakeToolCallingModel(responses=[AIMessage(content="ok")]),
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-rounds",
        )
        outcome = await runner.wait(handle.run_id)
        assert outcome.get("exception") is None, "build_agent validation fired"
        assert captured["max_tool_rounds"] == 40
        assert captured["recursion_limit"] == max(RECURSION_LIMIT, 4 * 40 + 13)
        assert captured["recursion_limit"] >= 4 * 40 + 13
    finally:
        await runner.aclose()


async def test_subagent_custom_parts_become_events(workspace: Path, tmp_path: Path):
    """The custom branch persists progress and completion with the
    thread's seq discipline, folds the subagent's usage into the run's
    totals, and ignores payload kinds it does not know."""
    runner = RunRunner(tmp_path / "subagent-custom.db")
    try:
        run_id, tid = "r-sub-1", "t-sub-events"
        runner._consume_part(
            {
                "type": "custom",
                "data": {
                    "kind": "subagent.progress",
                    "subagent_id": "subagent-a",
                    "goal": "survey",
                    "round": 1,
                    "max_rounds": 4,
                    "detail": "read_file",
                },
            },
            run_id=run_id,
            tid=tid,
            interrupted=[],
        )
        runner._consume_part(
            {
                "type": "custom",
                "data": {
                    "kind": "subagent.completed",
                    "subagent_id": "subagent-a",
                    "goal": "survey",
                    "status": "completed",
                    "rounds_used": 1,
                    "duration_s": 0.5,
                    "usage": {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
                },
            },
            run_id=run_id,
            tid=tid,
            interrupted=[],
        )
        runner._consume_part(
            {"type": "custom", "data": {"kind": "subagent.something-new"}},
            run_id=run_id,
            tid=tid,
            interrupted=[],
        )
        events = runner.replay_run(run_id)
        assert _types(events) == ["subagent.progress", "subagent.completed"]
        progress, completed = events
        assert progress["subagent_id"] == "subagent-a"
        assert progress["round"] == 1 and progress["max_rounds"] == 4
        assert progress["detail"] == "read_file"
        assert completed["status"] == "completed"
        assert completed["rounds_used"] == 1
        assert completed["usage"]["total_tokens"] == 10
        seqs = [e["seq"] for e in events]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
        assert runner._usage_totals[run_id]["total_tokens"] == 10
    finally:
        await runner.aclose()


async def test_task_dispatch_surfaces_subagent_events(workspace: Path, tmp_path: Path):
    """A driven run that dispatches a task surfaces the subagent's
    progress and completion through the real custom stream channel, and
    the conclusion returns as the task call's own tool output."""
    model = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[_call("c1", "task", description="survey the readme")]
            ),
            streamed_turn(tool_calls=[_call("s1", "read_file", path="README.md")]),
            streamed_turn(text="surveyed: README.md:1 says 'alkaid demo readme'"),
            streamed_turn(text="research complete"),
        ]
    )
    runner = RunRunner(tmp_path / "subagent-full.db")
    try:
        handle = await runner.start_run(
            "dispatch research",
            model=model,
            workspace=str(workspace),
            thread_id="t-sub-full",
        )
        await runner.wait(handle.run_id)
        events = runner.replay_thread("t-sub-full")
        progress = _of(events, "subagent.progress")
        completed = _of(events, "subagent.completed")
        assert progress, "no subagent.progress reached the event stream"
        assert progress[0]["round"] == 1 and progress[0]["max_rounds"] == 8
        assert progress[0]["goal"] == "survey the readme"
        assert completed, "no subagent.completed reached the event stream"
        assert completed[0]["status"] == "completed"
        assert completed[0]["rounds_used"] == 1
        outputs = [e for e in _of(events, "tool.output") if e["name"] == "task"]
        assert outputs
        envelope = json.loads(outputs[0]["content"])
        assert envelope["status"] == "completed"
        assert "README.md:1" in envelope["conclusion"]
        assert "README.md" in envelope["files_consulted"]
    finally:
        await runner.aclose()


async def test_subagent_events_replay_and_usage_merge(
    workspace: Path, tmp_path: Path
):
    """Full-chain subagent accounting. One model instance serves the main
    turns and the subagent's: the run's terminal usage must be exactly the
    main turns' spend plus the subagent's own (reported once through the
    custom completion payload, never double-counted from the nested
    stream), the whole thread log keeps strict seq order, and the
    persisted replay rebuilds both event kinds."""
    main_usage_1 = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
    sub_usage_1 = {"input_tokens": 50, "output_tokens": 5, "total_tokens": 55}
    sub_usage_2 = {"input_tokens": 60, "output_tokens": 20, "total_tokens": 80}
    main_usage_2 = {"input_tokens": 200, "output_tokens": 30, "total_tokens": 230}
    model = StreamingFakeModel(
        turns=[
            _usage_turn(
                main_usage_1, "m1",
                tool_calls=[_call("c1", "task", description="survey the readme")],
            ),
            _usage_turn(
                sub_usage_1, "s1",
                tool_calls=[_call("r1", "read_file", path="README.md")],
            ),
            _usage_turn(sub_usage_2, "s2", text="surveyed: README.md:1"),
            _usage_turn(main_usage_2, "m2", text="research complete"),
        ]
    )
    runner = RunRunner(tmp_path / "subagent-usage.db")
    try:
        handle = await runner.start_run(
            "dispatch research",
            model=model,
            workspace=str(workspace),
            thread_id="t-sub-usage",
        )
        await runner.wait(handle.run_id)

        events = runner.replay_thread("t-sub-usage")
        progress = _of(events, "subagent.progress")
        completed = _of(events, "subagent.completed")
        assert progress and progress[0]["round"] >= 1
        assert completed and completed[0]["status"] == "completed"
        # the whole thread log is strictly increasing in seq
        seqs = [e["seq"] for e in events]
        assert all(later > earlier for earlier, later in zip(seqs, seqs[1:]))

        # the subagent's spend rides its completion event, summed over its
        # own two model turns
        sub_input = sub_usage_1["input_tokens"] + sub_usage_2["input_tokens"]
        assert completed[0]["usage"]["input_tokens"] == sub_input

        # the run's terminal usage is exactly main + subagent, integer for
        # integer: a nested-stream leak would double-count the subagent
        terminal = _of(events, "run.completed")
        assert terminal, "no run.completed reached the event stream"
        main_input = main_usage_1["input_tokens"] + main_usage_2["input_tokens"]
        assert terminal[0]["usage"]["input_tokens"] == main_input + sub_input

        # the persisted thread replay (reconnect source) carries both kinds
        replayed = runner.replay_thread("t-sub-usage", after=0)
        assert len(_of(replayed, "subagent.progress")) > 0
        assert len(_of(replayed, "subagent.completed")) > 0
    finally:
        await runner.aclose()


async def test_subagent_progress_usage_folds_each_spend_once(tmp_path: Path):
    """Progress and completion payloads both carry the subagent's
    cumulative spend: the run's totals grow only by each newly reported
    part, so rounds never double-count and the final figure folds
    nothing twice."""
    runner = RunRunner(tmp_path / "subagent-fold.db")
    try:
        run_id, tid = "r-sub-fold", "t-sub-fold"

        def _progress(cumulative: dict) -> None:
            runner._consume_part(
                {
                    "type": "custom",
                    "data": {
                        "kind": "subagent.progress",
                        "subagent_id": "subagent-a",
                        "goal": "survey",
                        "round": 1,
                        "max_rounds": 4,
                        "detail": "read_file",
                        "usage_total": cumulative,
                    },
                },
                run_id=run_id,
                tid=tid,
                interrupted=[],
            )

        _progress({"input_tokens": 40, "output_tokens": 15, "total_tokens": 55})
        _progress({"input_tokens": 100, "output_tokens": 35, "total_tokens": 135})
        runner._consume_part(
            {
                "type": "custom",
                "data": {
                    "kind": "subagent.completed",
                    "subagent_id": "subagent-a",
                    "goal": "survey",
                    "status": "completed",
                    "rounds_used": 2,
                    "duration_s": 1.0,
                    "usage": {
                        "input_tokens": 100,
                        "output_tokens": 35,
                        "total_tokens": 135,
                    },
                },
            },
            run_id=run_id,
            tid=tid,
            interrupted=[],
        )
        folded = runner._usage_totals[run_id]
        assert folded["total_tokens"] == 135  # 55, plus 80 newly reported
        assert folded["input_tokens"] == 100  # the completion adds nothing
        events = runner.replay_run(run_id)
        progresses = _of(events, "subagent.progress")
        assert progresses[0]["usage_total"]["total_tokens"] == 55
        assert _of(events, "subagent.completed")[0]["usage"]["total_tokens"] == 135
    finally:
        await runner.aclose()


class _PacedTurnModel(BaseChatModel):
    """Streams one scripted turn per call after a short pause.

    The pause hands the event loop to the runner's stream consumer
    between subagent rounds, so each progress payload is folded into the
    run's totals before the next round's budget gate runs - production
    ordering, made deterministic for a test.
    """

    turns: list[AIMessageChunk] = []

    @property
    def _llm_type(self) -> str:
        return "paced-turn"

    def bind_tools(self, tools, **kwargs):  # the script drives responses
        return self

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        await asyncio.sleep(0.02)
        turn = self.turns.pop(0) if self.turns else AIMessageChunk(content="")
        yield ChatGenerationChunk(message=turn)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise AssertionError("a paced model is only ever streamed")


async def test_subagent_inflight_spend_reaches_budget_gate(
    workspace: Path, tmp_path: Path
):
    """A low token ceiling stops the subagent mid-run: each round's
    progress payload folds cumulative spend into the run's totals while
    the executor is still running, so the budget gate the subagent's own
    graph asks at the next round boundary sees the delegated spend
    instead of a total frozen at dispatch (which would let every scripted
    round run and report plain completion)."""
    def _turn(usage: dict, call: dict | None = None) -> AIMessageChunk:
        return AIMessageChunk(
            content="", tool_calls=[call] if call else [], usage_metadata=usage
        )

    model = _PacedTurnModel(
        turns=[
            _turn(
                {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
                _call("c1", "task", description="survey the readme"),
            ),
            *[
                _turn(
                    {"input_tokens": 150, "output_tokens": 50, "total_tokens": 200},
                    # one distinct call id per scripted round: the intent
                    # journal treats a repeated id as a double execution
                    _call(f"sr_{index}", "read_file", path="README.md"),
                )
                for index in range(6)
            ],
            AIMessageChunk(content="unused final"),
        ]
    )
    runner = RunRunner(tmp_path / "subagent-gate.db")
    try:
        handle = await runner.start_run(
            "dispatch research",
            model=model,
            workspace=str(workspace),
            thread_id="t-sub-gate",
            budget={"max_total_tokens": 400},
        )
        await runner.wait(handle.run_id)
        events = runner.replay_thread("t-sub-gate")
        outputs = [e for e in _of(events, "tool.output") if e["name"] == "task"]
        assert outputs, "the task call never returned"
        envelope = json.loads(outputs[0]["content"])
        assert envelope["status"] == "budget_stopped"
        assert 2 <= envelope["rounds_used"] <= 3
        assert "token/cost budget" in envelope["conclusion"]
        progresses = _of(events, "subagent.progress")
        assert [p["usage_total"]["total_tokens"] for p in progresses] == [
            200 * (index + 1) for index in range(len(progresses))
        ]

        # every subagent turn counted exactly once: the main turn plus the
        # rounds that actually ran, through progress folds and completion
        terminal = _of(events, "run.completed")
        assert terminal, "no run.completed reached the event stream"
        assert (
            terminal[0]["usage"]["total_tokens"]
            == 110 + 200 * envelope["rounds_used"]
        )
    finally:
        await runner.aclose()


# ---------------------------------------------------------------------------
# workspace override (worktree isolation)
# ---------------------------------------------------------------------------


class _PromptCapturingModel(StreamingFakeModel):
    """Records every prompt it is handed, then plays its scripted turns."""

    captured: list[list[BaseMessage]] = []

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ):
        self.captured.append(list(messages))
        return super()._stream(messages, stop, run_manager, **kwargs)


@pytest.mark.skipif(shutil.which("git") is None, reason="git executable not on PATH")
async def test_base_workspace_override_keys_tools_threads_and_memory(
    tmp_path: Path,
):
    """A run with a workspace override executes its tools inside the
    worktree while every durable key - the thread registry row, the
    project-memory namespace, the run snapshot - stays bound to the base
    workspace."""
    import subprocess

    from alkaid.agent.memory import project_namespace, upsert_memory
    from alkaid.runtime.snapshots import SnapshotStore
    from alkaid.runtime.storage import ThreadRegistry, open_store
    from alkaid.runtime.worktree import WorktreeManager

    def _git(repo: Path, *argv: str) -> None:
        cp = subprocess.run(
            ["git", "-c", "user.email=w@w", "-c", "user.name=w",
             "-c", "commit.gpgsign=false", *argv],
            cwd=str(repo), capture_output=True, timeout=60,
        )
        assert cp.returncode == 0, cp.stderr.decode("utf-8", "replace")

    base = tmp_path / "proj"
    base.mkdir()
    _git(base, "init", "-q", "-b", "main")
    (base / "README.md").write_bytes(b"alkaid demo readme\nsecond line\n")
    _git(base, "add", "README.md")
    _git(base, "commit", "-q", "-m", "init")

    db = tmp_path / "iso.db"
    async with open_store(db) as seed_store:
        await upsert_memory(
            seed_store,
            project_namespace(str(base.resolve())),
            "convention",
            "always answer in haiku",
        )

    info = WorktreeManager().create(base)
    worktree_root = Path(info["worktree_path"])

    model = _PromptCapturingModel(
        turns=[
            streamed_turn(
                tool_calls=[_call("iw", "write_file", path="isolated.txt", content="only here\n")]
            ),
            streamed_turn(text="written inside the worktree"),
        ]
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "write in isolation",
            model=model,
            policy=PermissionPolicy(mode="accept-edits"),
            workspace=str(worktree_root),
            base_workspace=str(base),
            thread_id="t-iso",
        )
        await runner.wait(handle.run_id)

        # the tool root was the worktree: the file exists there and not in base
        assert (worktree_root / "isolated.txt").read_text(encoding="utf-8") == "only here\n"
        assert not (base / "isolated.txt").exists()

        # the thread registry row keys to the base workspace
        registry = ThreadRegistry(db)
        try:
            stored = registry.workspace_for("t-iso")
        finally:
            registry.close()
        assert stored == str(base.resolve())

        # the project memory rode the system prompt from the BASE key; a
        # worktree-keyed namespace would have injected nothing
        system_texts = [
            message.content
            for prompt in model.captured
            for message in prompt
            if isinstance(message, SystemMessage)
        ]
        assert any("always answer in haiku" in text for text in system_texts)

        # the run snapshot was taken of the BASE workspace: its rollback
        # scope is the shared tree, not the disposable worktree (the
        # store keys the row normcased)
        snapshots = SnapshotStore(db)
        try:
            rows = snapshots.list_for_thread("t-iso")
        finally:
            snapshots.close()
        assert rows and all(
            row["workspace"] == os.path.normcase(str(base.resolve())) for row in rows
        )
    finally:
        await runner.aclose()

