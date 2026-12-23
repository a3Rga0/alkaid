"""The runner: stream consumption turned into the run event protocol.

One durable runner drives the real graph with a streaming fake model;
the assertions pin the event vocabulary end to end - order, sequence
discipline, the tool-fact single-report rule (the same ToolMessage
reaches the stream up to three times), approval answering across the
waiter, failure recording, and replay from a cursor.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from alkaid.agent.runner import RunRunner
from alkaid.permissions.policy import PermissionPolicy
from fakes import StreamingFakeModel, streamed_turn


def _call(call_id: str, name: str, **args: object) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _types(events: list[dict]) -> list[str]:
    return [e["type"] for e in events]


def _of(events: list[dict], etype: str) -> list[dict]:
    return [e for e in events if e["type"] == etype]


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
