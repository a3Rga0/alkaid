"""The run event store: sequence discipline, replay cursors, run records."""

from __future__ import annotations

from pathlib import Path

from alkaid.agent.events import (
    RUN_STATUS_COMPLETED,
    EventStore,
    RunCompleted,
    RunStarted,
    ToolOutput,
)


def _store(tmp_path: Path) -> EventStore:
    return EventStore(tmp_path / "events.db")


def test_append_assigns_thread_scoped_monotonic_seq(tmp_path: Path):
    store = _store(tmp_path)
    try:
        store.create_run("r1", "t1", "first")
        store.create_run("r2", "t1", "second")
        one = store.append(RunStarted(run_id="r1", thread_id="t1", task="first"))
        two = store.append(ToolOutput(run_id="r2", thread_id="t1", tool_call_id="c1"))
        three = store.append(RunCompleted(run_id="r2", thread_id="t1"))
        assert (one.seq, two.seq, three.seq) == (1, 2, 3)
        # a later run of the same thread continues the thread's count
        store.create_run("r3", "t1", "third")
        four = store.append(RunStarted(run_id="r3", thread_id="t1"))
        assert four.seq == 4
    finally:
        store.close()


def test_replay_cursors_cover_runs_and_threads(tmp_path: Path):
    store = _store(tmp_path)
    try:
        for run in ("r1", "r2"):
            store.create_run(run, "t1", f"task {run}")
        store.append(RunStarted(run_id="r1", thread_id="t1"))
        store.append(ToolOutput(run_id="r1", thread_id="t1", tool_call_id="c1"))
        store.append(RunCompleted(run_id="r1", thread_id="t1"))
        store.append(RunStarted(run_id="r2", thread_id="t1"))

        full = store.events_for_thread("t1")
        assert [e["type"] for e in full] == [
            "run.started", "tool.output", "run.completed", "run.started",
        ]
        assert [e["seq"] for e in full] == [1, 2, 3, 4]

        after_two = store.events_for_thread("t1", after=2)
        assert [e["run_id"] for e in after_two] == ["r1", "r2"]

        only_r2 = store.events_for_run("r2")
        assert [e["seq"] for e in only_r2] == [4]

        assert store.events_for_thread("missing") == []
    finally:
        store.close()


def test_run_status_transitions_stamp_the_end(tmp_path: Path):
    store = _store(tmp_path)
    try:
        store.create_run("r1", "t1", "task")
        store.set_run_status("r1", "awaiting_approval")
        row = store.run_row("r1")
        assert row["status"] == "awaiting_approval" and row["ended_at"] is None
        store.set_run_status("r1", RUN_STATUS_COMPLETED)
        row = store.run_row("r1")
        assert row["status"] == "completed" and row["ended_at"] is not None
        assert store.run_row("nope") is None
        assert [r["run_id"] for r in store.runs_for_thread("t1")] == ["r1"]
    finally:
        store.close()


def test_sse_shape_round_trips_through_json(tmp_path: Path):
    import json

    store = _store(tmp_path)
    try:
        store.create_run("r1", "t1", "task")
        event = store.append(RunStarted(run_id="r1", thread_id="t1", task="task"))
        wire = event.sse()
        assert wire["event"] == "run.started"
        payload = json.loads(wire["data"])
        assert payload["seq"] == 1 and payload["thread_id"] == "t1"
    finally:
        store.close()
