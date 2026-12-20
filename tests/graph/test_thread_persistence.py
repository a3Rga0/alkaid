"""Threads that survive process boundaries: approval restart, isolation,
and the run entry point's resume decisions.

The approval scenario spans two child processes: one leaves the thread
paused at an approval interrupt (the "process ended while approval was
pending" shape), the next answers it and completes the work exactly once.

The remaining scenarios drive ``run_task`` with a session database: two
threads sharing the file stay fully separate, a crashed run is replayed
before the new task is submitted, a pending approval is answered before
it, and a thread that belongs to a different workspace is refused.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from alkaid.agent.graph import build_agent
from alkaid.agent.run_once import run_task
from alkaid.permissions.policy import PermissionPolicy
from alkaid.runtime.storage import (
    BridgeSqliteSaver,
    SqliteIntentLedger,
    ThreadRegistry,
)
from fakes import FakeToolCallingModel

DRIVER = Path(__file__).parent / "persistence_driver.py"


def _spawn(
    phase: str, db: Path, ws: Path, thread: str, **extra: str
) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable, str(DRIVER),
        "--phase", phase, "--db", str(db),
        "--workspace", str(ws), "--thread", thread,
    ]
    for key, value in extra.items():
        cmd += [f"--{key.replace('_', '-')}", value]
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=120,
        encoding="utf-8", errors="replace",
    )


def _stdout_value(proc: subprocess.CompletedProcess, key: str) -> str:
    for line in proc.stdout.splitlines():
        if line.startswith(f"{key}="):
            return line.split("=", 1)[1]
    return ""


def _outcome(ws: Path) -> dict:
    return json.loads((ws / "outcome.json").read_text(encoding="utf-8"))


def _write_model(final_text: str, path: str, content: str) -> FakeToolCallingModel:
    return FakeToolCallingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"path": path, "content": content},
                        "id": "call_w",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(final_text),
        ]
    )


def _allow_all(payloads: list[dict]) -> list[dict]:
    return [
        {"tool_call_id": call["tool_call_id"], "decision": "allow", "remember": False}
        for payload in payloads
        for call in payload.get("calls", [])
    ]


async def test_pending_approval_survives_a_process_restart(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    db = tmp_path / "approval.db"
    thread = "approval-restart"

    first = _spawn("ask", db, ws, thread)
    assert first.returncode == 0, first.stderr[-800:]
    first_id = _stdout_value(first, "INTERRUPT_ID")
    assert first_id, "the paused thread must expose its interrupt id"
    assert _stdout_value(first, "PENDING_CALLS") == "call_w"
    assert not (ws / "approved.txt").exists()  # nothing ran without approval

    second = _spawn("resume", db, ws, thread)
    assert second.returncode == 0, second.stderr[-800:]
    assert _stdout_value(second, "INTERRUPT_ID") == first_id  # byte-stable
    assert (ws / "approved.txt").read_text(encoding="utf-8") == "approved line\n"
    outcome = _outcome(ws)
    assert outcome["next"] == []
    tools = [m for m in outcome["messages"] if m["type"] == "ToolMessage"]
    assert len(tools) == 1 and tools[0]["status"] == "success"

    ledger = SqliteIntentLedger(db)
    try:
        assert ledger.lookup(thread, "call_w").status == "done"
    finally:
        ledger.close()


async def test_threads_sharing_a_database_stay_isolated(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    db = tmp_path / "isolation.db"

    for thread, marker in (("A", "alpha"), ("B", "beta")):
        outcome = await run_task(
            f"write the {marker} note",
            workspace=str(ws),
            model=_write_model(f"done-{marker}", f"{marker}.txt", f"{marker}\n"),
            policy=PermissionPolicy(mode="accept-edits"),
            thread_id=thread,
            db_path=str(db),
        )
        texts = [m.content for m in outcome["messages"] if isinstance(m, AIMessage)]
        assert f"done-{marker}" in texts

    registry = ThreadRegistry(db)
    try:
        listed = {row.thread_id: row for row in registry.list_threads()}
        assert set(listed) == {"A", "B"}
        assert listed["A"].workspace == str(ws.resolve())
    finally:
        registry.close()

    # each thread's ledger holds its own call; same id, different threads
    ledger = SqliteIntentLedger(db)
    try:
        assert ledger.lookup("A", "call_w").status == "done"
        assert ledger.lookup("B", "call_w").status == "done"
        assert (ws / "alpha.txt").read_text(encoding="utf-8") == "alpha\n"
        assert (ws / "beta.txt").read_text(encoding="utf-8") == "beta\n"
    finally:
        ledger.close()


async def test_run_task_replays_an_unfinished_run_before_the_new_task(tmp_path: Path):
    """A crashed run is replayed first (the journal decides what may run
    again); only then is the new task submitted as the next turn."""
    ws = tmp_path / "ws"
    ws.mkdir()
    db = tmp_path / "unfinished.db"
    thread = "unfinished"

    crash = subprocess.run(
        [
            sys.executable, str(DRIVER),
            "--phase", "crash", "--db", str(db),
            "--workspace", str(ws), "--thread", thread,
            "--crash-point", "after_enter",
        ],
        capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace",
    )
    assert crash.returncode != 0

    outcome = await run_task(
        "continue the work",
        workspace=str(ws),
        model=FakeToolCallingModel(
            responses=[AIMessage("uncertain acknowledged"), AIMessage("continued")]
        ),
        policy=PermissionPolicy(mode="accept-edits"),
        thread_id=thread,
        db_path=str(db),
    )
    contents = [getattr(m, "content", "") for m in outcome["messages"]]
    assert any("EXECUTION_UNCERTAIN" in str(c) for c in contents)
    humans = [m.content for m in outcome["messages"] if isinstance(m, HumanMessage)]
    assert humans == ["go", "continue the work"]
    assert "continued" in contents
    # the refused call's effect never happened, and nothing re-ran it
    assert not (ws / "out.txt").exists()
    ledger = SqliteIntentLedger(db)
    try:
        assert ledger.lookup(thread, "call_c").status == "running"  # tombstone
    finally:
        ledger.close()


async def test_run_task_answers_a_pending_approval_first(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    db = tmp_path / "pending.db"
    thread = "pending"

    seeded = _spawn("ask", db, ws, thread)
    assert seeded.returncode == 0, seeded.stderr[-800:]

    outcome = await run_task(
        "after the approval",
        workspace=str(ws),
        model=FakeToolCallingModel(
            responses=[AIMessage("approval answered"), AIMessage("task done")]
        ),
        approval_prompt=_allow_all,
        thread_id=thread,
        db_path=str(db),
    )
    contents = [getattr(m, "content", "") for m in outcome["messages"]]
    assert "approval answered" in contents
    assert "task done" in contents
    humans = [m.content for m in outcome["messages"] if isinstance(m, HumanMessage)]
    assert humans == ["please write", "after the approval"]
    # the approved write ran exactly once across both processes
    assert (ws / "approved.txt").read_text(encoding="utf-8") == "approved line\n"
    ledger = SqliteIntentLedger(db)
    try:
        records = ledger.records(thread)
        assert [r.status for r in records] == ["done"]
    finally:
        ledger.close()


async def test_run_task_refuses_a_thread_from_another_workspace(tmp_path: Path):
    db = tmp_path / "guard.db"
    ws_a = tmp_path / "ws-a"
    ws_b = tmp_path / "ws-b"
    ws_a.mkdir()
    ws_b.mkdir()

    await run_task(
        "task in workspace A",
        workspace=str(ws_a),
        model=FakeToolCallingModel(responses=[AIMessage("a done")]),
        thread_id="w1",
        db_path=str(db),
    )
    with pytest.raises(ValueError, match="belongs to workspace"):
        await run_task(
            "task in workspace B",
            workspace=str(ws_b),
            model=FakeToolCallingModel(responses=[AIMessage("b done")]),
            thread_id="w1",
            db_path=str(db),
        )


async def test_a_finished_thread_appends_the_next_task(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    db = tmp_path / "append.db"
    thread = "append"

    await run_task(
        "first task",
        workspace=str(ws),
        model=FakeToolCallingModel(responses=[AIMessage("first done")]),
        thread_id=thread,
        db_path=str(db),
    )
    outcome = await run_task(
        "second task",
        workspace=str(ws),
        model=FakeToolCallingModel(responses=[AIMessage("second done")]),
        thread_id=thread,
        db_path=str(db),
    )
    contents = [getattr(m, "content", "") for m in outcome["messages"]]
    humans = [m.content for m in outcome["messages"] if isinstance(m, HumanMessage)]
    assert humans == ["first task", "second task"]
    assert "second done" in contents
    registry = ThreadRegistry(db)
    try:
        rows = registry.list_threads()
        assert len(rows) == 1
        assert rows[0].title == "first task"  # first title stands
    finally:
        registry.close()


async def test_a_finished_thread_replayed_with_no_input_is_a_noop(tmp_path: Path):
    """Streaming no input to a completed thread must neither error nor
    re-run anything: the decision tree relies on this to send new work as
    a message instead of a resume."""
    ws = tmp_path / "ws"
    ws.mkdir()
    db = tmp_path / "noop.db"
    thread = "noop"

    first = await run_task(
        "only task",
        workspace=str(ws),
        model=FakeToolCallingModel(responses=[AIMessage("all done")]),
        thread_id=thread,
        db_path=str(db),
    )
    saver = BridgeSqliteSaver(sqlite3.connect(str(db), check_same_thread=False))
    try:
        graph = build_agent(
            FakeToolCallingModel(responses=[AIMessage("never reached")]),
            ws,
            policy=PermissionPolicy(mode="yolo"),
            checkpointer=saver,
        )
        config = {"recursion_limit": 40, "configurable": {"thread_id": thread}}
        chunks = []
        async for chunk in graph.astream(None, config, stream_mode="updates"):
            chunks.append(chunk)
        assert chunks == []
        snapshot = graph.get_state(config)
        assert snapshot.next == ()
        assert len(snapshot.values["messages"]) == len(first["messages"])
    finally:
        saver.close()


async def test_unanswered_pending_approval_is_refused_not_run(
    tmp_path: Path, caplog
):
    """A non-interactive resume of a pending approval denies the ask
    under the default rule table and never executes the write."""
    ws = tmp_path / "ws"
    ws.mkdir()
    db = tmp_path / "unanswered.db"
    thread = "unanswered"

    seeded = _spawn("ask", db, ws, thread)
    assert seeded.returncode == 0, seeded.stderr[-800:]

    with caplog.at_level(logging.INFO, logger="alkaid.run_once"):
        outcome = await run_task(
            "try again without an approver",
            workspace=str(ws),
            model=FakeToolCallingModel(responses=[AIMessage("denied, acknowledged")]),
            thread_id=thread,
            db_path=str(db),
        )
    contents = [getattr(m, "content", "") for m in outcome["messages"]]
    assert any("PERMISSION_DENIED" in str(c) for c in contents)
    assert "denied, acknowledged" in contents
    assert not (ws / "approved.txt").exists()
    humans = [m.content for m in outcome["messages"] if isinstance(m, HumanMessage)]
    assert humans == ["please write", "try again without an approver"]
    resume_events = [
        r.event for r in caplog.records if r.event.get("type") == "run.resume"
    ]
    assert resume_events and resume_events[0]["reason"] == "approval_pending_unanswered"


async def test_crash_between_the_approval_answer_and_the_effect(tmp_path: Path):
    """The M4 approval loop meets the crash protocol: a run that dies
    after the human allowed the call but before its effect replays the
    executor, where the unfinished claim is honestly refused."""
    ws = tmp_path / "ws"
    ws.mkdir()
    db = tmp_path / "approval-crash.db"
    thread = "approval-crash"

    seeded = _spawn("ask", db, ws, thread)
    assert seeded.returncode == 0, seeded.stderr[-800:]

    crash = _spawn("resume", db, ws, thread, crash_point="after_enter")
    assert crash.returncode != 0
    ledger = SqliteIntentLedger(db)
    try:
        assert ledger.lookup(thread, "call_w").status == "running"
    finally:
        ledger.close()

    replay = _spawn("replay", db, ws, thread)
    assert replay.returncode == 0, replay.stderr[-800:]
    outcome = _outcome(ws)
    tools = [m for m in outcome["messages"] if m["type"] == "ToolMessage"]
    assert len(tools) == 1
    assert tools[0]["status"] == "error"
    assert "EXECUTION_UNCERTAIN" in tools[0]["content"]
    assert not (ws / "approved.txt").exists()
    ledger = SqliteIntentLedger(db)
    try:
        assert ledger.lookup(thread, "call_w").status == "running"  # tombstone
    finally:
        ledger.close()
