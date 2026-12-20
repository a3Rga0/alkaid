"""Crash injection at the three journal points, resumed cross-process.

Each scenario runs the real graph in a child process that dies hard
(``os._exit``, no unwinding) at one point of the claim-then-execute
protocol, then a second child process replays the thread with no input.
The durable journal decides what the replay may do, and the observable
side effect (an appended line) pins at-most-once:

  before_enter - no claim row exists: the replay executes safely, once
  after_enter  - a claim row with no outcome: the replay refuses to run
                 and reports EXECUTION_UNCERTAIN
  after_done   - a recorded outcome: the replay reuses it, no re-run

The mixed-batch scenario crashes after the first call of a two-call
batch completed: its recorded result is reused while the second call,
claimed but never resolved, is honestly refused.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from alkaid.runtime.storage import SqliteIntentLedger

DRIVER = Path(__file__).parent / "persistence_driver.py"

POINT_EXPECTATIONS = {
    "before_enter": {"crash_status": None, "crash_lines": 0, "replay_lines": 1},
    "after_enter": {"crash_status": "running", "crash_lines": 0, "replay_lines": 0},
    "after_done": {"crash_status": "done", "crash_lines": 1, "replay_lines": 1},
}


def _spawn(phase: str, db: Path, ws: Path, thread: str, **extra: str):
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


def _effect_lines(effect_file: Path) -> list[str]:
    if not effect_file.exists():
        return []
    return effect_file.read_text(encoding="utf-8").splitlines()


def _outcome(ws: Path) -> dict:
    return json.loads((ws / "outcome.json").read_text(encoding="utf-8"))


def _tool_messages(outcome: dict) -> list[dict]:
    return [m for m in outcome["messages"] if m["type"] == "ToolMessage"]


@pytest.mark.parametrize("point", list(POINT_EXPECTATIONS))
def test_three_point_crash_injection(point: str, tmp_path: Path):
    """At-most-once holds at every injection point of the protocol."""
    want = POINT_EXPECTATIONS[point]
    ws = tmp_path / "ws"
    ws.mkdir()
    db = tmp_path / "crash.db"
    thread = f"crash-{point}"

    crash = _spawn("crash", db, ws, thread, crash_point=point)
    assert crash.returncode != 0, f"child should die hard, got rc={crash.returncode}"
    assert "CRASH_MISSED" not in crash.stdout

    ledger = SqliteIntentLedger(db)
    try:
        record = ledger.lookup(thread, "call_c")
        assert (record.status if record else None) == want["crash_status"]
    finally:
        ledger.close()
    assert len(_effect_lines(ws / "out.txt")) == want["crash_lines"]

    replay = _spawn("replay", db, ws, thread)
    assert replay.returncode == 0, replay.stderr[-800:]

    outcome = _outcome(ws)
    assert outcome["next"] == []
    tools = _tool_messages(outcome)
    assert len(tools) == 1

    ledger = SqliteIntentLedger(db)
    try:
        record = ledger.lookup(thread, "call_c")
        if point == "before_enter":
            # the replay executed the call once and recorded its outcome
            assert record is not None and record.status == "done"
            assert tools[0]["status"] == "success"
            assert "EXECUTION_UNCERTAIN" not in tools[0]["content"]
        elif point == "after_enter":
            # refused as uncertain; the unfinished claim stays as a tombstone
            assert record is not None and record.status == "running"
            assert tools[0]["status"] == "error"
            assert "EXECUTION_UNCERTAIN" in tools[0]["content"]
        else:
            # the recorded outcome was reused verbatim, nothing re-ran
            assert record is not None and record.status == "done"
            assert tools[0]["status"] == "success"
            assert tools[0]["content"] == record.content
    finally:
        ledger.close()
    assert len(_effect_lines(ws / "out.txt")) == want["replay_lines"]


def test_mixed_batch_crash_reuses_done_and_refuses_unresolved(tmp_path: Path):
    """Two calls in one batch: the completed one is reused on replay, the
    claimed-but-unresolved one is refused as uncertain; neither re-runs.

    Determinism: each command appends first and sleeps afterwards, so both
    appends land before the crash fires (after the first call's done
    commits), and neither command returns before it - the crash leaves a
    fully ordered done/running pair and a file with exactly one line
    from each call.
    """
    ws = tmp_path / "ws"
    ws.mkdir()
    db = tmp_path / "mixed.db"
    thread = "crash-mixed"

    crash = _spawn("crash", db, ws, thread, crash_point="after_done", crash_call="call_a")
    assert crash.returncode != 0

    ledger = SqliteIntentLedger(db)
    try:
        assert ledger.lookup(thread, "call_a").status == "done"
        assert ledger.lookup(thread, "call_b").status == "running"
    finally:
        ledger.close()
    assert _effect_lines(ws / "out-a.txt") == ["a-line"]
    assert _effect_lines(ws / "out-b.txt") == ["b-line"]

    replay = _spawn("replay", db, ws, thread)
    assert replay.returncode == 0, replay.stderr[-800:]
    outcome = _outcome(ws)
    tools = {m["tool_call_id"]: m for m in _tool_messages(outcome)}

    ledger = SqliteIntentLedger(db)
    try:
        done = ledger.lookup(thread, "call_a")
        assert tools["call_a"]["status"] == "success"
        assert tools["call_a"]["content"] == done.content  # reused, not re-run
        assert tools["call_b"]["status"] == "error"
        assert "EXECUTION_UNCERTAIN" in tools["call_b"]["content"]
        assert ledger.lookup(thread, "call_b").status == "running"  # tombstone
    finally:
        ledger.close()
    # the reused call never appends again; the refused call never ran again
    assert _effect_lines(ws / "out-a.txt") == ["a-line"]
    assert _effect_lines(ws / "out-b.txt") == ["b-line"]
