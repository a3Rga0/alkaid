"""The run event protocol: the event vocabulary a run reports, and the
SQLite store where events persist for replay and reconnection.

One event model per reported fact, a shared envelope (``seq`` / ``run_id``
/ ``thread_id`` / ``ts``), and a discriminator (``type``) that doubles as
the SSE event name. ``seq`` is thread-scoped and assigned by the store at
append time: a run continues its thread's sequence (an approval resume
keeps the same ``run_id`` and picks up at ``max(seq) + 1``), so a client
that reconnects with a single ``after=<seq>`` cursor never sees a gap or
a repeat, whatever runs produced the events it missed.

Event producers map one-to-one onto stream sources: token deltas and tool
lifecycles come from the graph stream, run-level bookkeeping is
synthesized by the runner. The same ToolMessage can surface in up to
three stream parts; tool facts are reported once, from the tools-mode
lifecycle events.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from alkaid.runtime.storage import _connect

RUN_STARTED = "run.started"
MESSAGE_DELTA = "message.delta"
TOOL_PROPOSED = "tool.proposed"
APPROVAL_REQUIRED = "approval.required"
TOOL_STARTED = "tool.started"
TOOL_OUTPUT = "tool.output"
FILE_CHANGED = "file.changed"
TODO_UPDATED = "todo.updated"
RUN_COMPLETED = "run.completed"
RUN_FAILED = "run.failed"
RUN_CANCELLED = "run.cancelled"

RUN_STATUS_RUNNING = "running"
RUN_STATUS_AWAITING_APPROVAL = "awaiting_approval"
RUN_STATUS_COMPLETED = "completed"
RUN_STATUS_FAILED = "failed"
RUN_STATUS_CANCELLED = "cancelled"
RUN_STATUS_REFUSED = "refused"

_RUNS_DDL = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY,
  thread_id TEXT NOT NULL,
  task TEXT NOT NULL,
  status TEXT NOT NULL,
  created_at REAL NOT NULL,
  ended_at REAL
);
"""

_EVENTS_DDL = """
CREATE TABLE IF NOT EXISTS run_events (
  thread_id TEXT NOT NULL,
  seq INTEGER NOT NULL,
  run_id TEXT NOT NULL,
  type TEXT NOT NULL,
  payload TEXT NOT NULL,
  ts REAL NOT NULL,
  PRIMARY KEY (thread_id, seq)
);
"""


def jsonable(value: Any) -> Any:
    """Best-effort JSON shapes for event payloads.

    Anything the JSON encoder refuses falls back to its repr, so turning
    an event never fails the operation it observes.
    """
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return repr(value)


class RunEvent(BaseModel):
    """The envelope every event shares; ``type`` selects the payload."""

    seq: int = 0
    run_id: str
    thread_id: str
    ts: float = Field(default_factory=time.time)

    def sse(self) -> dict:
        """The wire shape: event name plus the JSON-ready payload."""
        return {"event": self.type, "data": json.dumps(self.model_dump(), ensure_ascii=False)}


class RunStarted(RunEvent):
    type: Literal["run.started"] = RUN_STARTED
    task: str = ""
    model: str | None = None
    permission_mode: str = "default"


class MessageDelta(RunEvent):
    type: Literal["message.delta"] = MESSAGE_DELTA
    message_id: str | None = None
    delta_text: str = ""
    thinking_text: str = ""
    tool_call_chunks: list[dict] = Field(default_factory=list)
    chunk_position: str | None = None
    usage: dict | None = None


class ToolProposed(RunEvent):
    type: Literal["tool.proposed"] = TOOL_PROPOSED
    tool_call_id: str
    name: str
    args: dict = Field(default_factory=dict)


class ApprovalRequired(RunEvent):
    type: Literal["approval.required"] = APPROVAL_REQUIRED
    interrupt_id: str = ""
    calls: list[dict] = Field(default_factory=list)


class ToolStarted(RunEvent):
    type: Literal["tool.started"] = TOOL_STARTED
    tool_call_id: str
    name: str
    input: dict | None = None


class ToolOutput(RunEvent):
    type: Literal["tool.output"] = TOOL_OUTPUT
    tool_call_id: str
    name: str = ""
    status: str = "success"
    content: str = ""


class FileChanged(RunEvent):
    type: Literal["file.changed"] = FILE_CHANGED
    path: str
    action: str = ""
    diff: str | None = None
    diff_truncated: bool = False


class TodoUpdated(RunEvent):
    type: Literal["todo.updated"] = TODO_UPDATED
    todos: list[dict] = Field(default_factory=list)
    count: int = 0


class RunCompleted(RunEvent):
    type: Literal["run.completed"] = RUN_COMPLETED
    message_count: int = 0
    duration_s: float = 0.0
    final_text: str = ""
    usage: dict | None = None


class RunFailed(RunEvent):
    type: Literal["run.failed"] = RUN_FAILED
    error: str = ""


class RunCancelled(RunEvent):
    type: Literal["run.cancelled"] = RUN_CANCELLED
    reason: str = ""


class EventStore:
    """Durable home for runs and their events, written by the runner.

    One connection, one writer (the runner task), the same connect
    discipline as the journal and registry. Sequence numbers are
    thread-scoped: the next event of a thread takes ``max(seq) + 1``,
    which is what lets an approval resume continue the same run without
    restarting the count and a reconnect pick up with one cursor.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.conn = _connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_RUNS_DDL)
        self.conn.executescript(_EVENTS_DDL)
        self.conn.commit()

    def close(self) -> None:
        """Close this store's connection."""
        self.conn.close()

    def create_run(self, run_id: str, thread_id: str, task: str) -> None:
        """Record a run in the running state."""
        self.conn.execute(
            "INSERT INTO runs (run_id, thread_id, task, status, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (run_id, thread_id, task, RUN_STATUS_RUNNING, time.time()),
        )
        self.conn.commit()

    def set_run_status(self, run_id: str, status: str) -> None:
        """Update a run's lifecycle status, stamping the end when terminal."""
        ended = time.time() if status in (
            RUN_STATUS_COMPLETED, RUN_STATUS_FAILED, RUN_STATUS_CANCELLED,
        ) else None
        self.conn.execute(
            "UPDATE runs SET status=?, ended_at=COALESCE(?, ended_at) WHERE run_id=?",
            (status, ended, run_id),
        )
        self.conn.commit()

    def run_row(self, run_id: str) -> sqlite3.Row | None:
        """The recorded run, or None when unknown."""
        return self.conn.execute(
            "SELECT run_id, thread_id, task, status, created_at, ended_at "
            "FROM runs WHERE run_id=?",
            (run_id,),
        ).fetchone()

    def runs_for_thread(self, thread_id: str) -> list[sqlite3.Row]:
        """Every recorded run of one thread, oldest first."""
        return self.conn.execute(
            "SELECT run_id, thread_id, task, status, created_at, ended_at "
            "FROM runs WHERE thread_id=? ORDER BY created_at, run_id",
            (thread_id,),
        ).fetchall()

    def append(self, event: RunEvent) -> RunEvent:
        """Assign the thread's next seq, persist, and return the event."""
        row = self.conn.execute(
            "SELECT COALESCE(MAX(seq), 0) FROM run_events WHERE thread_id=?",
            (event.thread_id,),
        ).fetchone()
        event.seq = (row[0] if row else 0) + 1
        self.conn.execute(
            "INSERT INTO run_events (thread_id, seq, run_id, type, payload, ts) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                event.thread_id,
                event.seq,
                event.run_id,
                event.type,
                json.dumps(event.model_dump(), ensure_ascii=False),
                event.ts,
            ),
        )
        self.conn.commit()
        return event

    def reap_orphaned_runs(self) -> int:
        """Mark non-terminal run rows cancelled (startup orphan sweep).

        A server restart leaves every in-flight run's row stuck at
        running or awaiting_approval forever, because the waiters and
        tasks that would finish them lived only in the dead process.
        Startup is the one moment no run can be genuinely live, so the
        sweep is safe; the affected threads keep their checkpoints and
        recover through the documented new-message replay path.
        """
        cursor = self.conn.execute(
            "UPDATE runs SET status=?, ended_at=COALESCE(ended_at, ?) "
            "WHERE status IN (?, ?)",
            (RUN_STATUS_CANCELLED, time.time(), RUN_STATUS_RUNNING, RUN_STATUS_AWAITING_APPROVAL),
        )
        self.conn.commit()
        return cursor.rowcount

    def remove_thread(self, thread_id: str) -> None:
        """Drop every run and event row of one thread (session removal)."""
        self.conn.execute("DELETE FROM run_events WHERE thread_id=?", (thread_id,))
        self.conn.execute("DELETE FROM runs WHERE thread_id=?", (thread_id,))
        self.conn.commit()

    def usage_totals(self) -> dict:
        """Token usage aggregated over every completed run.

        Scans the persisted ``run.completed`` payloads; each payload's
        usage already sums only its own run's model turns. Local
        single-user scale makes the payload scan acceptable without a
        summary table. Ordered by insertion (rowid), not ``seq``: seq is
        thread-scoped and not comparable across threads.
        """
        rows = self.conn.execute(
            "SELECT payload FROM run_events WHERE type='run.completed' ORDER BY rowid"
        ).fetchall()
        totals = {"completed_runs": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        recent: list[dict] = []
        for row in rows:
            totals["completed_runs"] += 1
            try:
                payload = json.loads(row["payload"])
            except (ValueError, TypeError):
                continue
            usage = payload.get("usage")
            if not isinstance(usage, dict):
                continue
            for key in ("input_tokens", "output_tokens", "total_tokens"):
                value = usage.get(key)
                if isinstance(value, (int, float)):
                    totals[key] += value
            recent.append({"run_id": payload.get("run_id"), "usage": usage})
        return {"totals": totals, "recent_runs": recent[-20:]}

    def events_for_run(self, run_id: str, after: int = 0) -> list[dict]:
        """One run's persisted events past a cursor, in sequence order."""
        return self._select("WHERE run_id=? AND seq>?", (run_id, after))

    def events_for_thread(self, thread_id: str, after: int = 0) -> list[dict]:
        """A thread's persisted events past a cursor, in sequence order."""
        return self._select("WHERE thread_id=? AND seq>?", (thread_id, after))

    def _select(self, where: str, params: tuple) -> list[dict]:
        rows = self.conn.execute(
            f"SELECT payload FROM run_events {where} ORDER BY seq", params
        ).fetchall()
        events: list[dict] = []
        for (payload,) in rows:
            try:
                events.append(json.loads(payload))
            except (TypeError, ValueError):
                continue
        return events
