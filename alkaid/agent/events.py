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

from alkaid.runtime.storage import QUEUE_KIND_AFTER_RUN, _connect

RUN_STARTED = "run.started"
MESSAGE_DELTA = "message.delta"
TOOL_PROPOSED = "tool.proposed"
APPROVAL_REQUIRED = "approval.required"
TOOL_STARTED = "tool.started"
TOOL_OUTPUT = "tool.output"
FILE_CHANGED = "file.changed"
TODO_UPDATED = "todo.updated"
SNAPSHOT_CREATED = "snapshot.created"
TASK_STARTED = "task.started"
TASK_EXITED = "task.exited"
TASK_STOPPED = "task.stopped"
STEER_QUEUED = "steer.queued"
STEER_DELIVERED = "steer.delivered"
QUEUE_ENQUEUED = "queue.enqueued"
QUEUE_DISPATCHED = "queue.dispatched"
QUEUE_CANCELED = "queue.canceled"
MODEL_SWITCHED = "model.switched"
SUBAGENT_PROGRESS = "subagent.progress"
SUBAGENT_COMPLETED = "subagent.completed"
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
CREATE INDEX IF NOT EXISTS run_events_run_seq ON run_events(run_id, seq);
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
        payload = self.model_dump()
        return {"event": payload["type"], "data": json.dumps(payload, ensure_ascii=False)}


class RunStarted(RunEvent):
    type: Literal["run.started"] = RUN_STARTED
    task: str = ""
    model: str | None = None
    permission_mode: str = "default"
    context_window: int | None = None
    """The context window the run's compaction is sized against, from the
    resolved model limits; None when no window is configured (the fixed
    defaults are in force)."""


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


class SnapshotCreated(RunEvent):
    """A pre-run file snapshot taken at the run boundary.

    The snapshot stands for "the workspace as it was when this task
    started", which is what a user rolls back to; ``skipped_count`` and
    a truncated ``status`` disclose an incomplete capture so the rollback
    UI can refuse to trust it. The snapshot itself is server machinery -
    restoring it is a human action over REST, never a model tool.
    """

    type: Literal["snapshot.created"] = SNAPSHOT_CREATED
    snapshot_id: str
    file_count: int = 0
    total_bytes: int = 0
    status: str = "ok"
    skipped_count: int = 0


class TaskStarted(RunEvent):
    """A background terminal task registered by a run's task_start call.

    The task outlives the run that started it: ``run_id`` names the
    spawning run, and the task's own terminal event (task.exited or
    task.stopped) may arrive much later, after that run has ended.
    """

    type: Literal["task.started"] = TASK_STARTED
    task_id: str
    name: str | None = None
    command: str = ""
    pid: int = 0


class TaskExited(RunEvent):
    """A background terminal task's process ended on its own.

    The event is stamped with the spawning run's ``run_id`` but belongs
    to the thread's timeline: it can be emitted long after that run
    ended, and live delivery rides whichever run of the thread is
    streaming at the time (a thread-scoped ``seq`` keeps every consumer
    in order regardless of which run produced the event).
    """

    type: Literal["task.exited"] = TASK_EXITED
    task_id: str
    exit_code: int | None = None
    duration_s: float = 0.0


class TaskStopped(RunEvent):
    """A background terminal task was killed; ``reason`` says by whom.

    Delivery matches :class:`TaskExited`: the spawning run owns the
    ``run_id``, the thread owns the fact. The reason is the stopper's
    own label - a tool or REST stop says ``requested``, the shutdown
    sweep says ``server shutdown``.
    """

    type: Literal["task.stopped"] = TASK_STOPPED
    task_id: str
    reason: str = "requested"


class SteerQueued(RunEvent):
    """A steer request parked for its target run's next model turn.

    A thread-level fact, not a fact of any one run's stream: the
    envelope's ``run_id`` is empty (run-scoped replay never surfaces it),
    the target run travels in the payload, and live delivery rides
    whichever run of the thread is streaming at the time. The delivery
    itself is :class:`SteerDelivered`, which is run-scoped.
    """

    run_id: str = ""
    type: Literal["steer.queued"] = STEER_QUEUED
    item_id: str
    target_run_id: str = ""
    task: str = ""


class SteerDelivered(RunEvent):
    """A steer message reached its run's conversation.

    Emitted when the run's own update carries the ``steer-`` message, so
    it is stamped with the delivering run's id and follows the same
    replay rules as every other run event.
    """

    type: Literal["steer.delivered"] = STEER_DELIVERED
    item_id: str


class QueueEnqueued(RunEvent):
    """A whole task parked in the thread queue, waiting for a run slot.

    Thread-level like :class:`SteerQueued`: the envelope's ``run_id`` is
    empty (run-scoped replay never surfaces it) and live delivery rides
    whichever run of the thread is streaming at the time. The dispatch
    later reports itself as :class:`QueueDispatched`, and the run it
    started as an ordinary run.started.
    """

    run_id: str = ""
    type: Literal["queue.enqueued"] = QUEUE_ENQUEUED
    item_id: str
    task: str = ""
    kind: str = QUEUE_KIND_AFTER_RUN


class QueueDispatched(RunEvent):
    """A queued task left the queue: its own run is starting.

    The row's ``item_id`` lets clients drop the waiting chip; the run
    itself is identified by the run.started event that follows on the
    same thread timeline.
    """

    run_id: str = ""
    type: Literal["queue.dispatched"] = QUEUE_DISPATCHED
    item_id: str
    task: str = ""
    kind: str = QUEUE_KIND_AFTER_RUN


class QueueCanceled(RunEvent):
    """A queued row dropped by user request (one event per row).

    Bulk clears of a thread's queue report each removed row, so a
    replaying client folds the same view whatever the batch shape was.
    """

    run_id: str = ""
    type: Literal["queue.canceled"] = QUEUE_CANCELED
    item_id: str
    task: str = ""
    kind: str = QUEUE_KIND_AFTER_RUN


class ModelSwitched(RunEvent):
    """The run's model chain advanced to its fallback profile.

    Emitted from the runtime log the fallback wrapper shares with the
    runner: the primary refused the call with a switchable error (rate
    limit, quota, connection, provider 5xx) and the next profile took
    over. ``from_profile``/``to_profile`` are the profile labels,
    ``reason`` the stable error category, ``attempt`` which chain
    position failed (1-based), ``model`` the new delegate's model id.
    """

    type: Literal["model.switched"] = MODEL_SWITCHED
    from_profile: str = ""
    to_profile: str = ""
    model: str | None = None
    reason: str = ""
    attempt: int = 0


class SubagentProgress(RunEvent):
    """One research subagent finished a tool round.

    Emitted from the task tool's custom stream payload while the subagent
    runs inside the executor node: ``round`` counts completed tool rounds
    against ``max_rounds``, and ``detail`` names the tools that round
    used. ``usage_total`` is the subagent's cumulative model spend at
    that boundary - the runner folds its growth into the run's totals so
    the spend gate sees delegated work in flight (None when the provider
    reports no usage, and absent in replays that predate the field). The
    subagent is identified by its self-generated ``subagent_id`` (a tool
    coroutine has no access to the tool_call_id that spawned it); the
    card's full conclusion arrives separately, as the task call's own
    tool.output envelope.
    """

    type: Literal["subagent.progress"] = SUBAGENT_PROGRESS
    subagent_id: str
    goal: str = ""
    round: int = 0
    max_rounds: int = 0
    detail: str = ""
    usage_total: dict | None = None


class SubagentCompleted(RunEvent):
    """One research subagent ended; ``status`` says how it ended.

    Carries the conclusion envelope's summary facts (status, rounds,
    duration, usage); the conclusion text itself rides the task call's
    tool.output, which keeps this event small while replay rebuilds the
    card's progress trail. ``usage`` is the subagent's own model spend -
    the runner folds it into the run's totals as the event is persisted.
    """

    type: Literal["subagent.completed"] = SUBAGENT_COMPLETED
    subagent_id: str
    goal: str = ""
    status: str = ""
    rounds_used: int = 0
    duration_s: float = 0.0
    usage: dict | None = None


class RunCompleted(RunEvent):
    """Terminal success. ``usage`` sums only this run's model turns;
    ``cost_usd`` prices that usage through the profile chain and is None
    whenever any serving profile lacks prices; ``model`` names the chain's
    primary for usage grouping."""

    type: Literal["run.completed"] = RUN_COMPLETED
    message_count: int = 0
    duration_s: float = 0.0
    final_text: str = ""
    usage: dict | None = None
    cost_usd: float | None = None
    model: str | None = None


class RunFailed(RunEvent):
    """Terminal failure. ``usage``/``cost_usd`` carry what the run spent
    before dying (a failed run's tokens are gone too, and the usage
    aggregates count them); ``category`` is the stable error category of
    the terminal exception, ``model`` the chain's primary."""

    type: Literal["run.failed"] = RUN_FAILED
    error: str = ""
    usage: dict | None = None
    cost_usd: float | None = None
    category: str = ""
    model: str | None = None


class RunCancelled(RunEvent):
    """Terminal cancellation; spend up to the stop is reported like a
    failure's, since cancelled tokens are spent tokens."""

    type: Literal["run.cancelled"] = RUN_CANCELLED
    reason: str = ""
    usage: dict | None = None
    cost_usd: float | None = None
    model: str | None = None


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
            RUN_STATUS_REFUSED,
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
        """Assign the thread's next seq, persist, and return the event.

        The commit is per event on purpose. Every store in this process
        shares one database file, and an open write transaction here blocks
        the ledger, queue and checkpointer connections that run on the same
        loop turn: batching the commit trades one fsync for "database is
        locked" failures in the runner's own next store.
        """
        row = self.conn.execute(
            "SELECT COALESCE(MAX(seq), 0) FROM run_events WHERE thread_id=?",
            (event.thread_id,),
        ).fetchone()
        event.seq = (row[0] if row else 0) + 1
        payload = event.model_dump()
        self.conn.execute(
            "INSERT INTO run_events (thread_id, seq, run_id, type, payload, ts) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                event.thread_id,
                event.seq,
                event.run_id,
                payload["type"],
                json.dumps(payload, ensure_ascii=False),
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
        """Usage and cost aggregated over every terminal run.

        Scans the persisted terminal payloads (completed, failed,
        cancelled): failed and cancelled runs spent real tokens too, and
        leaving them out made a thread of repeated failures invisible to
        every spend view. ``failed_runs`` counts both non-completed
        terminal kinds. ``cost_usd`` sums the costs runs could price -
        runs without profile prices contribute zero rather than voiding
        the total. Groupings: ``by_model`` (the payload's model id, or
        "(unknown)" for payloads predating the field) and ``by_thread``.
        Local single-user scale makes the payload scan acceptable without
        a summary table. Ordered by insertion (rowid), not ``seq``: seq
        is thread-scoped and not comparable across threads.
        """
        rows = self.conn.execute(
            "SELECT payload FROM run_events WHERE type IN (?, ?, ?) ORDER BY rowid",
            (RUN_COMPLETED, RUN_FAILED, RUN_CANCELLED),
        ).fetchall()
        totals = {
            "completed_runs": 0,
            "failed_runs": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
        }
        by_model: dict[str, dict] = {}
        by_thread: dict[str, dict] = {}
        recent: list[dict] = []
        for row in rows:
            try:
                payload = json.loads(row["payload"])
            except (ValueError, TypeError):
                continue
            event_type = payload.get("type")
            if event_type == RUN_COMPLETED:
                totals["completed_runs"] += 1
            else:
                totals["failed_runs"] += 1
            usage = payload.get("usage")
            if not isinstance(usage, dict):
                usage = None
            cost = payload.get("cost_usd")
            cost_value = cost if isinstance(cost, (int, float)) else None
            model = payload.get("model")
            model_key = model if isinstance(model, str) and model else "(unknown)"
            thread_key = payload.get("thread_id") or "(unknown)"
            for group, key in ((by_model, model_key), (by_thread, thread_key)):
                bucket = group.setdefault(
                    key,
                    {
                        "runs": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                        "cost_usd": 0.0,
                    },
                )
                bucket["runs"] += 1
            if usage is not None:
                for key in ("input_tokens", "output_tokens", "total_tokens"):
                    value = usage.get(key)
                    if isinstance(value, (int, float)):
                        totals[key] += value
                        by_model[model_key][key] += value
                        by_thread[thread_key][key] += value
            if cost_value is not None:
                totals["cost_usd"] += cost_value
                by_model[model_key]["cost_usd"] += cost_value
                by_thread[thread_key]["cost_usd"] += cost_value
            recent.append(
                {
                    "run_id": payload.get("run_id"),
                    "usage": usage,
                    "cost_usd": cost,
                    "model": model,
                    "type": event_type,
                }
            )
        return {
            "totals": totals,
            "by_model": by_model,
            "by_thread": by_thread,
            "recent_runs": recent[-20:],
        }

    def thread_spend(self, thread_id: str) -> dict:
        """Tokens and cost this thread's terminal runs consumed so far.

        The pre-run budget gate and the mid-run soft stop both start from
        here: the thread's prior spend plus the live run's accumulation
        is what a ceiling compares against. Cost sums what runs could
        price; runs without prices contribute zero (the same convention
        :meth:`usage_totals` keeps).
        """
        rows = self.conn.execute(
            "SELECT payload FROM run_events WHERE thread_id=? AND type IN (?, ?, ?)",
            (thread_id, RUN_COMPLETED, RUN_FAILED, RUN_CANCELLED),
        ).fetchall()
        total_tokens = 0
        cost_usd = 0.0
        runs = 0
        for row in rows:
            try:
                payload = json.loads(row["payload"])
            except (ValueError, TypeError):
                continue
            runs += 1
            usage = payload.get("usage")
            if isinstance(usage, dict):
                value = usage.get("total_tokens")
                if isinstance(value, (int, float)):
                    total_tokens += int(value)
            cost = payload.get("cost_usd")
            if isinstance(cost, (int, float)):
                cost_usd += cost
        return {"runs": runs, "total_tokens": total_tokens, "cost_usd": cost_usd}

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
