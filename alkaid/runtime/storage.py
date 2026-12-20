"""SQLite-backed persistence for the agent: the checkpoint saver wired
into the event loop, the durable intent journal, and the thread registry.

One database file holds everything: the checkpointer owns its own
``checkpoints``/``writes`` tables, while the journal and the registry own
``intent_ledger`` and ``threads``. The journal is written exclusively by
the executor from the event loop's thread; the registry is written by the
run entry point. WAL mode is a property of the file, so the checkpointer
enabling it covers every connection opened afterwards.

``BridgeSqliteSaver`` exists because the graph runs on the event loop
while the sync SQLite saver refuses async calls by design: every async
method delegates its sync implementation to a worker thread. The
connection is opened ``check_same_thread=False`` and the base class
serializes cursor access behind a lock, so thread-pool use is safe. A
native async saver (an aiosqlite implementation) can replace this class
without any protocol change.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.sqlite import SqliteSaver

from alkaid.runtime.ledger import ClaimOutcome, LedgerRecord

_LEDGER_DDL = """
CREATE TABLE IF NOT EXISTS intent_ledger (
  thread_id TEXT NOT NULL,
  tool_call_id TEXT NOT NULL,
  tool_name TEXT NOT NULL,
  args_json TEXT NOT NULL,
  status TEXT NOT NULL,
  result_content TEXT,
  result_artifact TEXT,
  result_status TEXT,
  claimed_at REAL NOT NULL,
  done_at REAL,
  PRIMARY KEY (thread_id, tool_call_id)
);
"""

_THREADS_DDL = """
CREATE TABLE IF NOT EXISTS threads (
  thread_id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  workspace TEXT NOT NULL,
  created_at REAL NOT NULL,
  last_active_at REAL NOT NULL
);
"""

_CONNECT_TIMEOUT_S = 10
"""Busy-wait ceiling shared by every connection this module opens."""


def _connect(db_path: str | Path) -> sqlite3.Connection:
    """Open one database connection with cross-thread use allowed.

    Callers either run on the event loop (journal, registry) or in the
    worker-pool threads of the bridged saver, and the write patterns are
    serialized by design (single writer per table), so the same-thread
    restriction would only get in the way. WAL is enabled here so the
    journal and registry see the same concurrent-reader semantics the
    checkpointer's own setup would establish; the pragma is a no-op on a
    database already in WAL mode.
    """
    conn = sqlite3.connect(str(db_path), timeout=_CONNECT_TIMEOUT_S, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def _json_text(value: Any) -> str:
    """Best-effort JSON for audit columns; unserializable values fall back
    to their repr so recording never fails the operation it observes."""
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps(repr(value), ensure_ascii=False)


class BridgeSqliteSaver(SqliteSaver):
    """The sync SQLite saver driven from an event loop through worker threads.

    Every async-surface call delegates its sync implementation to a worker
    thread. The base class serializes cursor access behind ``self.lock``,
    so concurrent calls from the loop's thread pool stay safe; ``close``
    takes the same lock, so a checkpoint save still in flight (a worker
    thread is not cancellable) finishes before the connection closes.
    """

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Fetch one checkpoint tuple from a worker thread."""
        return await asyncio.to_thread(self.get_tuple, config)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Store one checkpoint from a worker thread."""
        return await asyncio.to_thread(
            self.put, config, checkpoint, metadata, new_versions
        )

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Store one batch of pending writes from a worker thread."""
        return await asyncio.to_thread(
            self.put_writes, config, writes, task_id, task_path
        )

    def close(self) -> None:
        """Close the connection once no save is in flight.

        The lock is held by every saver operation for its whole
        transaction, so acquiring it here waits out a checkpoint save
        that cancellation abandoned in a worker thread instead of
        pulling the connection out from under it.
        """
        with self.lock:
            self.conn.close()


class SqliteIntentLedger:
    """Durable claim/done journal with crash-recovery triage.

    ``enter`` commits the claim row before returning. A later ``enter``
    for the same call - which a resumed run produces when it replays the
    executor - is triaged by the stored state instead of treated as a
    breach: "running" means the outcome is unknown (refuse), "done"
    means the recorded content is reusable (do not re-run).
    """

    def __init__(self, db_path: str | Path) -> None:
        self.conn = _connect(db_path)
        self.conn.executescript(_LEDGER_DDL)
        self.conn.commit()

    def enter(
        self, thread_id: str, tool_call_id: str, tool_name: str, args: dict
    ) -> ClaimOutcome:
        """Claim the call (committing first), or triage an existing claim."""
        row = self.conn.execute(
            "SELECT status, result_content, result_status FROM intent_ledger "
            "WHERE thread_id=? AND tool_call_id=?",
            (thread_id, tool_call_id),
        ).fetchone()
        if row is None:
            self.conn.execute(
                "INSERT INTO intent_ledger "
                "(thread_id, tool_call_id, tool_name, args_json, status, "
                " claimed_at) VALUES (?, ?, ?, ?, 'running', ?)",
                (
                    thread_id,
                    tool_call_id,
                    tool_name,
                    _json_text(dict(args)),
                    time.time(),
                ),
            )
            self.conn.commit()
            return ClaimOutcome(action="execute")
        status, result_content, result_status = row
        if status == "done":
            return ClaimOutcome(
                action="reuse",
                result_content=result_content,
                result_status=result_status or "success",
            )
        return ClaimOutcome(action="uncertain")

    def done(
        self,
        thread_id: str,
        tool_call_id: str,
        content: str,
        artifact: Any = None,
        result_status: str = "success",
    ) -> None:
        """Record the outcome content, its ToolMessage status, and the
        audit-only artifact."""
        stored = content if isinstance(content, str) else _json_text(content)
        cursor = self.conn.execute(
            "UPDATE intent_ledger SET status='done', result_content=?, "
            "result_artifact=?, result_status=?, done_at=? "
            "WHERE thread_id=? AND tool_call_id=?",
            (
                stored,
                _json_text(artifact) if artifact is not None else None,
                result_status,
                time.time(),
                thread_id,
                tool_call_id,
            ),
        )
        if cursor.rowcount == 0:
            raise KeyError(
                f"tool call {tool_call_id!r} completed without being claimed"
            )
        self.conn.commit()

    def lookup(self, thread_id: str, tool_call_id: str) -> LedgerRecord | None:
        """The record for one call, or None when it was never claimed."""
        rows = self._select(thread_id, tool_call_id)
        return self._record_from_row(rows[0]) if rows else None

    def records(self, thread_id: str | None = None) -> list[LedgerRecord]:
        """Every record (optionally one thread's) in claim order."""
        if thread_id is None:
            rows = self.conn.execute(
                "SELECT thread_id, tool_call_id, tool_name, args_json, status, "
                "result_content, result_artifact, result_status FROM intent_ledger "
                "ORDER BY claimed_at, rowid"
            ).fetchall()
        else:
            rows = self._select(thread_id, None)
        return [self._record_from_row(row) for row in rows]

    def remove_thread(self, thread_id: str) -> None:
        """Drop every journal row of one thread (session removal)."""
        self.conn.execute(
            "DELETE FROM intent_ledger WHERE thread_id=?", (thread_id,)
        )
        self.conn.commit()

    def close(self) -> None:
        """Close this journal's connection."""
        self.conn.close()

    def _select(self, thread_id: str, tool_call_id: str | None) -> list[tuple]:
        if tool_call_id is None:
            return self.conn.execute(
                "SELECT thread_id, tool_call_id, tool_name, args_json, status, "
                "result_content, result_artifact, result_status FROM intent_ledger "
                "WHERE thread_id=? ORDER BY claimed_at, rowid",
                (thread_id,),
            ).fetchall()
        return self.conn.execute(
            "SELECT thread_id, tool_call_id, tool_name, args_json, status, "
            "result_content, result_artifact, result_status FROM intent_ledger "
            "WHERE thread_id=? AND tool_call_id=?",
            (thread_id, tool_call_id),
        ).fetchall()

    def _record_from_row(self, row: tuple) -> LedgerRecord:
        thread_id, tool_call_id, tool_name, args_json, status, content, artifact, result_status = row
        try:
            args = json.loads(args_json)
        except (TypeError, ValueError):
            args = {"_unparsed": args_json}
        loaded_artifact: Any = None
        if artifact is not None:
            try:
                loaded_artifact = json.loads(artifact)
            except (TypeError, ValueError):
                loaded_artifact = artifact
        return LedgerRecord(
            thread_id=thread_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            args=args if isinstance(args, dict) else {"_unparsed": args_json},
            status=status,  # type: ignore[arg-type]
            content=content,
            artifact=loaded_artifact,
            result_status=result_status or "success",
        )


@dataclass
class ThreadSummary:
    """One conversation as the session list shows it."""

    thread_id: str
    title: str
    workspace: str
    created_at: float
    last_active_at: float


class ThreadRegistry:
    """The sessions the run entry point has recorded, with their titles.

    Checkpoint tables answer "which threads exist" but nothing a human
    list wants to show; this registry is the display-side record of every
    thread a run created, kept up to date by that run.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.conn = _connect(db_path)
        self.conn.executescript(_THREADS_DDL)
        self.conn.commit()

    def register(self, thread_id: str, title: str, workspace: str) -> None:
        """Record a thread, or refresh an existing one's activity stamp.

        The title is written on first registration only: it names the
        task that started the conversation, and later turns should not
        rename it.
        """
        now = time.time()
        self.conn.execute(
            "INSERT INTO threads (thread_id, title, workspace, created_at, "
            "last_active_at) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(thread_id) DO UPDATE SET last_active_at=excluded.last_active_at",
            (thread_id, title, workspace, now, now),
        )
        self.conn.commit()

    def touch(self, thread_id: str) -> None:
        """Refresh the activity stamp without changing anything else."""
        self.conn.execute(
            "UPDATE threads SET last_active_at=? WHERE thread_id=?",
            (time.time(), thread_id),
        )
        self.conn.commit()

    def workspace_for(self, thread_id: str) -> str | None:
        """The workspace a thread belongs to, or None when unknown."""
        row = self.conn.execute(
            "SELECT workspace FROM threads WHERE thread_id=?", (thread_id,)
        ).fetchone()
        return row[0] if row else None

    def list_threads(self) -> list[ThreadSummary]:
        """Every recorded thread, most recently active first."""
        rows = self.conn.execute(
            "SELECT thread_id, title, workspace, created_at, last_active_at "
            "FROM threads ORDER BY last_active_at DESC"
        ).fetchall()
        return [ThreadSummary(*row) for row in rows]

    def remove(self, thread_id: str) -> bool:
        """Drop the registry row; returns whether a thread was removed."""
        cursor = self.conn.execute(
            "DELETE FROM threads WHERE thread_id=?", (thread_id,)
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def close(self) -> None:
        """Close this registry's connection."""
        self.conn.close()
