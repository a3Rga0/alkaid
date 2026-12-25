"""SQLite-backed persistence for the agent: the checkpoint saver wired
into the event loop, the durable intent journal, and the thread registry.

One database file holds everything: the checkpointer owns its own
``checkpoints``/``writes`` tables, while the journal and the registry own
``intent_ledger`` and ``threads``. The journal is written exclusively by
the executor from the event loop's thread; the registry is written by the
run entry point. WAL mode is a property of the file, so the checkpointer
enabling it covers every connection opened afterwards.

The checkpointer is the native async saver (``AsyncSqliteSaver`` over
aiosqlite); :func:`open_checkpointer` is its canonical lifecycle: the
connection opens in autocommit mode with the same busy-wait ceiling the
journal and registry use, the saver is constructed inside the driving
event loop, and closing drains the aiosqlite worker queue before its
(non-daemon) thread stops. Autocommit is what keeps that safe for the
serving loop: every statement commits on the worker thread where it
runs, so the WAL writer lock is never held across an await boundary -
a synchronous write on the loop can wait out one in-flight statement
but can never wait on a commit only the blocked loop could enqueue.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypeVar

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.sqlite import AsyncSqliteStore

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
    database already in WAL mode. ``connect(timeout=...)`` already
    installs the busy handler at the connect ceiling; the explicit
    ``busy_timeout`` pragma restates the same value in milliseconds so
    the ceiling is visible in the code instead of implied by a kwarg.

    ``synchronous=NORMAL`` is the WAL pairing, and the reason a per-event
    commit stays affordable: the runner appends one row per streamed token
    on the event-loop thread, and under FULL every one of those commits
    fsyncs. NORMAL drops that fsync - the database stays consistent, and
    only the last few transactions can roll back on power loss, which
    startup's orphan reaper already recovers from.
    """
    conn = sqlite3.connect(str(db_path), timeout=_CONNECT_TIMEOUT_S, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(f"PRAGMA busy_timeout={_CONNECT_TIMEOUT_S * 1000}")
    return conn


def checkpoint_wal(db_path: str | Path) -> None:
    """Fold the WAL into the database file and truncate it.

    Called at shutdown, when no writer is left: a long-lived server
    otherwise exits with a multi-megabyte -wal file beside the database
    that the next opener must replay before its first read.
    """
    conn = sqlite3.connect(str(db_path), timeout=_CONNECT_TIMEOUT_S)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()


_T = TypeVar("_T")

_LOCK_RETRY_DELAYS_S = (0.2, 0.5, 1.0)
"""Backoff ladder a write burns through when the busy ceiling still fails."""


def _retry_locked(operation: Callable[[], _T]) -> _T:
    """Run one database write, retrying when the busy ceiling fails it.

    The busy handler installed at connect time already waits out any lock
    holder for the whole ten-second ceiling, so reaching this ladder means
    sustained contention, not a blink: a write parked behind a burst of
    checkpoint saves retries with growing backoff instead of failing the
    request that caused it. Only lock and busy failures retry - every
    other operational error (a missing table, a full disk) belongs to the
    caller.
    """
    last: sqlite3.OperationalError | None = None
    for delay in (0.0, *_LOCK_RETRY_DELAYS_S):
        if delay:
            time.sleep(delay)
        try:
            return operation()
        except sqlite3.OperationalError as exc:
            message = str(exc).lower()
            if "locked" not in message and "busy" not in message:
                raise
            last = exc
    assert last is not None
    raise last


def _json_text(value: Any) -> str:
    """Best-effort JSON for audit columns; unserializable values fall back
    to their repr so recording never fails the operation it observes."""
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps(repr(value), ensure_ascii=False)


@asynccontextmanager
async def open_checkpointer(db_path: str | Path) -> AsyncIterator[AsyncSqliteSaver]:
    """Yield the async checkpoint saver on one database file, then close it.

    The connection is opened in autocommit mode (like the memory store's)
    with the same busy-wait ceiling the journal and registry connections
    use, and the saver must be constructed in the event loop that will
    drive the graph: its sync surface routes through the loop captured at
    construction, and calling that surface from the loop's own thread is
    refused (reads) or deadlocks (writes). Autocommit is the lock-discipline
    half of the deal: the saver's write methods execute their statements
    through aiosqlite and then await a separate commit, so with an
    implicit transaction the worker would hold the WAL writer lock from
    the statement until the loop resumes the coroutine to enqueue that
    commit - and any synchronous write on the loop then waits on a commit
    only the blocked loop itself could schedule, dying at the busy
    ceiling. One statement, one commit, on the worker thread: the lock is
    never held across an await.

    Closing waits for the aiosqlite worker queue to drain before the
    worker thread stops. The close is shielded so a cancellation racing
    the exit still leaves the connection closed: abandoning an
    undrained close would hang the process on that non-daemon thread at
    interpreter shutdown. A checkpoint save that cancellation left in
    flight is allowed to land - the journal's replay triage keeps that
    safe.
    """
    conn = await aiosqlite.connect(
        str(db_path), timeout=_CONNECT_TIMEOUT_S, isolation_level=None
    )
    saver = AsyncSqliteSaver(conn)
    try:
        yield saver
    finally:
        closer = asyncio.ensure_future(saver.conn.close())
        cancelled = False
        try:
            await asyncio.shield(closer)
        except asyncio.CancelledError:
            cancelled = True
            with suppress(asyncio.CancelledError):
                await closer
        if cancelled:
            # the connection is closed; the cancellation itself goes on
            raise asyncio.CancelledError() from None


_STORE_SETUP_LOCKS: dict[str, asyncio.Lock] = {}
"""One migration serializer per database file, process-wide.

Every run opens its own store instance, and the store's ``setup()`` is a
check-then-insert over the ``store_migrations`` table: two instances
setting up one fresh database concurrently both read "no migrations",
both insert version 0, and the loser fails the run with an integrity
error. Serializing the setup calls of one process closes that window
(the second setup sees the applied version and no-ops); one retry
absorbs the residual race against a second process sharing the file.
"""


def _store_setup_lock(db_path: str | Path) -> asyncio.Lock:
    """The process-wide setup lock of one database file."""
    key = str(db_path)
    lock = _STORE_SETUP_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _STORE_SETUP_LOCKS[key] = lock
    return lock


@asynccontextmanager
async def open_store(db_path: str | Path) -> AsyncIterator[AsyncSqliteStore]:
    """Yield the async memory store on one database file, then close it.

    Same lifecycle discipline as :func:`open_checkpointer`: the shared
    busy-wait ceiling, construction inside the driving event loop (the
    store's sync surface refuses calls from that loop's thread), and a
    shielded drain on close. ``setup()`` runs the store's own migrations
    (its ``store``/``store_migrations`` tables) before first use, under
    the per-file lock above so concurrent runs on one database cannot
    race their migration inserts. No index configuration is passed, so
    the sqlite-vec extension is never loaded: memory search is
    namespace-prefix plus filtering, which needs no vector index.
    """
    conn = await aiosqlite.connect(
        str(db_path), timeout=_CONNECT_TIMEOUT_S, isolation_level=None
    )
    store = AsyncSqliteStore(conn)
    try:
        async with _store_setup_lock(db_path):
            try:
                await store.setup()
            except sqlite3.IntegrityError:
                # Another process applied the same migration between this
                # setup's version read and its insert; re-running sees the
                # committed version and no-ops.
                await store.setup()
        yield store
    finally:
        closer = asyncio.ensure_future(conn.close())
        cancelled = False
        try:
            await asyncio.shield(closer)
        except asyncio.CancelledError:
            cancelled = True
            with suppress(asyncio.CancelledError):
                await closer
        if cancelled:
            raise asyncio.CancelledError() from None


_APP_SETTINGS_DDL = """
CREATE TABLE IF NOT EXISTS app_settings (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
"""


class AppSettingsStore:
    """Persistent key-value application settings on the shared database.

    Holds the runtime-adjustable defaults (model identity, default
    permission mode, default workspace) that must survive restarts and be
    readable per request. Values are stored as JSON text; callers keep the
    keys they write within a small documented whitelist.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._conn = _connect(db_path)
        self._conn.execute(_APP_SETTINGS_DDL)
        self._conn.commit()

    def get_all(self) -> dict[str, Any]:
        """Every stored setting, JSON-decoded; an empty dict when none."""
        rows = self._conn.execute("SELECT key, value FROM app_settings").fetchall()
        settings: dict[str, Any] = {}
        for key, value in rows:
            try:
                settings[str(key)] = json.loads(value)
            except ValueError:
                continue
        return settings

    def set_many(self, values: dict[str, Any]) -> None:
        """Upsert every given setting in one transaction."""
        self._conn.executemany(
            "INSERT OR REPLACE INTO app_settings (key, value) VALUES (?, ?)",
            [(key, json.dumps(value, ensure_ascii=False)) for key, value in values.items()],
        )
        self._conn.commit()

    def close(self) -> None:
        """Close the underlying connection."""
        self._conn.close()


def read_app_setting(db_path: str | Path, key: str) -> Any:
    """One stored setting read through a short-lived plain connection.

    Unlike :class:`AppSettingsStore`, this never runs the create-table
    DDL (a write transaction) and never touches the journal mode, so a
    pure SELECT under WAL holds no lock at all - call sites that must
    not contend with the database's writers, such as run starts racing
    the queue and journal, can read a setting for free. Returns None
    when the table, the key, or the database file does not exist.
    """
    if not Path(db_path).exists():
        return None
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT value FROM app_settings WHERE key = ?", (key,)
        ).fetchone()
    except sqlite3.OperationalError:
        return None  # the settings table does not exist yet
    finally:
        conn.close()
    if row is None:
        return None
    try:
        return json.loads(row[0])
    except ValueError:
        return None


_MODEL_PROFILES_DDL = """
CREATE TABLE IF NOT EXISTS model_profiles (
  id TEXT PRIMARY KEY,
  label TEXT NOT NULL,
  model TEXT NOT NULL,
  base_url TEXT NOT NULL,
  api_key TEXT,
  extra_body_json TEXT,
  context_window INTEGER,
  max_output_tokens INTEGER,
  compaction_ratio REAL,
  fallback_profile TEXT,
  input_price_per_million REAL,
  output_price_per_million REAL,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
"""

_MODEL_PROFILES_EXTRA_COLUMNS = {
    "context_window": "INTEGER",
    "max_output_tokens": "INTEGER",
    "compaction_ratio": "REAL",
    "fallback_profile": "TEXT",
    "input_price_per_million": "REAL",
    "output_price_per_million": "REAL",
}
"""Columns later feature work added to model_profiles; existing databases
gain them through :func:`_ensure_columns` because CREATE TABLE IF NOT
EXISTS never widens a table that already exists."""


def _ensure_columns(
    conn: sqlite3.Connection, table: str, columns: dict[str, str]
) -> None:
    """Add missing columns to an existing table, idempotently.

    ``PRAGMA table_info`` reports the columns present; every name in
    ``columns`` (mapping name to its ALTER TABLE type clause) that is
    absent gets one ``ALTER TABLE ... ADD COLUMN``. Re-running is a no-op,
    and fresh databases created by the DDL with the columns already in
    place never see an ALTER at all.
    """
    present = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    for name, column_ddl in columns.items():
        if name not in present:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {column_ddl}")
    conn.commit()


class ModelProfileStore:
    """Named model configurations: provider endpoint plus model identity.

    One row is one switchable configuration (label for humans, model and
    base_url for the client, an optional api_key so several providers can
    coexist, optional extra body JSON for provider-specific switches, and
    optional context limits that size compaction against the model's real
    window). The active choice lives in :class:`AppSettingsStore`, not
    here: a profile is data, the selection is state.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._conn = _connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_MODEL_PROFILES_DDL)
        _ensure_columns(self._conn, "model_profiles", _MODEL_PROFILES_EXTRA_COLUMNS)
        self._conn.commit()

    @staticmethod
    def _row_to_profile(row: sqlite3.Row) -> dict:
        return {
            "id": row["id"],
            "label": row["label"],
            "model": row["model"],
            "base_url": row["base_url"],
            "api_key_set": bool(row["api_key"]),
            "extra_body": json.loads(row["extra_body_json"]) if row["extra_body_json"] else None,
            "context_window": row["context_window"],
            "max_output_tokens": row["max_output_tokens"],
            "compaction_ratio": row["compaction_ratio"],
            "fallback_profile": row["fallback_profile"],
            "input_price_per_million": row["input_price_per_million"],
            "output_price_per_million": row["output_price_per_million"],
        }

    def list(self) -> list[dict]:
        """Every profile, oldest first; credentials masked to presence."""
        rows = self._conn.execute(
            "SELECT * FROM model_profiles ORDER BY created_at, id"
        ).fetchall()
        return [self._row_to_profile(row) for row in rows]

    def get(self, profile_id: str) -> dict | None:
        """One masked profile by id, or None."""
        row = self._conn.execute(
            "SELECT * FROM model_profiles WHERE id=?", (profile_id,)
        ).fetchone()
        return self._row_to_profile(row) if row is not None else None

    def credentials(self, profile_id: str) -> dict | None:
        """The unmasked profile (for building a client), or None."""
        row = self._conn.execute(
            "SELECT * FROM model_profiles WHERE id=?", (profile_id,)
        ).fetchone()
        if row is None:
            return None
        profile = dict(row)
        profile["extra_body"] = json.loads(profile.pop("extra_body_json") or "null")
        return profile

    def upsert(
        self,
        profile_id: str,
        *,
        label: str,
        model: str,
        base_url: str,
        api_key: str | None,
        extra_body: dict | None,
        context_window: int | None = None,
        max_output_tokens: int | None = None,
        compaction_ratio: float | None = None,
        fallback_profile: str | None = None,
        input_price_per_million: float | None = None,
        output_price_per_million: float | None = None,
    ) -> dict:
        """Insert or replace one profile; returns the masked row."""
        now = time.time()
        self._conn.execute(
            "INSERT OR REPLACE INTO model_profiles "
            "(id, label, model, base_url, api_key, extra_body_json, "
            "context_window, max_output_tokens, compaction_ratio, "
            "fallback_profile, input_price_per_million, output_price_per_million, "
            "created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
            "COALESCE((SELECT created_at FROM model_profiles WHERE id=?), ?), ?)",
            (
                profile_id, label, model, base_url, api_key,
                json.dumps(extra_body, ensure_ascii=False) if extra_body else None,
                context_window, max_output_tokens, compaction_ratio,
                fallback_profile, input_price_per_million, output_price_per_million,
                profile_id, now, now,
            ),
        )
        self._conn.commit()
        masked = self.get(profile_id)
        assert masked is not None
        return masked

    def remove(self, profile_id: str) -> bool:
        """Delete one profile; True when a row went away."""
        cursor = self._conn.execute(
            "DELETE FROM model_profiles WHERE id=?", (profile_id,)
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def close(self) -> None:
        """Close the underlying connection."""
        self._conn.close()


_THREAD_BUDGETS_DDL = """
CREATE TABLE IF NOT EXISTS thread_budgets (
  thread_id TEXT PRIMARY KEY,
  max_total_tokens INTEGER,
  max_cost_usd REAL,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
"""


class ThreadBudgetStore:
    """Per-thread spend ceilings: the budget layer between a run's own
    explicit limits and the global defaults.

    One row per thread, both ceilings nullable (either axis may be
    unbounded), one connection with the same open-per-use discipline as
    the profile store: the server's request handlers are the writers.
    Thread removal cascades here the same way it does through every
    other per-thread store - a recreated thread id must not inherit a
    foreign budget.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._conn = _connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_THREAD_BUDGETS_DDL)
        self._conn.commit()

    def get(self, thread_id: str) -> dict | None:
        """One thread's stored ceilings, or None when no row exists."""
        row = self._conn.execute(
            "SELECT thread_id, max_total_tokens, max_cost_usd, created_at, "
            "updated_at FROM thread_budgets WHERE thread_id=?",
            (thread_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def upsert(
        self,
        thread_id: str,
        *,
        max_total_tokens: int | None,
        max_cost_usd: float | None,
    ) -> dict | None:
        """Insert or replace one thread's ceilings; returns the row.

        A body of two nulls carries no ceiling on either axis, which is
        exactly the no-override state: the row is removed (the same
        semantics as :meth:`remove`) and None comes back, so reads report
        a null override instead of a phantom all-null row the effective
        budget would have to special-case.
        """
        if max_total_tokens is None and max_cost_usd is None:
            self.remove(thread_id)
            return None
        now = time.time()
        self._conn.execute(
            "INSERT INTO thread_budgets "
            "(thread_id, max_total_tokens, max_cost_usd, created_at, updated_at) "
            "VALUES (?, ?, ?, "
            "COALESCE((SELECT created_at FROM thread_budgets WHERE thread_id=?), ?), ?) "
            "ON CONFLICT(thread_id) DO UPDATE SET "
            "max_total_tokens=excluded.max_total_tokens, "
            "max_cost_usd=excluded.max_cost_usd, updated_at=excluded.updated_at",
            (
                thread_id, max_total_tokens, max_cost_usd,
                thread_id, now, now,
            ),
        )
        self._conn.commit()
        row = self.get(thread_id)
        assert row is not None
        return row

    def remove(self, thread_id: str) -> bool:
        """Drop one thread's ceilings; True when a row went away."""
        cursor = self._conn.execute(
            "DELETE FROM thread_budgets WHERE thread_id=?", (thread_id,)
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def close(self) -> None:
        """Close the underlying connection."""
        self._conn.close()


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


_WORKTREES_DDL = """
CREATE TABLE IF NOT EXISTS thread_worktrees (
  thread_id TEXT PRIMARY KEY,
  base_workspace TEXT NOT NULL,
  worktree_path TEXT NOT NULL,
  branch TEXT NOT NULL,
  base_ref TEXT NOT NULL,
  base_commit TEXT NOT NULL,
  status TEXT NOT NULL CHECK(status IN ('active','merged','discarded')),
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
"""

_WORKTREE_TERMINAL_STATUSES = ("merged", "discarded")
"""Row statuses a worktree binding keeps forever: once the worktree was
merged or discarded the story stands, and the next creation writes a
fresh row (an overwrite, not a transition). Kept as literals here so the
storage layer does not import the worktree module that owns the names;
the two must move together."""


class WorktreeStore:
    """Thread-to-worktree bindings: one row per thread, per its lifetime.

    The row is the durable half of the worktree mechanism: the run entry
    point reads it to inject a run's workspace override, and the REST
    surface reads and writes it around the manager's git operations.
    ``active`` is the only live status; ``merged``/``discarded`` are
    terminal and a later creation for the same thread replaces the row
    outright (a fresh worktree, fresh timestamps). One connection, one
    writer per use, the same open-per-request discipline the profile and
    budget stores follow.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._conn = _connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_WORKTREES_DDL)
        self._conn.commit()

    def get(self, thread_id: str) -> dict | None:
        """One thread's binding row, or None when it has none."""
        row = self._conn.execute(
            "SELECT * FROM thread_worktrees WHERE thread_id=?", (thread_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def upsert(
        self,
        thread_id: str,
        *,
        base_workspace: str,
        worktree_path: str,
        branch: str,
        base_ref: str,
        base_commit: str,
    ) -> dict:
        """Insert or replace one thread's binding; returns the row.

        Replacement, not transition: it creates a NEW worktree record
        (typically after the previous one reached a terminal status), so
        the timestamps start over and no field of the old binding leaks
        into the new one.
        """
        now = time.time()
        self._conn.execute(
            "INSERT OR REPLACE INTO thread_worktrees "
            "(thread_id, base_workspace, worktree_path, branch, base_ref, "
            " base_commit, status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?)",
            (
                thread_id, base_workspace, worktree_path, branch,
                base_ref, base_commit, now, now,
            ),
        )
        self._conn.commit()
        row = self.get(thread_id)
        assert row is not None
        return row

    def set_status(self, thread_id: str, status: str) -> dict | None:
        """Move one active binding to a terminal status; the updated row,
        or None when the thread has no active binding.

        Only an active row moves: a binding that already told its end
        story (merged, discarded) is never rewritten, mirroring the
        terminal-status immutability of the task store.
        """
        if status not in _WORKTREE_TERMINAL_STATUSES:
            raise ValueError(f"{status!r} is not a terminal worktree status")
        cursor = self._conn.execute(
            "UPDATE thread_worktrees SET status=?, updated_at=? "
            "WHERE thread_id=? AND status='active' "
            "RETURNING *",
            (status, time.time(), thread_id),
        )
        row = cursor.fetchone()
        self._conn.commit()
        return dict(row) if row is not None else None

    def list_active(self) -> list[dict]:
        """Every active binding row, oldest first.

        The composition layer's two whole-table reads: the startup sweep
        that heals bindings whose directory vanished, and the thread
        listing that marks isolated threads."""
        rows = self._conn.execute(
            "SELECT * FROM thread_worktrees WHERE status='active' "
            "ORDER BY created_at, thread_id"
        ).fetchall()
        return [dict(row) for row in rows]

    def active_count(self) -> int:
        """How many bindings are active (the disk-bloat ceiling's input)."""
        return int(
            self._conn.execute(
                "SELECT COUNT(*) FROM thread_worktrees WHERE status='active'"
            ).fetchone()[0]
        )

    def remove(self, thread_id: str) -> bool:
        """Drop one thread's binding row; True when a row went away."""
        cursor = self._conn.execute(
            "DELETE FROM thread_worktrees WHERE thread_id=?", (thread_id,)
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def base_workspaces(self) -> list[str]:
        """Every distinct base workspace holding a binding row, sorted.

        The startup prune's input: one ``git worktree prune`` per
        repository any binding (active or terminal) names clears the
        administrative entries a hand-deleted directory or a crashed
        removal left behind."""
        rows = self._conn.execute(
            "SELECT DISTINCT base_workspace FROM thread_worktrees "
            "ORDER BY base_workspace"
        ).fetchall()
        return [str(row[0]) for row in rows]

    def remove_for_workspace(self, base_workspace: str) -> int:
        """Drop every binding of one base workspace (project removal);
        returns how many went. The caller is expected to have discarded
        the worktrees themselves first; leftover rows must not outlive
        their project."""
        cursor = self._conn.execute(
            "DELETE FROM thread_worktrees WHERE base_workspace=?", (base_workspace,)
        )
        self._conn.commit()
        return cursor.rowcount

    def close(self) -> None:
        """Close the underlying connection."""
        self._conn.close()


TASK_STATUS_RUNNING = "running"
"""A task row whose process is (as far as the record says) still alive."""

TASK_STATUS_EXITED = "exited"
"""A task row whose process ended on its own."""

TASK_STATUS_STOPPED = "stopped"
"""A task row whose process was killed through a stop request."""

TASK_STATUS_ORPHANED = "orphaned"
"""A task row left behind by a dead process; terminal, pid disclosed only."""

TASK_TERMINAL_STATUSES = frozenset({TASK_STATUS_EXITED, TASK_STATUS_STOPPED, TASK_STATUS_ORPHANED})
"""Statuses a row keeps forever once set: terminal rows are never rewritten."""

_TASKS_DDL = """
CREATE TABLE IF NOT EXISTS terminal_tasks (
  task_id TEXT PRIMARY KEY,
  workspace TEXT NOT NULL,
  name TEXT,
  command TEXT NOT NULL,
  pid INTEGER NOT NULL,
  status TEXT NOT NULL,
  exit_code INTEGER,
  started_at REAL NOT NULL,
  ended_at REAL,
  stdout_tail TEXT,
  stderr_tail TEXT,
  started_by_run TEXT,
  started_by_thread TEXT
);
CREATE INDEX IF NOT EXISTS terminal_tasks_workspace ON terminal_tasks(workspace);
"""


@dataclass
class TerminalTaskRecord:
    """One background terminal task as it persists (or lives in memory).

    ``workspace`` is stored normcased: task visibility is per workspace,
    case-insensitively on Windows. ``stdout_tail``/``stderr_tail`` hold the
    decoded last-bytes snapshot taken when the task reached a terminal
    status; ``started_by_run``/``started_by_thread`` are audit provenance
    for the run whose tool call spawned the task.
    ``stop_reason`` is memory-only (no column backs it): the stopper's
    stated reason, carried on live records so exit observers can report
    who ended a task; rows read back from the store leave it None.
    """

    task_id: str
    workspace: str
    name: str | None
    command: str
    pid: int
    status: str
    exit_code: int | None
    started_at: float
    ended_at: float | None
    stdout_tail: str | None
    stderr_tail: str | None
    started_by_run: str | None
    started_by_thread: str | None
    stop_reason: str | None = None


class TerminalTaskStore:
    """Durable registry of background terminal tasks.

    One connection, one writer: the terminal task manager owns this store
    and is the only component that writes it (spawn inserts the running
    row, supervision finishes it), the same discipline the intent journal
    and the event store follow. With ``db_path=None`` rows live in process
    memory only - nothing survives a restart, matching what the in-memory
    mode of the surrounding runtime gives every other persisted thing.

    Terminal statuses are immutable here: ``finish`` and the orphan sweep
    only ever rewrite rows still marked running, so a finished story can
    never be retold.
    """

    def __init__(self, db_path: str | Path | None) -> None:
        self._memory_rows: dict[str, TerminalTaskRecord] | None = None
        if db_path is None:
            self.conn: sqlite3.Connection | None = None
            self._memory_rows = {}
            return
        self.conn = _connect(db_path)
        self.conn.executescript(_TASKS_DDL)
        self.conn.commit()

    def insert(self, record: TerminalTaskRecord) -> None:
        """Record one freshly spawned task in the running state."""
        if self._memory_rows is not None:
            self._memory_rows[record.task_id] = replace(record)
            return
        assert self.conn is not None
        self.conn.execute(
            "INSERT INTO terminal_tasks "
            "(task_id, workspace, name, command, pid, status, exit_code, "
            " started_at, ended_at, stdout_tail, stderr_tail, "
            " started_by_run, started_by_thread) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                record.task_id, record.workspace, record.name, record.command,
                record.pid, record.status, record.exit_code, record.started_at,
                record.ended_at, record.stdout_tail, record.stderr_tail,
                record.started_by_run, record.started_by_thread,
            ),
        )
        self.conn.commit()

    def get(self, task_id: str) -> TerminalTaskRecord | None:
        """One task record, or None when the id is unknown."""
        if self._memory_rows is not None:
            return (
                replace(self._memory_rows[task_id])
                if task_id in self._memory_rows
                else None
            )
        assert self.conn is not None
        row = self.conn.execute(
            "SELECT task_id, workspace, name, command, pid, status, exit_code, "
            "started_at, ended_at, stdout_tail, stderr_tail, "
            "started_by_run, started_by_thread FROM terminal_tasks WHERE task_id=?",
            (task_id,),
        ).fetchone()
        return TerminalTaskRecord(*row) if row is not None else None

    def list_for_workspace(self, workspace: str) -> list[TerminalTaskRecord]:
        """Every task of one workspace (normcased key), oldest first."""
        if self._memory_rows is not None:
            rows = [r for r in self._memory_rows.values() if r.workspace == workspace]
        else:
            assert self.conn is not None
            rows = [
                TerminalTaskRecord(*row)
                for row in self.conn.execute(
                    "SELECT task_id, workspace, name, command, pid, status, exit_code, "
                    "started_at, ended_at, stdout_tail, stderr_tail, "
                    "started_by_run, started_by_thread FROM terminal_tasks "
                    "WHERE workspace=? ORDER BY started_at, task_id",
                    (workspace,),
                ).fetchall()
            ]
        return sorted(rows, key=lambda r: (r.started_at, r.task_id))

    def list_all(self) -> list[TerminalTaskRecord]:
        """Every task record, oldest first."""
        if self._memory_rows is not None:
            rows = list(self._memory_rows.values())
        else:
            assert self.conn is not None
            rows = [
                TerminalTaskRecord(*row)
                for row in self.conn.execute(
                    "SELECT task_id, workspace, name, command, pid, status, exit_code, "
                    "started_at, ended_at, stdout_tail, stderr_tail, "
                    "started_by_run, started_by_thread FROM terminal_tasks "
                    "ORDER BY started_at, task_id"
                ).fetchall()
            ]
        return sorted(rows, key=lambda r: (r.started_at, r.task_id))

    def finish(
        self,
        task_id: str,
        *,
        status: str,
        exit_code: int | None,
        stdout_tail: str | None,
        stderr_tail: str | None,
    ) -> bool:
        """Move one running row to a terminal status; True when it moved.

        A row already terminal (or unknown) is left untouched: the first
        recorded outcome is the story that stands, and a late second
        opinion (a racing stop against a natural exit, a replay after a
        crash) must never rewrite it.
        """
        if status not in TASK_TERMINAL_STATUSES:
            raise ValueError(f"{status!r} is not a terminal task status")
        ended_at = time.time()
        if self._memory_rows is not None:
            row = self._memory_rows.get(task_id)
            if row is None or row.status != TASK_STATUS_RUNNING:
                return False
            self._memory_rows[task_id] = replace(
                row,
                status=status,
                exit_code=exit_code,
                ended_at=ended_at,
                stdout_tail=stdout_tail,
                stderr_tail=stderr_tail,
            )
            return True
        assert self.conn is not None
        cursor = self.conn.execute(
            "UPDATE terminal_tasks SET status=?, exit_code=?, ended_at=?, "
            "stdout_tail=?, stderr_tail=? WHERE task_id=? AND status=?",
            (
                status, exit_code, ended_at, stdout_tail, stderr_tail,
                task_id, TASK_STATUS_RUNNING,
            ),
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def mark_running_orphaned(self) -> int:
        """Flip every running row to orphaned; returns how many moved.

        The startup sweep: rows still marked running belong to processes
        spawned by a previous process that died without finishing them.
        The pid stays disclosed for manual cleanup, but the ids can never
        be stopped through the manager again - a reused pid on this
        platform would make a blind kill unsafe.
        """
        ended_at = time.time()
        if self._memory_rows is not None:
            moved = 0
            for task_id, row in list(self._memory_rows.items()):
                if row.status == TASK_STATUS_RUNNING:
                    self._memory_rows[task_id] = replace(
                        row, status=TASK_STATUS_ORPHANED, ended_at=ended_at
                    )
                    moved += 1
            return moved
        assert self.conn is not None
        cursor = self.conn.execute(
            "UPDATE terminal_tasks SET status=?, ended_at=COALESCE(ended_at, ?) "
            "WHERE status=?",
            (TASK_STATUS_ORPHANED, ended_at, TASK_STATUS_RUNNING),
        )
        self.conn.commit()
        return cursor.rowcount

    def remove_for_workspace(self, workspace: str) -> int:
        """Drop every task row of one workspace; returns how many went.

        Called only after the caller has made sure nothing in the
        workspace is still running: the rows of a removed project must
        not outlive it (a workspace recreated at the same path would
        inherit a foreign task history).
        """
        if self._memory_rows is not None:
            doomed = [
                task_id
                for task_id, row in self._memory_rows.items()
                if row.workspace == workspace
            ]
            for task_id in doomed:
                self._memory_rows.pop(task_id, None)
            return len(doomed)
        assert self.conn is not None
        cursor = self.conn.execute(
            "DELETE FROM terminal_tasks WHERE workspace=?", (workspace,)
        )
        self.conn.commit()
        return cursor.rowcount

    def close(self) -> None:
        """Close this store's connection (a no-op in memory mode)."""
        if self.conn is not None:
            self.conn.close()


QUEUE_KIND_AFTER_RUN = "after_run"
"""A queued row: run its task when the thread's next run slot opens."""

QUEUE_KIND_STEER = "steer"
"""A steering row: inject its text into the target run's next model turn."""

QUEUE_STATUS_PENDING = "pending"
QUEUE_STATUS_DISPATCHED = "dispatched"
"""A row whose work left the queue: an after_run row got its own run, a
steer row was delivered into its target run's conversation."""

QUEUE_STATUS_CONSUMED = "consumed"
"""A steer row whose message was found already in the thread state - the
mid-run confirmation of a delivery an earlier superstep committed."""

QUEUE_STATUS_CANCELED = "canceled"

_QUEUE_TERMINAL_RUN_STATUSES = ("completed", "failed", "cancelled", "refused")
"""The runs table's terminal vocabulary, spelled as that table stores it.
Kept as literals here so the storage layer does not import the event
vocabulary that owns the names; the two must move together."""

_QUEUE_DDL = """
CREATE TABLE IF NOT EXISTS thread_queue (
  item_id TEXT PRIMARY KEY,
  thread_id TEXT NOT NULL,
  kind TEXT NOT NULL CHECK(kind IN ('after_run','steer')),
  target_run_id TEXT,
  task TEXT NOT NULL,
  permission_mode TEXT,
  model_profile TEXT,
  status TEXT NOT NULL DEFAULT 'pending',
  created_at REAL NOT NULL,
  updated_at REAL
);
CREATE INDEX IF NOT EXISTS thread_queue_thread ON thread_queue(thread_id, status, created_at);
"""

_QUEUE_COLUMNS = (
    "item_id, thread_id, kind, target_run_id, task, permission_mode, "
    "model_profile, status, created_at, updated_at"
)


class TaskQueueStore:
    """The durable thread queue: steering input and tasks waiting for a run.

    Two kinds of rows share one table. A ``steer`` row targets a live run
    and is drained into that run's conversation at its next model turn; an
    ``after_run`` row holds a whole task that runs when the thread's next
    run slot opens. The lifecycle is: ``pending`` until the work leaves
    the queue (``dispatched``/``consumed``) or is dropped (``canceled``);
    a steer row whose target run ended before delivery flips back into a
    pending ``after_run`` row, because user input is never silently lost.

    One connection, one discipline: the writers are the runner's drain
    and settlement and the queue manager's dispatch, and every write
    they issue runs off the serving loop (``asyncio.to_thread``) so a
    busy page of the database can never stall the loop that also drives
    the checkpointer - each statement retries past the busy ceiling
    besides, as belt under the offload. With ``db_path=None`` rows live
    in process memory only, matching the in-memory degradation of every
    other persisted thing.
    """

    def __init__(self, db_path: str | Path | None) -> None:
        self._memory_rows: dict[str, dict] | None = None
        if db_path is None:
            self.conn: sqlite3.Connection | None = None
            self._memory_rows = {}
            return
        self.conn = _connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_QUEUE_DDL)
        self.conn.commit()

    def enqueue(
        self,
        thread_id: str,
        task: str,
        *,
        kind: str,
        target_run_id: str | None = None,
        permission_mode: str | None = None,
        model_profile: str | None = None,
    ) -> dict:
        """Insert one pending row and return it as a dict.

        The item id is derived from the wall clock so it is unique in
        practice and monotonic alongside ``created_at``, which keeps the
        (created_at, item_id) queue order stable even when two rapid
        enqueues share one float timestamp. The nanosecond count is
        zero-padded to a fixed width so lexicographic order equals
        numeric order across a digit-width boundary; ids issued before
        the padding are already at the current width, so no migration is
        needed.
        """
        if kind not in (QUEUE_KIND_AFTER_RUN, QUEUE_KIND_STEER):
            raise ValueError(f"unknown queue kind {kind!r}")
        now = time.time()
        row = {
            "item_id": f"q-{time.time_ns():019d}",
            "thread_id": thread_id,
            "kind": kind,
            "target_run_id": target_run_id,
            "task": task,
            "permission_mode": permission_mode,
            "model_profile": model_profile,
            "status": QUEUE_STATUS_PENDING,
            "created_at": now,
            "updated_at": now,
        }
        if self._memory_rows is not None:
            self._memory_rows[row["item_id"]] = dict(row)
            return dict(row)
        conn = self.conn
        assert conn is not None

        def _insert() -> None:
            conn.execute(
                f"INSERT INTO thread_queue ({_QUEUE_COLUMNS}) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                tuple(row[column] for column in _QUEUE_COLUMNS.split(", ")),
            )
            conn.commit()

        _retry_locked(_insert)
        return row

    def get(self, item_id: str) -> dict | None:
        """One row by id, or None; the queue's read side for guards."""
        if self._memory_rows is not None:
            row = self._memory_rows.get(item_id)
            return dict(row) if row is not None else None
        assert self.conn is not None
        found = self.conn.execute(
            f"SELECT {_QUEUE_COLUMNS} FROM thread_queue WHERE item_id=?", (item_id,)
        ).fetchone()
        return dict(found) if found is not None else None

    def pending_for_thread(self, thread_id: str) -> list[dict]:
        """Every pending row of one thread, oldest first (any kind)."""
        return self._pending(thread_id)

    def pending_threads(self) -> list[str]:
        """Thread ids that still have a pending row, oldest row first.

        The startup scan's iterator: every thread named here gets its
        stale steering flipped and its waiting tasks considered."""
        if self._memory_rows is not None:
            entries = sorted(
                (row["created_at"], row["item_id"], row["thread_id"])
                for row in self._memory_rows.values()
                if row["status"] == QUEUE_STATUS_PENDING
            )
        else:
            assert self.conn is not None
            entries = sorted(
                tuple(row)
                for row in self.conn.execute(
                    "SELECT MIN(created_at), MIN(item_id), thread_id "
                    "FROM thread_queue WHERE status=? GROUP BY thread_id",
                    (QUEUE_STATUS_PENDING,),
                )
            )
        return [thread_id for _, _, thread_id in entries]

    def pending_steers(self, thread_id: str, run_id: str) -> list[dict]:
        """The still-pending steer rows targeting one run, oldest first."""
        return self._pending(thread_id, kind=QUEUE_KIND_STEER, target_run_id=run_id)

    def claim_next(self, thread_id: str) -> dict | None:
        """The oldest pending after_run row, or None when none waits.

        A selection, not a mutation: the caller starts the run and then
        confirms with :meth:`mark_dispatched`, so a start the thread
        refuses (busy) simply leaves the row pending for the next slot.
        """
        rows = self._pending(thread_id, kind=QUEUE_KIND_AFTER_RUN, limit=1)
        return rows[0] if rows else None

    def mark_dispatched(self, item_id: str) -> bool:
        """Move one pending row to dispatched; True when it moved."""
        return self._update_status(item_id, QUEUE_STATUS_DISPATCHED) > 0

    def attach_run(self, item_id: str, run_id: str) -> bool:
        """Record the run a dispatched claim started; True when it attached.

        The claim precedes the start, so the receipt exists before any
        side effect; the attached run id lets startup healing tell a
        crash-after-start (keep the claim) from a crash-before-start
        (requeue) without guessing from task text.
        """
        now = time.time()
        if self._memory_rows is not None:
            row = self._memory_rows.get(item_id)
            if row is None or row["status"] != QUEUE_STATUS_DISPATCHED:
                return False
            row.update(target_run_id=run_id, updated_at=now)
            return True
        conn = self.conn
        assert conn is not None

        def _attach() -> int:
            cursor = conn.execute(
                "UPDATE thread_queue SET target_run_id=?, updated_at=? "
                "WHERE item_id=? AND status=?",
                (run_id, now, item_id, QUEUE_STATUS_DISPATCHED),
            )
            conn.commit()
            return cursor.rowcount

        return _retry_locked(_attach) > 0

    def requeue(self, item_id: str) -> bool:
        """Return an unattached dispatched claim to pending; True when moved.

        Only a claim with no run attached may go back: once a run exists
        the task ran, and requeueing would execute it a second time.
        """
        now = time.time()
        if self._memory_rows is not None:
            row = self._memory_rows.get(item_id)
            if (
                row is None
                or row["status"] != QUEUE_STATUS_DISPATCHED
                or row["target_run_id"] is not None
            ):
                return False
            row.update(status=QUEUE_STATUS_PENDING, updated_at=now)
            return True
        conn = self.conn
        assert conn is not None

        def _requeue() -> int:
            cursor = conn.execute(
                "UPDATE thread_queue SET status=?, updated_at=? "
                "WHERE item_id=? AND status=? AND target_run_id IS NULL",
                (QUEUE_STATUS_PENDING, now, item_id, QUEUE_STATUS_DISPATCHED),
            )
            conn.commit()
            return cursor.rowcount

        return _retry_locked(_requeue) > 0

    def dispatched_for_thread(self, thread_id: str) -> list[dict]:
        """Dispatched after_run rows of one thread, oldest first."""
        if self._memory_rows is not None:
            rows = [
                dict(row)
                for row in self._memory_rows.values()
                if row["thread_id"] == thread_id
                and row["status"] == QUEUE_STATUS_DISPATCHED
                and row["kind"] == QUEUE_KIND_AFTER_RUN
            ]
        else:
            assert self.conn is not None
            rows = [
                dict(row)
                for row in self.conn.execute(
                    f"SELECT {_QUEUE_COLUMNS} FROM thread_queue "
                    "WHERE thread_id=? AND status=? AND kind=? "
                    "ORDER BY created_at, item_id",
                    (thread_id, QUEUE_STATUS_DISPATCHED, QUEUE_KIND_AFTER_RUN),
                ).fetchall()
            ]
        rows.sort(key=lambda row: (row["created_at"], row["item_id"]))
        return rows

    def dispatched_threads(self) -> list[str]:
        """Thread ids holding a dispatched after_run row, oldest first.

        The startup healing iterator: a crash between claim and attach
        leaves a row this scan must resolve even when nothing is pending.
        """
        if self._memory_rows is not None:
            entries = sorted(
                (row["created_at"], row["item_id"], row["thread_id"])
                for row in self._memory_rows.values()
                if row["status"] == QUEUE_STATUS_DISPATCHED
                and row["kind"] == QUEUE_KIND_AFTER_RUN
            )
        else:
            assert self.conn is not None
            entries = sorted(
                tuple(row)
                for row in self.conn.execute(
                    "SELECT MIN(created_at), MIN(item_id), thread_id "
                    "FROM thread_queue WHERE status=? AND kind=? GROUP BY thread_id",
                    (QUEUE_STATUS_DISPATCHED, QUEUE_KIND_AFTER_RUN),
                )
            )
        return [thread_id for _, _, thread_id in entries]

    def cancel(self, item_id: str) -> bool:
        """Drop one pending row by user request; True when it moved.

        Only pending rows cancel: a row already dispatched is running as
        its own run (cancel the run, not the queue row), and terminal
        statuses never rewrite.
        """
        return self._update_status(item_id, QUEUE_STATUS_CANCELED) > 0

    def mark_consumed(self, thread_id: str, item_ids: list[str]) -> int:
        """Settle pending steer rows whose delivery an earlier superstep
        of the run already committed; returns how many moved."""
        return self._settle_items(
            thread_id, item_ids, target_run_id=None, status=QUEUE_STATUS_CONSUMED
        )

    def settle_steers(self, thread_id: str, run_id: str, item_ids: list[str]) -> int:
        """Mark the run's delivered steer rows dispatched at run end.

        ``item_ids`` are the queue ids whose ``steer-`` message reached the
        run's final state; rows still pending that the state does not vouch
        for are left alone (the caller flips those back into queued tasks).
        """
        return self._settle_items(
            thread_id, item_ids, target_run_id=run_id, status=QUEUE_STATUS_DISPATCHED
        )

    def flip_stale_steers(self, thread_id: str, run_id: str | None = None) -> list[dict]:
        """Turn undelivered steer rows back into pending after_run rows.

        With ``run_id`` the caller asserts that run just ended, and its
        still-pending steer rows flip unconditionally. Without it, the
        runs table decides: every pending steer row of the thread whose
        target run has already reached a terminal status flips, which
        also heals rows orphaned by a crash or a restart. The text never
        changes - only its delivery path does. Returns the flipped rows
        (as they now stand) so callers can report each one.
        """
        stale: list[str]
        if run_id is not None:
            stale = [run_id]
        else:
            stale = self._terminal_targets(thread_id)
        if not stale:
            return []
        if self._memory_rows is not None:
            flipped: list[dict] = []
            now = time.time()
            for row in self._memory_rows.values():
                if (
                    row["thread_id"] == thread_id
                    and row["kind"] == QUEUE_KIND_STEER
                    and row["status"] == QUEUE_STATUS_PENDING
                    and row["target_run_id"] in stale
                ):
                    row.update(
                        kind=QUEUE_KIND_AFTER_RUN,
                        target_run_id=None,
                        updated_at=now,
                    )
                    flipped.append(dict(row))
            return flipped
        conn = self.conn
        assert conn is not None

        def _flip() -> list[dict]:
            cursor = conn.execute(
                "UPDATE thread_queue SET kind=?, target_run_id=NULL, updated_at=? "
                "WHERE thread_id=? AND kind=? AND status=? AND target_run_id IN "
                f"({', '.join('?' * len(stale))}) RETURNING {_QUEUE_COLUMNS}",
                (
                    QUEUE_KIND_AFTER_RUN, time.time(), thread_id, QUEUE_KIND_STEER,
                    QUEUE_STATUS_PENDING, *stale,
                ),
            )
            flipped = [dict(row) for row in cursor.fetchall()]
            conn.commit()
            return flipped

        return _retry_locked(_flip)

    def remove_thread(self, thread_id: str) -> int:
        """Drop every queue row of one thread (session removal); returns
        how many went."""
        if self._memory_rows is not None:
            doomed = [
                item_id
                for item_id, row in self._memory_rows.items()
                if row["thread_id"] == thread_id
            ]
            for item_id in doomed:
                self._memory_rows.pop(item_id, None)
            return len(doomed)
        conn = self.conn
        assert conn is not None

        def _delete() -> int:
            cursor = conn.execute(
                "DELETE FROM thread_queue WHERE thread_id=?", (thread_id,)
            )
            conn.commit()
            return cursor.rowcount

        return _retry_locked(_delete)

    def close(self) -> None:
        """Close this store's connection (a no-op in memory mode)."""
        if self.conn is not None:
            self.conn.close()

    def _pending(
        self,
        thread_id: str,
        *,
        kind: str | None = None,
        target_run_id: str | None = None,
        limit: int | None = None,
    ) -> list[dict]:
        """Pending rows of one thread, oldest first, optionally narrowed."""
        if self._memory_rows is not None:
            rows = [
                dict(row)
                for row in self._memory_rows.values()
                if row["thread_id"] == thread_id
                and row["status"] == QUEUE_STATUS_PENDING
                and (kind is None or row["kind"] == kind)
                and (target_run_id is None or row["target_run_id"] == target_run_id)
            ]
        else:
            assert self.conn is not None
            clauses = ["thread_id=?", "status=?"]
            params: list[Any] = [thread_id, QUEUE_STATUS_PENDING]
            if kind is not None:
                clauses.append("kind=?")
                params.append(kind)
            if target_run_id is not None:
                clauses.append("target_run_id=?")
                params.append(target_run_id)
            sql = (
                f"SELECT {_QUEUE_COLUMNS} FROM thread_queue "
                f"WHERE {' AND '.join(clauses)} ORDER BY created_at, item_id"
            )
            if limit is not None:
                sql += f" LIMIT {int(limit)}"
            rows = [dict(row) for row in self.conn.execute(sql, params).fetchall()]
        rows.sort(key=lambda row: (row["created_at"], row["item_id"]))
        return rows[:limit] if limit is not None else rows

    def _update_status(self, item_id: str, status: str) -> int:
        """Move one pending row to a status; returns how many moved."""
        if self._memory_rows is not None:
            row = self._memory_rows.get(item_id)
            if row is None or row["status"] != QUEUE_STATUS_PENDING:
                return 0
            row.update(status=status, updated_at=time.time())
            return 1
        conn = self.conn
        assert conn is not None

        def _update() -> int:
            cursor = conn.execute(
                "UPDATE thread_queue SET status=?, updated_at=? WHERE item_id=? AND status=?",
                (status, time.time(), item_id, QUEUE_STATUS_PENDING),
            )
            conn.commit()
            return cursor.rowcount

        return _retry_locked(_update)

    def _settle_items(
        self,
        thread_id: str,
        item_ids: list[str],
        *,
        target_run_id: str | None,
        status: str,
    ) -> int:
        """Move the named pending steer rows of one thread to ``status``,
        narrowed to one target run when the caller names one."""
        if not item_ids:
            return 0
        now = time.time()
        if self._memory_rows is not None:
            moved = 0
            for item_id in item_ids:
                row = self._memory_rows.get(item_id)
                if row is None or row["status"] != QUEUE_STATUS_PENDING:
                    continue
                if row["thread_id"] != thread_id or row["kind"] != QUEUE_KIND_STEER:
                    continue
                if target_run_id is not None and row["target_run_id"] != target_run_id:
                    continue
                row.update(status=status, updated_at=now)
                moved += 1
            return moved
        conn = self.conn
        assert conn is not None
        placeholders = ", ".join("?" * len(item_ids))
        run_clause = "AND target_run_id=? " if target_run_id is not None else ""
        run_params: tuple = (target_run_id,) if target_run_id is not None else ()

        def _settle() -> int:
            cursor = conn.execute(
                "UPDATE thread_queue SET status=?, updated_at=? "
                "WHERE thread_id=? AND kind=? AND status=? "
                f"{run_clause}AND item_id IN ({placeholders})",
                (status, now, thread_id, QUEUE_KIND_STEER, QUEUE_STATUS_PENDING,
                 *run_params, *item_ids),
            )
            conn.commit()
            return cursor.rowcount

        return _retry_locked(_settle)

    def _terminal_targets(self, thread_id: str) -> list[str]:
        """Target run ids of the thread's pending steer rows whose run row
        says the run already ended (read-only view of the runs table)."""
        if self._memory_rows is not None:
            return []  # no runs table exists to consult in memory mode
        assert self.conn is not None
        targets = {
            row["target_run_id"]
            for row in self._pending(thread_id, kind=QUEUE_KIND_STEER)
            if row["target_run_id"]
        }
        if not targets:
            return []
        placeholders = ", ".join("?" * len(targets))
        try:
            rows = self.conn.execute(
                f"SELECT run_id, status FROM runs WHERE run_id IN ({placeholders})",
                tuple(targets),
            ).fetchall()
        except sqlite3.OperationalError:
            return []  # the runs table does not exist yet: nothing is terminal
        return [
            run_id
            for run_id, status in rows
            if status in _QUEUE_TERMINAL_RUN_STATUSES
        ]
