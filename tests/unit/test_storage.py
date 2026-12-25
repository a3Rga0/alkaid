"""Unit tests for the SQLite intent journal and thread registry."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from alkaid.runtime.storage import (
    ModelProfileStore,
    SqliteIntentLedger,
    ThreadRegistry,
    _connect,
)


def _open(db_path: Path) -> SqliteIntentLedger:
    return SqliteIntentLedger(db_path)


def test_connections_run_wal_with_normal_synchronous(tmp_path: Path):
    """The runner commits one row per streamed token on the loop thread, so
    a connection must not fsync on every commit: WAL plus
    synchronous=NORMAL keeps the database consistent and gives up only the
    last transactions on power loss."""
    conn = _connect(tmp_path / "pragmas.db")
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        # 0=OFF, 1=NORMAL, 2=FULL, 3=EXTRA
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1
    finally:
        conn.close()


def test_fresh_call_executes_and_the_claim_survives_a_reopen(tmp_path: Path):
    db = tmp_path / "ledger.db"
    ledger = _open(db)
    try:
        assert ledger.enter("t1", "c1", "write_file", {"path": "a"}).action == "execute"
    finally:
        ledger.close()
    ledger = _open(db)
    try:
        record = ledger.lookup("t1", "c1")
        assert record.status == "running"
        assert record.tool_name == "write_file"
        assert record.args == {"path": "a"}
    finally:
        ledger.close()


def test_unfinished_claim_is_refused_as_uncertain(tmp_path: Path):
    db = tmp_path / "ledger.db"
    ledger = _open(db)
    try:
        ledger.enter("t1", "c1", "write_file", {})
    finally:
        ledger.close()
    ledger = _open(db)
    try:
        assert ledger.enter("t1", "c1", "write_file", {}).action == "uncertain"
    finally:
        ledger.close()


def test_done_record_is_reused_with_its_content(tmp_path: Path):
    db = tmp_path / "ledger.db"
    ledger = _open(db)
    try:
        ledger.enter("t1", "c1", "write_file", {})
        ledger.done("t1", "c1", "wrote 3 lines", {"bytes": 30})
        ledger.enter("t1", "c2", "run_command", {})
        ledger.done(
            "t1", "c2", '{"error": {"code": "INVALID_ARGUMENT"}}', result_status="error"
        )
    finally:
        ledger.close()
    ledger = _open(db)
    try:
        outcome = ledger.enter("t1", "c1", "write_file", {})
        assert outcome.action == "reuse"
        assert outcome.result_content == "wrote 3 lines"
        assert outcome.result_status == "success"
        record = ledger.lookup("t1", "c1")
        assert record.artifact == {"bytes": 30}
        # an error outcome replays with its error flag, never as a success
        error_outcome = ledger.enter("t1", "c2", "run_command", {})
        assert error_outcome.action == "reuse"
        assert error_outcome.result_status == "error"
    finally:
        ledger.close()


def test_records_are_scoped_by_thread_and_survive_reopen(tmp_path: Path):
    db = tmp_path / "ledger.db"
    ledger = _open(db)
    try:
        ledger.enter("t1", "shared", "write_file", {})
        ledger.enter("t2", "shared", "write_file", {})
        ledger.done("t1", "shared", "t1 result")
    finally:
        ledger.close()
    ledger = _open(db)
    try:
        assert ledger.lookup("t1", "shared").status == "done"
        assert ledger.lookup("t2", "shared").status == "running"
        assert [r.thread_id for r in ledger.records()] == ["t1", "t2"]
        assert [r.thread_id for r in ledger.records("t2")] == ["t2"]
    finally:
        ledger.close()


def test_same_call_id_in_two_threads_is_two_records(tmp_path: Path):
    db = tmp_path / "ledger.db"
    ledger = _open(db)
    try:
        assert ledger.enter("t1", "call_1", "write_file", {}).action == "execute"
        # the same model-generated id in another thread is another call
        assert ledger.enter("t2", "call_1", "write_file", {}).action == "execute"
    finally:
        ledger.close()


def test_done_without_claim_is_an_error(tmp_path: Path):
    ledger = _open(tmp_path / "ledger.db")
    try:
        with pytest.raises(KeyError, match="without being claimed"):
            ledger.done("t1", "ghost", "never ran")
    finally:
        ledger.close()


def test_non_string_content_is_stored_as_text_not_lost(tmp_path: Path):
    db = tmp_path / "ledger.db"
    ledger = _open(db)
    try:
        ledger.enter("t1", "c1", "read_file", {})
        ledger.done("t1", "c1", ["block", "list"])
    finally:
        ledger.close()
    ledger = _open(db)
    try:
        outcome = ledger.enter("t1", "c1", "read_file", {})
        assert outcome.action == "reuse"
        assert isinstance(outcome.result_content, str)
        assert "block" in outcome.result_content
    finally:
        ledger.close()


def test_remove_thread_drops_only_that_threads_rows(tmp_path: Path):
    db = tmp_path / "ledger.db"
    ledger = _open(db)
    try:
        ledger.enter("t1", "c1", "write_file", {})
        ledger.enter("t2", "c2", "write_file", {})
        ledger.remove_thread("t1")
        assert ledger.lookup("t1", "c1") is None
        assert ledger.lookup("t2", "c2") is not None
    finally:
        ledger.close()


def test_journal_runs_in_wal_mode(tmp_path: Path):
    ledger = _open(tmp_path / "ledger.db")
    try:
        mode = ledger.conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode.lower() == "wal"
    finally:
        ledger.close()


def test_registry_keeps_the_first_title_and_bumps_activity(tmp_path: Path):
    db = tmp_path / "threads.db"
    registry = ThreadRegistry(db)
    try:
        registry.register("t1", "first task", "C:/work")
        registry.register("t1", "later turn", "C:/work")
        assert registry.workspace_for("t1") == "C:/work"
        assert registry.list_threads()[0].title == "first task"
        before = registry.list_threads()[0].last_active_at
        registry.touch("t1")
        assert registry.list_threads()[0].last_active_at >= before
    finally:
        registry.close()


def test_registry_lists_most_recent_first_and_removes(tmp_path: Path):
    db = tmp_path / "threads.db"
    registry = ThreadRegistry(db)
    try:
        registry.register("old", "older task", "C:/work")
        registry.register("new", "newer task", "C:/work")
        assert [row.thread_id for row in registry.list_threads()] == ["new", "old"]
        assert registry.remove("new") is True
        assert registry.remove("new") is False
        assert [row.thread_id for row in registry.list_threads()] == ["old"]
        assert registry.workspace_for("new") is None
    finally:
        registry.close()


def test_registry_tables_do_not_collide_with_the_checkpointer(tmp_path: Path):
    """The journal and registry live in the same file as the checkpointer
    without sharing tables: each owns its own namespace."""
    db = str(tmp_path / "shared.db")
    with SqliteSaver.from_conn_string(db) as saver:
        saver.setup()
    _open(tmp_path / "shared.db").close()
    ThreadRegistry(tmp_path / "shared.db").close()
    conn = sqlite3.connect(db)
    try:
        names = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert {"checkpoints", "writes", "intent_ledger", "threads"} <= names
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# model profiles
# ---------------------------------------------------------------------------


def test_model_profiles_context_columns_roundtrip(tmp_path: Path):
    """The context-limit columns survive an upsert/read roundtrip exactly,
    and leaving them unset stores NULL (None on the way out)."""
    store = ModelProfileStore(tmp_path / "profiles.db")
    try:
        saved = store.upsert(
            "big-window",
            label="Big Window",
            model="glm-5.3",
            base_url="https://open.bigmodel.cn/api/paas/v4",
            api_key="sk-x",
            extra_body={"thinking": {"type": "disabled"}},
            context_window=200_000,
            max_output_tokens=8_192,
            compaction_ratio=0.8,
        )
        assert saved["context_window"] == 200_000
        assert saved["max_output_tokens"] == 8_192
        assert saved["compaction_ratio"] == 0.8

        store.upsert(
            "plain",
            label="Plain",
            model="deepseek-chat",
            base_url="https://api.deepseek.com/v1",
            api_key=None,
            extra_body=None,
        )
        listed = {p["id"]: p for p in store.list()}
        assert listed["big-window"]["context_window"] == 200_000
        assert listed["big-window"]["max_output_tokens"] == 8_192
        assert listed["big-window"]["compaction_ratio"] == 0.8
        assert listed["plain"]["context_window"] is None
        assert listed["plain"]["max_output_tokens"] is None
        assert listed["plain"]["compaction_ratio"] is None

        creds = store.credentials("big-window")
        assert creds is not None
        assert creds["context_window"] == 200_000
        assert creds["max_output_tokens"] == 8_192
        assert creds["compaction_ratio"] == 0.8
    finally:
        store.close()


def test_model_profiles_migration_adds_columns(tmp_path: Path):
    """A database created before the context columns existed is migrated on
    the next open: the three columns appear, old rows read None, and new
    writes roundtrip through them."""
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db))
    try:
        conn.execute(
            "CREATE TABLE model_profiles ("
            "id TEXT PRIMARY KEY, label TEXT NOT NULL, model TEXT NOT NULL, "
            "base_url TEXT NOT NULL, api_key TEXT, extra_body_json TEXT, "
            "created_at REAL NOT NULL, updated_at REAL NOT NULL)"
        )
        conn.execute(
            "INSERT INTO model_profiles (id, label, model, base_url, api_key, "
            "extra_body_json, created_at, updated_at) "
            "VALUES ('old', 'Old', 'glm-5.3', 'https://x', NULL, NULL, 1.0, 1.0)"
        )
        conn.commit()
    finally:
        conn.close()

    store = ModelProfileStore(db)  # the constructor migrates the old table
    try:
        probe = sqlite3.connect(str(db))
        try:
            columns = {row[1] for row in probe.execute("PRAGMA table_info(model_profiles)")}
        finally:
            probe.close()
        assert {"context_window", "max_output_tokens", "compaction_ratio"} <= columns

        legacy = store.get("old")
        assert legacy is not None
        assert legacy["context_window"] is None
        assert legacy["max_output_tokens"] is None
        assert legacy["compaction_ratio"] is None

        saved = store.upsert(
            "old",
            label="Old",
            model="glm-5.3",
            base_url="https://x",
            api_key=None,
            extra_body=None,
            context_window=1_048_576,
            max_output_tokens=4_096,
            compaction_ratio=0.9,
        )
        assert saved["context_window"] == 1_048_576
        assert saved["max_output_tokens"] == 4_096
        assert saved["compaction_ratio"] == 0.9

        # Re-opening runs the same migration again: it must be a no-op.
        reopened = ModelProfileStore(db)
        try:
            assert reopened.get("old")["context_window"] == 1_048_576
        finally:
            reopened.close()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# the thread queue
# ---------------------------------------------------------------------------


def test_task_queue_store_lifecycle(tmp_path: Path):
    """Enqueue order is FIFO, claim_next only serves queued tasks, settle
    and flip move exactly the rows their names say, and thread removal
    clears the queue. Every row is asserted field by field."""
    from alkaid.agent.events import EventStore
    from alkaid.runtime.storage import TaskQueueStore

    db = tmp_path / "queue.db"
    # run rows give the terminality check its facts
    events = EventStore(db)
    try:
        events.create_run("run-done", "t-queue", "original task")
        events.set_run_status("run-done", "completed")
        events.create_run("run-live", "t-queue", "still going")
    finally:
        events.close()

    store = TaskQueueStore(db)
    try:
        first = store.enqueue(
            "t-queue", "first queued", kind="after_run", permission_mode="default"
        )
        second = store.enqueue("t-queue", "second queued", kind="after_run")
        live_steer = store.enqueue(
            "t-queue", "steer the live run", kind="steer", target_run_id="run-live"
        )
        dead_steer = store.enqueue(
            "t-queue", "steer the finished run", kind="steer", target_run_id="run-done"
        )
        # enqueue returns the row exactly as it is stored
        assert first == {
            "item_id": first["item_id"],
            "thread_id": "t-queue",
            "kind": "after_run",
            "target_run_id": None,
            "task": "first queued",
            "permission_mode": "default",
            "model_profile": None,
            "status": "pending",
            "created_at": first["created_at"],
            "updated_at": first["updated_at"],
        }
        assert [r["item_id"] for r in store.pending_for_thread("t-queue")] == [
            first["item_id"],
            second["item_id"],
            live_steer["item_id"],
            dead_steer["item_id"],
        ]

        # claim_next is FIFO and serves only queued-task rows
        assert store.claim_next("t-queue")["item_id"] == first["item_id"]
        assert store.mark_dispatched(first["item_id"]) is True
        assert store.claim_next("t-queue")["item_id"] == second["item_id"]
        dispatched = store.get(first["item_id"])
        assert dispatched is not None
        assert {**dispatched, "updated_at": 0} == {**first, "status": "dispatched", "updated_at": 0}

        # settle consumes exactly the delivered row of that run
        assert store.settle_steers("t-queue", "run-live", [live_steer["item_id"]]) == 1
        settled = store.get(live_steer["item_id"])
        assert settled is not None and settled["status"] == "dispatched"
        assert store.settle_steers("t-queue", "run-live", ["unknown-item"]) == 0

        # drain-time marking settles rows whose message is already in state
        consumed_steer = store.enqueue(
            "t-queue", "already in the state", kind="steer", target_run_id="run-live"
        )
        assert (
            store.mark_consumed("t-queue", [consumed_steer["item_id"], "unknown-item"])
            == 1
        )
        consumed = store.get(consumed_steer["item_id"])
        assert consumed is not None and consumed["status"] == "consumed"

        # flip re-queues only steers whose target run is already terminal,
        # and reports each flipped row as it now stands
        flipped_rows = store.flip_stale_steers("t-queue")
        assert [r["item_id"] for r in flipped_rows] == [dead_steer["item_id"]]
        assert all(r["kind"] == "after_run" for r in flipped_rows)
        flipped = store.get(dead_steer["item_id"])
        assert flipped == {
            "item_id": dead_steer["item_id"],
            "thread_id": "t-queue",
            "kind": "after_run",
            "target_run_id": None,
            "task": "steer the finished run",
            "permission_mode": None,
            "model_profile": None,
            "status": "pending",
            "created_at": dead_steer["created_at"],
            "updated_at": flipped["updated_at"],
        }
        # the run-scoped flip form does the same for a named run
        still_pending = store.enqueue(
            "t-queue", "late steer", kind="steer", target_run_id="run-done"
        )
        assert len(store.flip_stale_steers("t-queue", "run-done")) == 1
        late = store.get(still_pending["item_id"])
        assert late is not None and late["kind"] == "after_run"

        # removal clears the thread's rows and nobody else's
        other = store.enqueue("t-other", "elsewhere", kind="after_run")
        assert store.remove_thread("t-queue") == 6
        assert store.pending_for_thread("t-queue") == []
        assert store.get(other["item_id"]) is not None
    finally:
        store.close()


def test_queue_item_ids_are_fixed_width_and_sort_numerically(tmp_path, monkeypatch):
    """Item ids are zero-padded to a fixed width, so the (created_at,
    item_id) order never inverts when the nanosecond clock crosses a
    digit-width boundary (lexicographic order equals numeric order)."""
    import alkaid.runtime.storage as storage_mod
    from alkaid.runtime.storage import TaskQueueStore

    store = TaskQueueStore(tmp_path / "pad.db")
    try:
        fake_ns = iter([999_999_999_999_999_999, 1_000_000_000_000_000_000])
        monkeypatch.setattr(
            storage_mod.time, "time_ns", lambda: next(fake_ns)
        )
        narrow = store.enqueue("t", "eighteen digits", kind="after_run")
        wide = store.enqueue("t", "nineteen digits", kind="after_run")
        assert narrow["item_id"] == "q-0999999999999999999"
        assert wide["item_id"] == "q-1000000000000000000"
        assert narrow["item_id"] < wide["item_id"]
        assert [r["item_id"] for r in store.pending_for_thread("t")] == [
            narrow["item_id"],
            wide["item_id"],
        ]
    finally:
        store.close()


def test_task_queue_store_memory_mode_keeps_rows_in_process():
    """Without a database the queue degrades to process memory: the same
    lifecycle moves the same rows, and closing is a no-op."""
    from alkaid.runtime.storage import TaskQueueStore

    store = TaskQueueStore(None)
    try:
        queued = store.enqueue("t-mem", "queued task", kind="after_run")
        steer = store.enqueue("t-mem", "course correct", kind="steer", target_run_id="r1")
        assert store.claim_next("t-mem")["item_id"] == queued["item_id"]
        assert store.mark_dispatched(queued["item_id"]) is True
        assert store.settle_steers("t-mem", "r1", [steer["item_id"]]) == 1
        assert store.get(steer["item_id"])["status"] == "dispatched"
        orphan = store.enqueue("t-mem", "never drained", kind="steer", target_run_id="r2")
        assert len(store.flip_stale_steers("t-mem", "r2")) == 1
        assert store.get(orphan["item_id"])["kind"] == "after_run"
        assert store.remove_thread("t-mem") == 3  # every row, whatever its status
    finally:
        store.close()


def test_task_queue_store_rejects_unknown_kinds(tmp_path: Path):
    from alkaid.runtime.storage import TaskQueueStore

    store = TaskQueueStore(tmp_path / "queue.db")
    try:
        with pytest.raises(ValueError, match="unknown queue kind"):
            store.enqueue("t", "task", kind="immediate")
    finally:
        store.close()


def test_task_queue_store_cancel_and_pending_threads(tmp_path: Path):
    """Cancel drops exactly the pending row it names, and the startup
    scan's iterator names every thread with waiting work, oldest first."""
    from alkaid.runtime.storage import TaskQueueStore

    store = TaskQueueStore(tmp_path / "queue.db")
    try:
        first = store.enqueue("t-one", "first", kind="after_run")
        second = store.enqueue("t-one", "second", kind="after_run")
        store.enqueue("t-two", "elsewhere", kind="after_run")
        assert store.pending_threads() == ["t-one", "t-two"]

        assert store.cancel(second["item_id"]) is True
        canceled = store.get(second["item_id"])
        assert canceled is not None and canceled["status"] == "canceled"
        # only pending rows cancel: a terminal row never rewrites
        assert store.cancel(second["item_id"]) is False
        assert store.cancel("unknown-item") is False

        # dispatching the survivor empties the thread's pending set
        assert store.claim_next("t-one")["item_id"] == first["item_id"]
        assert store.mark_dispatched(first["item_id"]) is True
        assert store.cancel(first["item_id"]) is False
        assert store.pending_threads() == ["t-two"]
    finally:
        store.close()


async def test_open_store_serializes_concurrent_setups(tmp_path: Path):
    """Two stores opened concurrently on one fresh database cannot race
    their migration inserts into an integrity error (regression: each
    run opens its own store, so two runs on one fresh database hit this
    head-on). Each round races a fresh file: without the serializer at
    least one round fails with overwhelming probability."""
    import asyncio

    from alkaid.runtime.storage import open_store

    async def race_once(db: Path) -> list[str]:
        async def open_and_read():
            async with open_store(db) as memory_store:
                return await memory_store.alist_namespaces(prefix=("memories",))

        return await asyncio.gather(open_and_read(), open_and_read())

    for round_ in range(12):
        db = tmp_path / f"race-{round_}.db"
        # WAL is a property of the file the production connections set on
        # first touch; mirror it so the racing readers see the same mode.
        conn = sqlite3.connect(str(db))
        try:
            conn.execute("PRAGMA journal_mode=WAL")
        finally:
            conn.close()
        # a racing setup failure raises through the gather and fails here
        results = await race_once(db)
        assert all(isinstance(namespaces, list) for namespaces in results)


def test_thread_budget_upsert_double_null_removes_the_row(tmp_path: Path):
    """A both-null upsert is the no-override state: the row goes away
    entirely (the DELETE semantics) instead of lingering as a phantom
    all-null row reads would have to special-case."""
    from alkaid.runtime.storage import ThreadBudgetStore

    db = tmp_path / "budgets.db"
    store = ThreadBudgetStore(db)
    try:
        row = store.upsert("t1", max_total_tokens=900, max_cost_usd=None)
        assert row["max_total_tokens"] == 900
        assert store.get("t1") is not None

        cleared = store.upsert("t1", max_total_tokens=None, max_cost_usd=None)
        assert cleared is None
        assert store.get("t1") is None

        # a one-sided null is still a real override and upserts normally
        kept = store.upsert("t1", max_total_tokens=None, max_cost_usd=2.5)
        assert kept["max_cost_usd"] == 2.5
        assert kept["max_total_tokens"] is None
    finally:
        store.close()
