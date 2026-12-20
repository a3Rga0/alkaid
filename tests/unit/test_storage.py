"""Unit tests for the SQLite intent journal and thread registry."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from alkaid.runtime.storage import SqliteIntentLedger, ThreadRegistry


def _open(db_path: Path) -> SqliteIntentLedger:
    return SqliteIntentLedger(db_path)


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
