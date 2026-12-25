"""Unit tests for the ``alkaid threads`` CLI commands."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from typer.testing import CliRunner

from alkaid.agent.run_once import run_task
from alkaid.cli import app
from alkaid.permissions.policy import PermissionPolicy
from alkaid.runtime.storage import TaskQueueStore, ThreadRegistry


class _FakeBound(FakeMessagesListChatModel):
    """Accepts bind_tools as a no-op returning itself, like a bound model."""

    def bind_tools(self, tools, **kwargs):  # tools ignored: the script drives replies
        return self


def _fake_write_model() -> _FakeBound:
    return _FakeBound(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"path": "seed.txt", "content": "seed\n"},
                        "id": "call_s",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage("seeded"),
        ]
    )


def _seed_thread(db: Path, thread_id: str, title: str, workspace: str = "C:/work") -> None:
    registry = ThreadRegistry(db)
    try:
        registry.register(thread_id, title, workspace)
    finally:
        registry.close()


def test_list_prints_recorded_threads_most_recent_first(tmp_path: Path):
    db = tmp_path / "cli.db"
    _seed_thread(db, "old", "older task")
    _seed_thread(db, "new", "newer task")

    result = CliRunner().invoke(app, ["threads", "list", "--db", str(db)])
    assert result.exit_code == 0
    assert "newer task" in result.output
    assert "older task" in result.output
    assert result.output.index("newer task") < result.output.index("older task")


def test_list_on_an_empty_database_says_so(tmp_path: Path):
    result = CliRunner().invoke(app, ["threads", "list", "--db", str(tmp_path / "empty.db")])
    assert result.exit_code == 0
    assert "no threads recorded yet" in result.output


def test_remove_cleans_registry_journal_and_checkpoints(tmp_path: Path):
    """A real run seeds all three stores; the command must clear each of
    them for that thread - plus the queued rows and snapshot captures a
    recreated thread id must not inherit."""
    db_path = tmp_path / "cli.db"
    db = str(db_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    asyncio.run(
        run_task(
            "seed the session",
            workspace=str(ws),
            model=_fake_write_model(),
            policy=PermissionPolicy(mode="accept-edits"),
            thread_id="t1",
            db_path=db,
        )
    )
    queue = TaskQueueStore(db)
    try:
        queue.enqueue("t1", "waiting task", kind="after_run")
    finally:
        queue.close()
    conn = sqlite3.connect(db)
    try:
        assert conn.execute("SELECT COUNT(*) FROM threads").fetchone()[0] == 1
        assert conn.execute(
            "SELECT COUNT(*) FROM intent_ledger WHERE thread_id='t1'"
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT COUNT(*) FROM checkpoints WHERE thread_id='t1'"
        ).fetchone()[0] > 0
        assert conn.execute(
            "SELECT COUNT(*) FROM writes WHERE thread_id='t1'"
        ).fetchone()[0] > 0
        assert conn.execute(
            "SELECT COUNT(*) FROM thread_queue WHERE thread_id='t1'"
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT COUNT(*) FROM snapshots WHERE thread_id='t1'"
        ).fetchone()[0] > 0
    finally:
        conn.close()

    result = CliRunner().invoke(app, ["threads", "remove", "t1", "--db", db])
    assert result.exit_code == 0
    assert "removed thread t1" in result.output

    conn = sqlite3.connect(db)
    try:
        assert conn.execute("SELECT COUNT(*) FROM threads").fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM intent_ledger WHERE thread_id='t1'"
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM checkpoints WHERE thread_id='t1'"
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM writes WHERE thread_id='t1'"
        ).fetchone()[0] == 0
        # the cascade the server-side removal runs: no ghost queue rows a
        # startup scan would resurrect, no foreign snapshot history
        assert conn.execute(
            "SELECT COUNT(*) FROM thread_queue WHERE thread_id='t1'"
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM snapshots WHERE thread_id='t1'"
        ).fetchone()[0] == 0
    finally:
        conn.close()


def test_remove_of_an_unknown_thread_fails_without_side_effects(tmp_path: Path):
    db_path = tmp_path / "cli.db"
    _seed_thread(db_path, "real", "kept task")

    result = CliRunner().invoke(app, ["threads", "remove", "ghost", "--db", str(db_path)])
    assert result.exit_code == 1
    assert "no thread 'ghost' is recorded" in result.output

    registry = ThreadRegistry(db_path)
    try:
        assert registry.workspace_for("real") is not None  # untouched
    finally:
        registry.close()


def test_the_bridge_saver_and_plain_saver_share_one_file(tmp_path: Path):
    """The bridged saver's tables and the plain saver's tables live in the
    same database: the remove command reads them through the plain sync
    surface."""
    db = str(tmp_path / "shared.db")
    with SqliteSaver.from_conn_string(db) as saver:
        saver.setup()
    conn = sqlite3.connect(db)
    try:
        names = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert {"checkpoints", "writes"} <= names
    finally:
        conn.close()
