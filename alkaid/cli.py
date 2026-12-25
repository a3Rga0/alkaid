"""Alkaid CLI entry point."""

from __future__ import annotations

import time

import typer
from langgraph.checkpoint.sqlite import SqliteSaver

from alkaid import __version__
from alkaid.config import get_settings
from alkaid.agent.events import EventStore
from alkaid.runtime.snapshots import SnapshotStore
from alkaid.runtime.storage import (
    SqliteIntentLedger,
    TaskQueueStore,
    ThreadBudgetStore,
    ThreadRegistry,
)

app = typer.Typer(
    help="Alkaid - a Claude Code-like coding agent",
    no_args_is_help=True,
    add_completion=False,
)

threads_app = typer.Typer(
    help="List and remove persisted conversation threads.",
    no_args_is_help=True,
)
app.add_typer(threads_app, name="threads")


def _db_path(db: str | None) -> str:
    """The session file to use: an explicit --db beats the settings default."""
    return db or get_settings().db_path


@threads_app.command("list")
def threads_list(
    db: str | None = typer.Option(
        None, "--db", help="SQLite session file (default: ALKAI_DB_PATH from settings)."
    ),
) -> None:
    """List recorded threads, most recently active first."""
    registry = ThreadRegistry(_db_path(db))
    try:
        rows = registry.list_threads()
    finally:
        registry.close()
    if not rows:
        typer.echo("no threads recorded yet")
        return
    for row in rows:
        created = time.strftime("%Y-%m-%d %H:%M", time.localtime(row.created_at))
        active = time.strftime("%Y-%m-%d %H:%M", time.localtime(row.last_active_at))
        typer.echo(f"{row.thread_id}  (active {active}, created {created})")
        typer.echo(f"    {row.title}")
        typer.echo(f"    workspace: {row.workspace}")


@threads_app.command("remove")
def threads_remove(
    thread_id: str,
    db: str | None = typer.Option(
        None, "--db", help="SQLite session file (default: ALKAI_DB_PATH from settings)."
    ),
) -> None:
    """Remove one thread: its registry entry, journal rows, checkpoints,
    events, queued rows, snapshots, and budget override.

    The registry row goes last: the stores share no transaction, so
    an interrupted removal leaves the row in place and the command can
    simply be run again.
    """
    path = _db_path(db)
    registry = ThreadRegistry(path)
    try:
        known = registry.workspace_for(thread_id) is not None
    finally:
        registry.close()
    if not known:
        typer.echo(f"error: no thread {thread_id!r} is recorded", err=True)
        raise typer.Exit(1)
    ledger = SqliteIntentLedger(path)
    try:
        ledger.remove_thread(thread_id)
    finally:
        ledger.close()
    budgets = ThreadBudgetStore(path)
    try:
        budgets.remove(thread_id)
    finally:
        budgets.close()
    # Queued rows and snapshots die with the thread too - the same
    # cascade the server-side removal runs: a recreated thread id must
    # not inherit a foreign waiting queue (whose startup scan would
    # resurrect the rows as ghost runs) or a ghost history of snapshot
    # captures.
    queue_store = TaskQueueStore(path)
    try:
        queue_store.remove_thread(thread_id)
    finally:
        queue_store.close()
    snapshots = SnapshotStore(path)
    try:
        snapshots.remove_thread(thread_id)
    finally:
        snapshots.close()
    # The checkpointer's own tables (checkpoints, writes) go next; its
    # sync surface suffices here, no event-loop bridge involved. The run
    # records and events follow, then the registry row goes last: the
    # stores share no transaction, so an interrupted removal leaves the
    # row in place and the command can simply be run again.
    with SqliteSaver.from_conn_string(path) as saver:
        saver.delete_thread(thread_id)
    store = EventStore(path)
    try:
        store.remove_thread(thread_id)
    finally:
        store.close()
    registry = ThreadRegistry(path)
    try:
        registry.remove(thread_id)
    finally:
        registry.close()
    typer.echo(f"removed thread {thread_id}")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Interface to bind."),
    port: int = typer.Option(8000, "--port", help="TCP port to listen on."),
) -> None:
    """Serve the API; the built frontend rides along when it exists."""
    from alkaid.server.app import run_server

    run_server(host=host, port=port)


@app.callback(invoke_without_command=True)
def _root(
    version: bool = typer.Option(False, "--version", help="Print version and exit."),
) -> None:
    if version:
        typer.echo(f"alkaid {__version__}")
        raise typer.Exit()
