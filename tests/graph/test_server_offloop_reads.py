"""Read paths must reach SQLite from a worker thread, never the event loop.

A synchronous read on the loop can stall it for the connection's
busy_timeout (10s) whenever another connection holds the write lock,
which freezes every other request and the SSE pumps with it.
"""

from __future__ import annotations

import threading

import httpx
import pytest

from alkaid.agent import events as events_module
from alkaid.runtime import storage as storage_module
from alkaid.server.app import create_app


@pytest.fixture
def offloop_app(workspace, tmp_path, monkeypatch):
    """A lifespan-ready app on a scratch database; no model is ever built."""
    app = create_app(db_path=tmp_path / "offloop.db", workspace=str(workspace))
    monkeypatch.setattr(
        "alkaid.server.app.build_chat_model", lambda settings=None: None
    )
    return app


def _record(seen: list[tuple[str, bool]], loop_thread: int):
    def wrap(name: str, original):
        def wrapper(*args, **kwargs):
            seen.append((name, threading.get_ident() != loop_thread))
            return original(*args, **kwargs)

        return wrapper

    return wrap


async def test_read_paths_touch_sqlite_off_the_event_loop(offloop_app, monkeypatch):
    seen: list[tuple[str, bool]] = []
    loop_thread = threading.get_ident()
    wrap = _record(seen, loop_thread)

    for name in ("run_row", "events_for_thread", "events_for_run"):
        original = getattr(events_module.EventStore, name)
        monkeypatch.setattr(events_module.EventStore, name, wrap(name, original))
    for name in ("list_threads", "workspace_for"):
        original = getattr(storage_module.ThreadRegistry, name)
        monkeypatch.setattr(storage_module.ThreadRegistry, name, wrap(name, original))
    for name in ("get", "upsert", "remove"):
        original = getattr(storage_module.ThreadBudgetStore, name)
        monkeypatch.setattr(storage_module.ThreadBudgetStore, name, wrap(name, original))

    manager = offloop_app.router.lifespan_context(offloop_app)
    await manager.__aenter__()
    try:
        transport = httpx.ASGITransport(app=offloop_app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            made = await client.post("/api/threads", json={"title": "offloop"})
            assert made.status_code == 201
            thread_id = made.json()["thread_id"]

            # Startup work is not part of the claim: only what the request
            # handlers themselves read counts.
            seen.clear()

            assert (await client.get("/api/runs/nope")).status_code == 404
            events = await client.get(f"/api/threads/{thread_id}/events")
            assert events.status_code == 200
            assert (await client.get("/api/threads")).status_code == 200
            budget = await client.get(f"/api/threads/{thread_id}/budget")
            assert budget.status_code == 200
            put = await client.put(
                f"/api/threads/{thread_id}/budget", json={"max_total_tokens": 1000}
            )
            assert put.status_code == 200
            removed = await client.delete(f"/api/threads/{thread_id}/budget")
            assert removed.status_code == 200
    finally:
        await manager.__aexit__(None, None, None)

    names = {name for name, _ in seen}
    assert {
        "run_row",
        "events_for_thread",
        "list_threads",
        "workspace_for",
        "upsert",
        "remove",
    } <= names, sorted(names)
    assert all(off_loop for _, off_loop in seen), seen