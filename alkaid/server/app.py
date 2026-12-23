"""The Alkaid API server: threads, runs, and their event streams.

One FastAPI application over the durable runner: runs start as asyncio
tasks in the serving loop, their events stream to SSE subscribers live
and persist for reconnection, approvals arrive over HTTP while the run
waits, and cancellation cancels the driving task. Everything lives in
the local SQLite database - no external services.
"""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from alkaid.agent.events import EventStore
from alkaid.agent.model import build_chat_model
from alkaid.agent.runner import RunRunner
from alkaid.config import get_settings
from alkaid.runtime.storage import SqliteIntentLedger, ThreadRegistry

_TERMINAL_STATUSES = {"completed", "failed", "cancelled", "refused"}

_DEV_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


class ThreadCreate(BaseModel):
    """A new conversation, pre-registered before its first run."""

    workspace: str | None = None
    thread_id: str | None = None
    title: str = "(new thread)"


class RunCreate(BaseModel):
    """One task submitted to a thread."""

    task: str
    permission_mode: Literal["default", "accept-edits", "yolo"] = "default"


class ApprovalCreate(BaseModel):
    """Decisions for one waiting approval batch, one per asked call."""

    decisions: list[dict]


class CancelRequest(BaseModel):
    """Why a run is being cancelled."""

    reason: str = "cancelled by client"


def create_app(
    db_path: str | Path | None = None,
    workspace: str | None = None,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    """Build the API application bound to one session database."""
    settings = get_settings()
    db = str(db_path or settings.db_path)
    root = str(workspace or settings.workspace)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # The runner (and through it the async saver) must be constructed
        # inside the loop that drives the runs: the serving loop.
        runner = RunRunner(db)
        app.state.runner = runner
        app.state.workspace = root
        try:
            yield
        finally:
            await runner.aclose()

    app = FastAPI(title="Alkaid", version="0.8.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_DEV_ORIGINS if cors_origins is None else cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _runner() -> RunRunner:
        return app.state.runner

    @app.get("/api/health")
    def health() -> dict:
        """Liveness probe."""
        return {"ok": True}

    @app.get("/api/threads")
    def list_threads() -> dict:
        """Every recorded thread, most recently active first."""
        registry = ThreadRegistry(db)
        try:
            rows = [asdict(row) for row in registry.list_threads()]
            return {"threads": rows}
        finally:
            registry.close()

    @app.post("/api/threads", status_code=201)
    def create_thread(body: ThreadCreate) -> dict:
        """Register a thread before its first run (optional; runs do it)."""
        import re

        thread_id = body.thread_id or f"api-{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 1_000_000:06d}"
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", thread_id):
            raise HTTPException(
                status_code=422,
                detail="thread_id may use letters, digits, dot, underscore, hyphen",
            )
        workspace_key = str(Path(body.workspace or root).resolve())
        registry = ThreadRegistry(db)
        try:
            registry.register(thread_id, title=body.title, workspace=workspace_key)
        finally:
            registry.close()
        return {"thread_id": thread_id, "workspace": workspace_key}

    @app.delete("/api/threads/{thread_id}")
    def remove_thread(thread_id: str) -> dict:
        """Drop one conversation: checkpoints, journal, registry, events."""
        if _runner().active_runs(thread_id):
            raise HTTPException(
                status_code=409,
                detail="a run is active on this thread; cancel it first",
            )
        registry = ThreadRegistry(db)
        try:
            known = registry.workspace_for(thread_id) is not None
        finally:
            registry.close()
        if not known:
            raise HTTPException(status_code=404, detail="unknown thread")
        registry = ThreadRegistry(db)
        try:
            removed = registry.remove(thread_id)
        finally:
            registry.close()
        ledger = SqliteIntentLedger(db)
        try:
            ledger.remove_thread(thread_id)
        finally:
            ledger.close()
        with SqliteSaver.from_conn_string(db) as saver:
            saver.delete_thread(thread_id)
        store = EventStore(db)
        try:
            store.remove_thread(thread_id)
        finally:
            store.close()
        return {"removed": removed}

    @app.post("/api/threads/{thread_id}/runs", status_code=201)
    async def start_run(thread_id: str, body: RunCreate) -> dict:
        """Start one run on a thread; its events stream from /events."""
        if _runner().active_runs(thread_id):
            raise HTTPException(
                status_code=409,
                detail="a run is already active on this thread; wait for it or cancel it",
            )
        # Resolved in this module's namespace so tests keep one seam to
        # inject a model double through.
        model = build_chat_model(get_settings())
        # A registered thread runs inside its own workspace (the same
        # guard the CLI enforces); unregistered ids take the app default.
        workspace = root
        registry = ThreadRegistry(db)
        try:
            stored = registry.workspace_for(thread_id)
        finally:
            registry.close()
        if stored is not None:
            workspace = stored
        handle = await _runner().start_run(
            body.task,
            thread_id=thread_id,
            model=model,
            permission_mode=body.permission_mode,
            workspace=workspace,
            approval_wait=True,
        )
        return {"run_id": handle.run_id, "thread_id": thread_id}

    @app.get("/api/runs/{run_id}")
    async def run_detail(run_id: str) -> dict:
        """One run's record: status, timestamps, and its thread."""
        row = _runner().run_row(run_id)
        if row is None:
            raise HTTPException(status_code=404, detail="unknown run")
        return {"run": dict(row)}

    @app.get("/api/threads/{thread_id}/events")
    async def thread_events(thread_id: str, after: int = 0) -> dict:
        """A thread's persisted events past a cursor (history/reconnect)."""
        events = _runner().replay_thread(thread_id, after=after)
        next_cursor = events[-1]["seq"] if events else after
        return {"events": events, "next_cursor": next_cursor}

    @app.get("/api/runs/{run_id}/events")
    async def run_events(run_id: str, after: int = 0) -> Any:
        """One run's events as SSE: the persisted tail, then the live tail."""
        if _runner().run_row(run_id) is None:
            raise HTTPException(status_code=404, detail="unknown run")

        async def stream() -> Any:
            runner = _runner()
            last = after
            # Subscribe before replaying so nothing persisted in between
            # is lost; the seq guard skips what both paths delivered.
            queue = runner.subscribe(run_id)
            try:
                for event in runner.replay_run(run_id, after=last):
                    last = event["seq"]
                    yield {"event": event["type"], "data": json.dumps(event, ensure_ascii=False)}
                row = runner.run_row(run_id)
                if row is not None and row["status"] in _TERMINAL_STATUSES:
                    for event in runner.replay_run(run_id, after=last):
                        last = event["seq"]
                        yield {"event": event["type"], "data": json.dumps(event, ensure_ascii=False)}
                    return
                while True:
                    item = await queue.get()
                    if item is None:
                        return
                    if item.get("seq", 0) > last:
                        last = item["seq"]
                        yield {"event": item["type"], "data": json.dumps(item, ensure_ascii=False)}
            finally:
                runner.unsubscribe(run_id, queue)

        return EventSourceResponse(stream(), ping=15)

    @app.post("/api/runs/{run_id}/approval")
    async def submit_approval(run_id: str, body: ApprovalCreate) -> dict:
        """Answer a run that is waiting on an approval batch."""
        if _runner().run_row(run_id) is None:
            raise HTTPException(status_code=404, detail="unknown run")
        accepted = await _runner().submit_approval(run_id, body.decisions)
        if not accepted:
            raise HTTPException(status_code=409, detail="run is not waiting for approval")
        return {"accepted": True}

    @app.post("/api/runs/{run_id}/cancel")
    async def cancel_run(run_id: str, body: CancelRequest) -> dict:
        """Cancel a running run; its thread keeps the last superstep."""
        if _runner().run_row(run_id) is None:
            raise HTTPException(status_code=404, detail="unknown run")
        cancelled = await _runner().cancel(run_id, body.reason)
        if not cancelled:
            raise HTTPException(status_code=409, detail="run is not running")
        return {"cancelled": True}

    return app


app = create_app()


def main() -> None:
    """Serve the API with uvicorn on the configured host and port."""
    uvicorn.run(
        "alkaid.server.app:app",
        host="127.0.0.1",
        port=8000,
    )


if __name__ == "__main__":
    main()
