"""The Alkaid API server: threads, runs, and their event streams.

One FastAPI application over the durable runner: runs start as asyncio
tasks in the serving loop, their events stream to SSE subscribers live
and persist for reconnection, approvals arrive over HTTP while the run
waits, and cancellation cancels the driving task. Everything lives in
the local SQLite database - no external services.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from alkaid.agent.events import EventStore
from alkaid.agent.memory import purge_project_memory
from alkaid.agent.model import build_chat_model
from alkaid.agent.runner import RunRunner
from alkaid.config import get_settings
from alkaid.runtime.storage import (
    AppSettingsStore,
    ModelProfileStore,
    SqliteIntentLedger,
    ThreadRegistry,
    open_store,
)
from alkaid.server.folder_picker import pick_native_folder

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


class ProjectCreate(BaseModel):
    """A blank project directory created below an existing parent folder."""

    name: str
    parent_path: str


class FolderPick(BaseModel):
    """Initial directory for the local native folder-selection dialog."""

    initial_path: str | None = None


class RunCreate(BaseModel):
    """One task submitted to a thread."""

    task: str
    permission_mode: Literal["default", "accept-edits", "yolo"] | None = None
    model_profile: str | None = None


class ModelProfileCreate(BaseModel):
    """A switchable model configuration: provider endpoint plus model."""

    id: str | None = None
    label: str
    model: str
    base_url: str
    api_key: str | None = None
    extra_body: dict | None = None


class ModelProfileTest(BaseModel):
    """An unsaved configuration to ping before adding."""

    model: str
    base_url: str
    api_key: str | None = None
    extra_body: dict | None = None


class SettingsUpdate(BaseModel):
    """Runtime-adjustable defaults; omitted keys stay unchanged."""

    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    permission_mode: Literal["default", "accept-edits", "yolo"] | None = None
    workspace: str | None = None


_SETTING_MODES = {"default", "accept-edits", "yolo"}


def _slug(text: str) -> str:
    """A filesystem-safe id derived from a human label."""
    base = re.sub(r"[^a-z0-9-]+", "-", text.lower()).strip("-")[:32]
    return base or "model"


class ApprovalCreate(BaseModel):
    """Decisions for one waiting approval batch, one per asked call."""

    decisions: list[dict]


class CancelRequest(BaseModel):
    """Why a run is being cancelled."""

    reason: str = "cancelled by client"


def create_app(
    db_path: str | Path | None = None,
    workspace: str | Path | None = None,
    cors_origins: list[str] | None = None,
    static_dist: str | Path | None = None,
) -> FastAPI:
    """Build the API application bound to one session database."""
    settings = get_settings()
    db = str(db_path or settings.db_path)
    root = str(workspace or settings.workspace)
    # Runtime-adjustable defaults live in their own table; model identity
    # is hot-swappable (the model is built per run), the workspace default
    # only steers new threads, and the database path stays frozen at
    # construction. A stored workspace default must win over the
    # environment on restart, not just after a PUT.
    settings_store = AppSettingsStore(db)
    stored_workspace = settings_store.get_all().get("workspace")
    root = str(stored_workspace) if isinstance(stored_workspace, str) else root
    profiles = ModelProfileStore(db)

    def _resolve_model_settings(explicit_profile: str | None):
        """Settings for the next model build.

        Priority: an explicit per-run profile, then the activated one,
        then the inline settings overrides, then the environment. A stored
        activation pointing at a deleted profile falls through silently;
        an explicit unknown profile is the caller's error to handle.
        """
        stored = settings_store.get_all()
        profile_id = explicit_profile or stored.get("model_profile")
        if isinstance(profile_id, str) and profile_id:
            profile = profiles.credentials(profile_id)
            if profile is not None:
                update = {"model": profile["model"], "base_url": profile["base_url"]}
                if profile["api_key"]:
                    update["api_key"] = profile["api_key"]
                if isinstance(profile["extra_body"], dict):
                    update["extra_body_json"] = profile["extra_body"]
                return get_settings().model_copy(update=update)
        overlay = {key: stored[key] for key in ("model", "base_url", "api_key") if key in stored}
        return get_settings().model_copy(update=overlay) if overlay else get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # The runner (and through it the async saver) must be constructed
        # inside the loop that drives the runs: the serving loop. Startup
        # is also the one moment no run can be live: anything still marked
        # running was orphaned by the previous process and becomes
        # cancelled, so clients never see an eternally "running" ghost.
        runner = RunRunner(db)
        runner.reap_orphans()
        app.state.runner = runner
        app.state.workspace = root
        try:
            yield
        finally:
            await runner.aclose()

    app = FastAPI(title="Alkaid", version="0.9.0", lifespan=lifespan)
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

    @app.get("/api/settings")
    def get_app_settings() -> dict:
        """Effective runtime settings; stored overrides beat environment."""
        stored = settings_store.get_all()
        env = get_settings()
        return {
            "settings": {
                "model": stored.get("model", env.model),
                "base_url": stored.get("base_url", env.base_url),
                "api_key_set": bool(stored.get("api_key", env.api_key)),
                "api_key_tail": str(stored.get("api_key", env.api_key) or "")[-4:],
                "permission_mode": stored.get("permission_mode", "default"),
                "workspace": app.state.workspace,
                "model_profile": stored.get("model_profile"),
                "db_path": db,
            },
            "overridden": sorted(k for k in stored if k in {
                "model", "base_url", "api_key", "permission_mode", "workspace",
            }),
        }

    @app.put("/api/settings")
    def put_app_settings(body: SettingsUpdate) -> dict:
        """Update runtime defaults; None fields stay unchanged."""
        updates: dict[str, str] = {}
        for key in ("model", "base_url", "api_key"):
            value = getattr(body, key)
            if value is not None:
                if not value.strip():
                    raise HTTPException(status_code=422, detail=f"{key} must not be blank")
                updates[key] = value.strip()
        if body.permission_mode is not None:
            if body.permission_mode not in _SETTING_MODES:
                raise HTTPException(status_code=422, detail="unknown permission_mode")
            updates["permission_mode"] = body.permission_mode
        if body.workspace is not None:
            resolved = Path(body.workspace).expanduser().resolve()
            if not resolved.is_dir():
                raise HTTPException(status_code=400, detail="workspace must be an existing directory")
            updates["workspace"] = str(resolved)
        if not updates:
            raise HTTPException(status_code=422, detail="no setting to update")
        settings_store.set_many(updates)
        if "workspace" in updates:
            # Only the default for threads registered from now on; a
            # thread's own workspace never changes after registration.
            app.state.workspace = updates["workspace"]
        return {"updated": sorted(updates)}

    @app.get("/api/usage")
    def usage() -> dict:
        """Token usage aggregated across every completed run."""
        store = EventStore(db)
        try:
            return store.usage_totals()
        finally:
            store.close()

    @app.get("/api/models")
    def list_models() -> dict:
        """Every stored model profile plus the active selection."""
        env = get_settings()
        return {
            "models": profiles.list(),
            "active": settings_store.get_all().get("model_profile"),
            "environment": {"model": env.model, "base_url": env.base_url},
        }

    def _validated_profile_fields(body: ModelProfileCreate) -> dict:
        fields = {
            "label": body.label.strip(),
            "model": body.model.strip(),
            "base_url": body.base_url.strip(),
        }
        for key, value in fields.items():
            if not value:
                raise HTTPException(status_code=422, detail=f"{key} must not be blank")
        if not fields["base_url"].startswith(("http://", "https://")):
            raise HTTPException(status_code=422, detail="base_url must be an http(s) URL")
        fields["api_key"] = body.api_key.strip() if body.api_key else None
        fields["extra_body"] = body.extra_body if isinstance(body.extra_body, dict) else None
        return fields

    @app.post("/api/models", status_code=201)
    def create_model_profile(body: ModelProfileCreate) -> dict:
        """Add one model profile; the id defaults to a slug of the label."""
        fields = _validated_profile_fields(body)
        profile_id = body.id.strip() if body.id and body.id.strip() else _slug(fields["label"])
        if profiles.get(profile_id) is not None and not (body.id or "").strip():
            suffix = 2
            while profiles.get(f"{profile_id}-{suffix}") is not None:
                suffix += 1
            profile_id = f"{profile_id}-{suffix}"
        elif (body.id or "").strip() and profiles.get(profile_id) is not None:
            raise HTTPException(status_code=409, detail="a model profile with this id exists")
        saved = profiles.upsert(profile_id, **fields)
        return {"model": saved}

    @app.put("/api/models/{profile_id}")
    def update_model_profile(profile_id: str, body: ModelProfileCreate) -> dict:
        """Replace one profile's fields; keep the stored api_key when omitted."""
        existing = profiles.credentials(profile_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="unknown model profile")
        fields = _validated_profile_fields(body)
        if not fields["api_key"]:
            fields["api_key"] = existing["api_key"]
        saved = profiles.upsert(profile_id, **fields)
        return {"model": saved}

    @app.delete("/api/models/{profile_id}")
    def delete_model_profile(profile_id: str) -> dict:
        """Delete one profile; deleting the active one clears the activation."""
        if not profiles.remove(profile_id):
            raise HTTPException(status_code=404, detail="unknown model profile")
        stored = settings_store.get_all()
        if stored.get("model_profile") == profile_id:
            settings_store.set_many({"model_profile": None})
        return {"removed": profile_id}

    @app.post("/api/models/{profile_id}/activate")
    def activate_model_profile(profile_id: str) -> dict:
        """Make one profile the default for runs without an explicit pick."""
        if profiles.get(profile_id) is None:
            raise HTTPException(status_code=404, detail="unknown model profile")
        settings_store.set_many({"model_profile": profile_id})
        return {"active": profile_id}

    @app.post("/api/models/test")
    def test_model_config(body: ModelProfileTest) -> dict:
        """Ping an unsaved configuration with one tiny completion."""
        if not body.model.strip() or not body.base_url.strip():
            raise HTTPException(status_code=422, detail="model and base_url are required")
        from alkaid.config import Settings

        settings = Settings(
            model=body.model.strip(),
            base_url=body.base_url.strip(),
            **({"api_key": body.api_key.strip()} if body.api_key and body.api_key.strip() else {}),
            **({"extra_body_json": body.extra_body} if isinstance(body.extra_body, dict) else {}),
        )
        try:
            reply = build_chat_model(settings).invoke("Reply with exactly: ok")
            text = getattr(reply, "content", "")
            return {"ok": True, "reply": text if isinstance(text, str) else str(text)[:80]}
        except Exception as exc:  # provider errors carry actionable messages
            raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.post("/api/system/pick-folder")
    def pick_folder(body: FolderPick) -> dict:
        """Open a native local folder picker; cancellation returns null."""
        try:
            selected = pick_native_folder(body.initial_path or app.state.workspace)
        except (OSError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"workspace": selected}

    @app.post("/api/projects", status_code=201)
    def create_project(body: ProjectCreate) -> dict:
        """Create one blank project folder; its first thread registers the workspace."""
        name = body.name
        if (
            not name
            or name != name.strip()
            or name in {".", ".."}
            or name.endswith((".", " "))
            or len(name) > 100
            or any(char in name for char in '<>:"/\\|?*')
            or any(ord(char) < 32 for char in name)
        ):
            raise HTTPException(status_code=422, detail="invalid project folder name")
        parent = Path(body.parent_path).expanduser().resolve()
        if not parent.is_dir():
            raise HTTPException(status_code=400, detail="project parent path must be an existing directory")
        target = parent / name
        if target.exists():
            raise HTTPException(status_code=409, detail="a file or folder with this project name already exists")
        try:
            target.mkdir()
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"could not create project folder: {exc}") from exc
        return {"name": name, "workspace": str(target.resolve())}

    @app.delete("/api/projects")
    async def remove_project(workspace: str) -> dict:
        """Remove a project's conversation records, never its files on disk."""
        workspace_key = str(Path(workspace).expanduser().resolve())
        registry = ThreadRegistry(db)
        try:
            # Case-insensitive like the runner's own workspace guard: the
            # directory may be gone from disk, so resolve() alone cannot
            # normalize casing anymore.
            threads = [
                row
                for row in registry.list_threads()
                if os.path.normcase(row.workspace) == os.path.normcase(workspace_key)
            ]
        finally:
            registry.close()
        if not threads:
            raise HTTPException(status_code=404, detail="unknown project")
        if any(_runner().active_runs(row.thread_id) for row in threads):
            raise HTTPException(status_code=409, detail="a run is active in this project; cancel it first")
        for row in threads:
            # Off the loop thread: the thread removal does blocking
            # SQLite work that would otherwise stall every live stream.
            await asyncio.to_thread(remove_thread, row.thread_id)
        # Project-tier memories must not outlive the project: a workspace
        # recreated at the same path would otherwise inherit them.
        async with open_store(db) as memory_store:
            purged = await purge_project_memory(memory_store, workspace_key)
        return {"removed": len(threads), "memories_purged": purged, "workspace": workspace_key}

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
        workspace_path = Path(body.workspace or app.state.workspace).expanduser().resolve()
        if not workspace_path.is_dir():
            raise HTTPException(status_code=400, detail="workspace must be an existing directory")
        workspace_key = str(workspace_path)
        registry = ThreadRegistry(db)
        try:
            registry.register(thread_id, title=body.title, workspace=workspace_key)
            effective = registry.workspace_for(thread_id) or workspace_key
        finally:
            registry.close()
        # Re-registering an existing id keeps its original workspace (the
        # upsert only refreshes the timestamp); report what will actually
        # run, not what was requested.
        return {"thread_id": thread_id, "workspace": effective}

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
        # inject a model double through. Profiles beat the inline stored
        # overrides, which beat the environment: the model is rebuilt per
        # run, so every switch is hot.
        if body.model_profile is not None and profiles.get(body.model_profile) is None:
            raise HTTPException(status_code=404, detail="unknown model profile")
        model = build_chat_model(_resolve_model_settings(body.model_profile))
        stored = settings_store.get_all()
        permission_mode = body.permission_mode or stored.get("permission_mode") or "default"
        # A registered thread runs inside its own workspace (the same
        # guard the CLI enforces); unregistered ids take the app default.
        workspace = app.state.workspace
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
            permission_mode=permission_mode,
            workspace=workspace,
            approval_wait=True,
        )
        return {"run_id": handle.run_id, "thread_id": thread_id}

    @app.get("/api/runs/{run_id}")
    async def run_detail(run_id: str) -> dict:
        """One run's record plus live ownership.

        ``active`` says whether this process's executor still drives the
        run; a row stuck at running with active=false is an orphan (the
        process that owned it died) and safe to treat as dead.
        """
        runner = _runner()
        row = runner.run_row(run_id)
        if row is None:
            raise HTTPException(status_code=404, detail="unknown run")
        return {"run": dict(row), "active": runner.is_active(run_id)}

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

    # Mounted after every API route: a mount swallows all unmatched paths,
    # so /api/* must already be registered. html=True serves index.html
    # at "/"; a client-side router with deep links would need a catch-all
    # FileResponse fallback instead.
    dist = Path(static_dist) if static_dist is not None else None
    if dist is not None and (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="frontend")

    return app


def _default_dist_dir() -> Path | None:
    """The built frontend next to this checkout, when it exists."""
    candidate = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    return candidate if (candidate / "index.html").is_file() else None


def run_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    static_dist: str | Path | None = None,
) -> None:
    """Serve the API with uvicorn, plus the built frontend when found.

    Passing the application instance (not an import string) means no
    reload machinery, which a production server does not want. Without a
    built frontend the server degrades to a pure API.
    """
    if static_dist is None:
        static_dist = _default_dist_dir()
    instance = create_app(static_dist=static_dist)
    uvicorn.run(instance, host=host, port=port)


def main() -> None:
    """Serve the API (and any built frontend) on the default port."""
    run_server()


if __name__ == "__main__":
    main()
