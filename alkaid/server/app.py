"""The Alkaid API server: threads, runs, and their event streams.

One FastAPI application over the durable runner: runs start as asyncio
tasks in the serving loop, their events stream to SSE subscribers live
and persist for reconnection, approvals arrive over HTTP while the run
waits, and cancellation cancels the driving task. Everything lives in
the local SQLite database - no external services.
"""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import logging
import os
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal, cast

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.tools import ToolException
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from alkaid.agent.events import EventStore
from alkaid.agent.memory import (
    KEY_PATTERN,
    MAX_CONTENT_CHARS,
    USER_NAMESPACE,
    as_utc,
    find_sensitive_content,
    is_expired,
    memory_ttl_cutoff,
    normalize_memory_content,
    project_namespace,
    purge_namespace,
    purge_project_memory,
    upsert_memory,
)
from alkaid.agent.model import (
    build_chat_model,
    build_chat_model_chain,
    chain_model_limits,
    resolve_model_chain,
)
from alkaid.agent.runner import RunRunner, SteerTargetNotActiveError, ThreadBusyError
from alkaid.config import get_settings
from alkaid.lsp.manager import aclose_all_pools
from alkaid.permissions import policy as permission_policy
from alkaid.permissions.policy import PermissionMode
from alkaid.runlog import ev
from alkaid.runtime.snapshots import (
    SnapshotError,
    SnapshotStore,
    SnapshotUnknownError,
    new_restore_id,
)
from alkaid.runtime.storage import (
    TASK_STATUS_RUNNING,
    AppSettingsStore,
    ModelProfileStore,
    SqliteIntentLedger,
    TaskQueueStore,
    ThreadBudgetStore,
    ThreadRegistry,
    WorktreeStore,
    checkpoint_wal,
    open_store,
)
from alkaid.runtime.worktree import (
    MAX_ACTIVE_WORKTREES,
    WORKTREE_STATUS_ACTIVE,
    WORKTREE_STATUS_DISCARDED,
    WORKTREE_STATUS_MERGED,
    WorktreeError,
    WorktreeManager,
)
from alkaid.tools.git_tools import _check_git_result, _run_git, _truncate_middle
from alkaid.server.queue import (
    QueueItemNotPendingError,
    QueueItemUnknownError,
    RunQueueManager,
    ThreadBudgetExceededError,
)
from alkaid.runtime.tasks import (
    MAX_TASK_OUTPUT_CHARS,
    ManagerClosedError,
    TaskNotRunningError,
    TerminalTaskError,
    TaskUnknownError,
)
from alkaid.server.folder_picker import pick_native_folder

log = logging.getLogger("alkaid.server.app")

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


class BudgetBody(BaseModel):
    """A spend ceiling: either axis optional, both together optional.

    ``max_total_tokens`` caps the thread's cumulative token spend,
    ``max_cost_usd`` its cumulative estimated cost (profile prices
    priced per million tokens). Values must be positive when present;
    null leaves that axis unbounded.
    """

    max_total_tokens: int | None = Field(default=None, gt=0)
    max_cost_usd: float | None = Field(default=None, gt=0)


class RunCreate(BaseModel):
    """One task submitted to a thread.

    ``budget`` is the run's own spend ceiling; it outranks the thread's
    stored override, which outranks the global default.
    """

    task: str
    permission_mode: Literal["default", "accept-edits", "yolo"] | None = None
    model_profile: str | None = None
    budget: BudgetBody | None = None


class ThreadBudgetUpdate(BaseModel):
    """A thread's stored budget override (PUT /threads/{id}/budget).

    Both fields null (sent explicitly) clears the override; the body
    replaces the stored ceiling on both axes at once.
    """

    max_total_tokens: int | None = Field(default=None, gt=0)
    max_cost_usd: float | None = Field(default=None, gt=0)


class ModelProfileCreate(BaseModel):
    """A switchable model configuration: provider endpoint plus model.

    The three context fields are optional limits: ``context_window`` and
    ``compaction_ratio`` size the run's compaction against the model's
    real window, ``max_output_tokens`` becomes the request's max_tokens.
    ``fallback_profile`` names the next profile to try when this one
    refuses with a switchable provider error (rate limit, quota,
    connection, 5xx); ``input_price_per_million``/``output_price_per_million``
    price the run's usage for cost accounting. On PUT, omitted keys keep
    their stored values (send explicit null to clear the fallback or a
    price); on POST every field starts at its default.
    """

    id: str | None = None
    label: str
    model: str
    base_url: str
    api_key: str | None = None
    extra_body: dict | None = None
    context_window: int | None = None
    max_output_tokens: int | None = Field(default=None, gt=255)
    compaction_ratio: float | None = Field(default=None, ge=0.1, le=0.95)
    fallback_profile: str | None = None
    input_price_per_million: float | None = Field(default=None, gt=0)
    output_price_per_million: float | None = Field(default=None, gt=0)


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
    budget: BudgetBody | None = None
    memory_ttl_days: int | None = Field(default=None, ge=1)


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


class QueueCreate(BaseModel):
    """One task parked in a thread's queue until a run slot opens."""

    task: str
    permission_mode: Literal["default", "accept-edits", "yolo"] | None = None
    model_profile: str | None = None


class SteerCreate(BaseModel):
    """A mid-run course correction for one live run."""

    text: str


class SnapshotRestoreRequest(BaseModel):
    """A user rollback: whole snapshot, or only the listed files.

    Omitted or empty ``paths`` means the full restore - the walkable tree
    returns to the snapshot's state, files created after it included.
    """

    paths: list[str] | None = None


class WorktreeMergeRequest(BaseModel):
    """One worktree merge: an optional commit message for the merge."""

    message: str | None = None


class PermissionRuleCreate(BaseModel):
    """One custom rule for the permission gate (POST /api/permissions/rules).

    ``effect`` is the verdict the rule imposes on the calls it matches;
    ``tool`` limits it to one tool name (``*``, the default, is any).
    At least one of the four match dimensions must be present. ``id``
    defaults to a slug of the effect and the dimension's value; an id
    that already exists on disk is a 409.
    """

    id: str | None = None
    effect: Literal["allow", "ask", "deny"]
    tool: str = "*"
    command_prefix: str | None = None
    path_glob: str | None = None
    env_var: str | None = None
    domain_glob: str | None = None
    note: str | None = None


class MemoryWrite(BaseModel):
    """One memory item written through the management surface.

    ``scope`` picks the tier: the global user tier, or the project tier
    of ``workspace`` (required for the project tier; a missing value is
    refused with 422 instead of falling back to the app's default
    workspace). POST creates or overwrites; PUT edits an existing key.
    Content matching a credential pattern is refused with 400 and the
    stored item, if any, stays unchanged.
    """

    scope: Literal["user", "project"]
    key: str
    content: str = Field(min_length=1, max_length=MAX_CONTENT_CHARS)
    workspace: str | None = None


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

    def _profile_credentials() -> dict[str, dict]:
        """Every stored profile's unmasked row, keyed by id (chain input)."""
        return {
            row["id"]: credentials
            for row in profiles.list()
            if (credentials := profiles.credentials(row["id"])) is not None
        }

    def _resolve_model_chain(explicit_profile: str | None):
        """The model chain for the next run, primary first.

        Priority: an explicit per-run profile, then the activated one,
        then the inline settings overrides, then the environment. A
        stored activation pointing at a deleted profile falls through
        silently; an explicit unknown profile is the caller's error to
        handle (checked before this runs). The chosen profile's
        ``fallback_profile`` links follow, so the chain is what the
        fallback wrapper walks when the primary refuses.
        """
        stored = settings_store.get_all()
        selected = explicit_profile or stored.get("model_profile")
        inline = {
            key: stored[key] for key in ("model", "base_url", "api_key") if key in stored
        }
        return resolve_model_chain(
            _profile_credentials(), selected, get_settings(), inline=inline
        )

    def _effective_budget(thread_id: str, run_budget: BudgetBody | None) -> dict | None:
        """The spend ceiling in force for one run: run-explicit, then the
        thread's stored override, then the global default; None when no
        axis is configured anywhere."""
        scopes: list[dict | None] = []
        if run_budget is not None:
            scopes.append(
                {
                    "max_total_tokens": run_budget.max_total_tokens,
                    "max_cost_usd": run_budget.max_cost_usd,
                }
            )
        budgets = ThreadBudgetStore(db)
        try:
            row = budgets.get(thread_id)
        finally:
            budgets.close()
        if row is not None:
            scopes.append(
                {
                    "max_total_tokens": row["max_total_tokens"],
                    "max_cost_usd": row["max_cost_usd"],
                }
            )
        stored_global = settings_store.get_all().get("budget")
        if isinstance(stored_global, dict):
            scopes.append(
                {
                    "max_total_tokens": stored_global.get("max_total_tokens"),
                    "max_cost_usd": stored_global.get("max_cost_usd"),
                }
            )
        for scope in scopes:
            if scope is not None and (
                scope.get("max_total_tokens") is not None
                or scope.get("max_cost_usd") is not None
            ):
                return scope
        return None

    def _enforce_budget_gate(thread_id: str, budget: dict) -> None:
        """Refuse the start when the thread's spend already crossed the
        ceiling - the pre-run half of the budget guard (the mid-run soft
        stop is the other half)."""
        store = EventStore(db)
        try:
            spend = store.thread_spend(thread_id)
        finally:
            store.close()
        max_tokens = budget.get("max_total_tokens")
        max_cost = budget.get("max_cost_usd")
        if isinstance(max_tokens, int) and spend["total_tokens"] >= max_tokens:
            raise ThreadBudgetExceededError(
                f"thread {thread_id!r} already spent {spend['total_tokens']} tokens "
                f"(budget {max_tokens}); raise the thread budget to continue"
            )
        if isinstance(max_cost, (int, float)) and spend["cost_usd"] >= max_cost:
            raise ThreadBudgetExceededError(
                f"thread {thread_id!r} already spent ${spend['cost_usd']:.4f} "
                f"(budget {max_cost} USD); raise the thread budget to continue"
            )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # The runner (and through it the async saver) must be constructed
        # inside the loop that drives the runs: the serving loop. Startup
        # is also the one moment no run can be live: anything still marked
        # running was orphaned by the previous process and becomes
        # cancelled, so clients never see an eternally "running" ghost.
        # Background terminal tasks get the same sweep: rows still marked
        # running belonged to processes of the dead server, whose pids
        # stay disclosed but can never be stopped through this manager.
        runner = RunRunner(db)
        runner.reap_orphans()
        runner.terminals.reap_orphaned()
        app.state.runner = runner
        app.state.workspace = root
        # Worktree bindings outlive processes in the same database; the
        # one thing that can go stale over a restart is the directory
        # itself (deleted by hand while the server was down). An active
        # row without its directory would fail every future run start of
        # its thread, so it heals to discarded here - fail-closed, never
        # a silent fallback to the shared workspace.
        worktrees = WorktreeStore(db)
        healed = 0
        for binding in worktrees.list_active():
            if not Path(binding["worktree_path"]).is_dir():
                worktrees.set_status(binding["thread_id"], WORKTREE_STATUS_DISCARDED)
                healed += 1
        if healed:
            ev(log, "worktree.startup_sweep", healed=healed)
        # Ghost directories leave git's own bookkeeping behind too: a
        # directory deleted by hand (or a discard interrupted by a crash)
        # keeps its ``.git/worktrees`` entry, and every later ``worktree
        # add`` of that repository inherits the stale listing. One prune
        # per repository named by any binding clears them; a repository
        # that moved away or lost its git metadata is logged and skipped
        # - the sweep above never depended on prune succeeding.
        for base in worktrees.base_workspaces():
            try:
                await asyncio.to_thread(worktree_manager.prune, base)
            except (WorktreeError, OSError) as exc:
                ev(
                    log,
                    "worktree.startup_prune_failed",
                    workspace=base,
                    error=f"{exc.code}: {exc.message}"
                    if isinstance(exc, WorktreeError)
                    else str(exc),
                )
        app.state.worktrees = worktrees
        # The queue manager dispatches through the shared start helper, so
        # a queued task runs exactly the path a direct start takes. Its
        # startup scan also heals queue rows the dead process left behind:
        # steering whose target run is now terminal flips back into queued
        # tasks, and anything still waiting gets its dispatch attempt.
        queue_manager = RunQueueManager(runner, _start_run_for_thread)
        app.state.queue = queue_manager
        await queue_manager.startup_scan()
        try:
            yield
        finally:
            await queue_manager.aclose()
            await runner.aclose()
            # Language servers are child processes the pool kept for
            # workspaces this process served; shutdown is the one moment
            # no run can still need one, and each holds hundreds of
            # megabytes until told to go.
            await aclose_all_pools()
            worktrees.close()
            # Fold the WAL back once no writer is left: the -wal file a
            # long-lived server accumulates between autocheckpoints
            # otherwise lingers beside the database after it exits.
            with suppress(Exception):
                await asyncio.to_thread(checkpoint_wal, db)

    app = FastAPI(title="Alkaid", version="0.10.0", lifespan=lifespan)

    server_token = settings.server_token.get_secret_value()
    extra_hosts = {
        name.strip().lower()
        for name in settings.allowed_hosts.split(",")
        if name.strip()
    }

    def _supplied_token(request: Request) -> str:
        """The token this request proves it knows: header, bearer, or cookie."""
        supplied = request.headers.get("x-alkaid-token") or ""
        authorization = request.headers.get("authorization") or ""
        if authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
        return supplied or request.cookies.get("alkaid_token", "")

    def _token_matches(supplied: str) -> bool:
        """Constant-time comparison on bytes, never on text.

        hmac.compare_digest refuses non-ASCII strings and a header or cookie
        can carry any latin-1 byte, so comparing text would turn a wrong
        token into a 500 instead of a 401.
        """
        return hmac.compare_digest(
            supplied.encode("utf-8"), server_token.encode("utf-8")
        )

    @app.middleware("http")
    async def _local_guard(request: Request, call_next):
        # DNS rebinding reaches a loopback server carrying the attacker's
        # domain in Host: the browser resolved that name to this machine.
        # Refuse every dotted name that is not an IP literal or explicitly
        # allowed; dotless names (localhost, testserver) and IP literals
        # cannot be rebound through public DNS.
        raw_host = (request.headers.get("host") or "").rsplit(":", 1)[0]
        host = raw_host.strip("[]").lower()
        try:
            ipaddress.ip_address(host)
            is_ip = True
        except ValueError:
            is_ip = False
        if "." in host and not is_ip and host not in extra_hosts:
            return JSONResponse(
                {"detail": "host header not allowed for this local server"},
                status_code=421,
            )
        # The optional operator token gates every path, not just /api: an HTML
        # page that handed the cookie to anyone who asked would make the token
        # worth nothing. A browser cannot set a header on the page it opens, so
        # the entry URL carries the token once (?token=...) and the answer hands
        # over the cookie; every later request rides it.
        if server_token and not _token_matches(_supplied_token(request)):
            bootstrap = (
                request.method in ("GET", "HEAD")
                and not request.url.path.startswith("/api")
                and _token_matches(request.query_params.get("token") or "")
            )
            if not bootstrap:
                return JSONResponse(
                    {
                        "detail": "invalid or missing server token; open "
                        "/?token=<token> once to set the browser cookie"
                    },
                    status_code=401,
                )
            handed_over = RedirectResponse(
                str(request.url.remove_query_params("token")), status_code=303
            )
            handed_over.set_cookie(
                "alkaid_token", server_token, path="/", httponly=True, samesite="lax"
            )
            return handed_over
        return await call_next(request)

    # Added after the guard so CORS is the outermost layer: a preflight
    # carries no credentials, and a 401 or 421 must still answer with the
    # headers a cross-origin caller needs to read it.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_DEV_ORIGINS if cors_origins is None else cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _runner() -> RunRunner:
        return app.state.runner

    def _queue() -> RunQueueManager:
        return app.state.queue

    workspace_locks: dict[str, asyncio.Lock] = {}

    def _workspace_lock(key: str) -> asyncio.Lock:
        """One serializer per normcased workspace key, app-wide.

        The restore guards (no live run, no live background task) are
        synchronous loop checks followed by a seconds-long write phase on
        a worker thread; without this lock a run could register and start
        writing in exactly that window, and two concurrent restores could
        interleave their deletions into a mixed tree. One app means one
        serving process - the same single-process assumption the
        in-memory run registry already makes.
        """
        lock = workspace_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            workspace_locks[key] = lock
        return lock

    worktree_manager = WorktreeManager()

    worktree_lock = asyncio.Lock()
    """Serializes worktree mutations app-wide: they rewrite repository
    state through git subprocesses, and two of them racing one repository
    (or one colliding with the other's index lock) is exactly the
    interleaving the GIT_LOCK refusal exists for. The single-process
    serving assumption the in-memory run registry makes covers this lock
    too."""

    def _workspace_lock_key(workspace: str) -> str:
        """The lock key of one workspace: normcased resolved path."""
        return os.path.normcase(str(Path(workspace).expanduser().resolve()))

    def _worktree_store() -> WorktreeStore:
        """The app-lifetime binding store (lifespan-owned; quick row reads
        and writes all happen on the serving loop thread)."""
        return app.state.worktrees

    def _worktree_error(exc: WorktreeError) -> HTTPException:
        """Map one structured worktree refusal onto its HTTP response.

        State conflicts (an active run, a dirty main tree, a conflict, a
        missing or busy directory, repository lock contention) answer 409
        with the code and its structured evidence in the detail payload;
        INVALID_ARGUMENT answers 400; git being unusable (missing binary,
        timeout) answers 503; anything else is an unexpected git failure
        and answers 500. The code always rides the detail so the client
        can branch without string matching."""
        status = {
            "INVALID_ARGUMENT": 400,
            "GIT_TIMEOUT": 503,
            "GIT_UNAVAILABLE": 503,
            "GIT_ERROR": 500,
        }.get(exc.code, 409)
        return HTTPException(
            status_code=status,
            detail={"code": exc.code, "message": exc.message, **exc.detail},
        )

    def _run_active(thread_id: str, action: str) -> None:
        """Refuse one worktree action while the thread has a live run: a
        run rooted in the worktree and a merge or discard of the same
        directory would race each other's writes."""
        if _runner().active_runs(thread_id):
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "RUN_ACTIVE",
                    "message": f"a run is active on this thread; cancel or wait for it before {action}",
                },
            )

    def _workspace_tree_runs(base_workspace: str, exclude_thread_id: str) -> list[str]:
        """Live runs of OTHER threads that write this base workspace's
        main tree right now.

        A run writes the main tree exactly when its thread has no active
        worktree binding (an isolated run roots in its own worktree and
        its durable keys already ride the base); those shared runs race
        a merge's writes into the same tree and must refuse it. The scan
        walks the run registry - not the thread registry - so a run
        whose thread row has not landed yet still counts: its root is
        the registered workspace, or the app default for a thread a run
        is still registering lazily. All three stores are loop-thread
        state, read under the workspace lock the caller holds."""
        base_key = os.path.normcase(base_workspace)
        default_key = os.path.normcase(
            str(Path(str(app.state.workspace)).expanduser().resolve())
        )
        registry = ThreadRegistry(db)
        store = _worktree_store()
        blocking: list[str] = []
        try:
            for run_id, tid in _runner().active_runs().items():
                if tid == exclude_thread_id:
                    continue
                registered = registry.workspace_for(tid)
                root_key = (
                    os.path.normcase(str(Path(str(registered)).expanduser().resolve()))
                    if registered is not None
                    else default_key
                )
                if root_key != base_key:
                    continue
                binding = store.get(tid)
                if binding is not None and binding["status"] == WORKTREE_STATUS_ACTIVE:
                    continue
                blocking.append(run_id)
        finally:
            registry.close()
        return blocking

    @app.get("/api/health")
    def health() -> dict:
        """Liveness probe."""
        return {"ok": True}

    def _memory_ttl_days() -> int | None:
        """The configured memory TTL in whole days; None when unset."""
        stored = settings_store.get_all().get("memory_ttl_days")
        return stored if isinstance(stored, int) and stored > 0 else None

    @app.get("/api/settings")
    def get_app_settings() -> dict:
        """Effective runtime settings; stored overrides beat environment."""
        stored = settings_store.get_all()
        env = get_settings()
        budget = stored.get("budget")
        return {
            "settings": {
                "model": stored.get("model", env.model),
                "base_url": stored.get("base_url", env.base_url),
                "api_key_set": bool(stored.get("api_key") or env.api_key.get_secret_value()),
                "api_key_tail": str(stored.get("api_key") or env.api_key.get_secret_value())[-4:],
                "permission_mode": stored.get("permission_mode", "default"),
                "workspace": app.state.workspace,
                "model_profile": stored.get("model_profile"),
                "budget": budget if isinstance(budget, dict) else None,
                "memory_ttl_days": _memory_ttl_days(),
                "db_path": db,
            },
            "overridden": sorted(k for k in stored if k in {
                "model", "base_url", "api_key", "permission_mode", "workspace",
                "budget", "memory_ttl_days",
            }),
        }

    @app.put("/api/settings")
    async def put_app_settings(body: SettingsUpdate) -> dict:
        """Update runtime defaults; None fields stay unchanged.

        ``budget`` replaces the global default ceiling wholesale; a body
        of two nulls clears it back to unbounded. ``memory_ttl_days``
        bounds memory reads (an explicit null disables expiry).
        """
        updates: dict[str, Any] = {}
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
        if "budget" in body.model_fields_set:
            updates["budget"] = {
                "max_total_tokens": body.budget.max_total_tokens if body.budget else None,
                "max_cost_usd": body.budget.max_cost_usd if body.budget else None,
            }
        if "memory_ttl_days" in body.model_fields_set:
            # An explicit null clears the TTL (never expire); an omitted
            # key keeps the stored value, like every setting here. The
            # live runner picks the value up so runs started from now on
            # honor it without a restart.
            updates["memory_ttl_days"] = body.memory_ttl_days
        if not updates:
            raise HTTPException(status_code=422, detail="no setting to update")
        settings_store.set_many(updates)
        if "memory_ttl_days" in updates:
            # Publish to live runs only after the durable write succeeds;
            # otherwise a failed request would still change runtime behavior.
            runner = getattr(app.state, "runner", None)
            if runner is not None:
                runner.set_memory_ttl_days(body.memory_ttl_days)
        if "workspace" in updates:
            # Only the default for threads registered from now on; a
            # thread's own workspace never changes after registration.
            app.state.workspace = updates["workspace"]
        if "budget" in updates:
            # A changed global ceiling can uncap budget-blocked rows in
            # every thread; give each waiting queue its chance again.
            queue_manager = getattr(app.state, "queue", None)
            if queue_manager is not None:
                queue_manager.budgets_changed()
        return {"updated": sorted(updates)}

    @app.get("/api/usage")
    def usage() -> dict:
        """Token and cost usage aggregated across every terminal run -
        completed, failed, and cancelled alike, since their tokens were
        spent all the same."""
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

    def _fallback_cycle_reaches(profile_id: str, target_id: str) -> bool:
        """Whether following fallback links from ``target_id`` ever comes
        back to ``profile_id`` - the shape the CRUD layer refuses so the
        stored graph stays acyclic (the chain resolver truncates cycles
        defensively anyway, but creating one should be a visible error)."""
        seen: set[str] = set()
        current: str | None = target_id
        while current is not None and current not in seen:
            if current == profile_id:
                return True
            seen.add(current)
            row = profiles.credentials(current)
            current = row.get("fallback_profile") if row is not None else None
        return False

    def _validated_profile_fields(
        body: ModelProfileCreate, profile_id: str | None
    ) -> dict:
        fields: dict[str, Any] = {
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
        if body.context_window is not None and body.context_window < 4096:
            raise HTTPException(status_code=422, detail="context_window must be >= 4096 tokens")
        if body.max_output_tokens is not None and body.max_output_tokens < 256:
            raise HTTPException(
                status_code=422, detail="max_output_tokens must be >= 256 tokens"
            )
        if body.compaction_ratio is not None and not (
            0.1 <= body.compaction_ratio <= 0.95
        ):
            raise HTTPException(
                status_code=422, detail="compaction_ratio must be within 0.1-0.95"
            )
        fields["context_window"] = body.context_window
        fields["max_output_tokens"] = body.max_output_tokens
        fields["compaction_ratio"] = body.compaction_ratio
        _reject_max_tokens_conflict(
            body.max_output_tokens, fields["extra_body"]
        )
        _reject_context_limit_conflict(body.context_window, body.max_output_tokens)
        # The fallback target must exist, must not be the profile itself,
        # and must not lead back to it. Prices ride the request-layer
        # positivity constraints; here they only round the field set.
        fallback = body.fallback_profile.strip() if body.fallback_profile else None
        if fallback is not None:
            if profiles.get(fallback) is None:
                raise HTTPException(
                    status_code=422,
                    detail=f"fallback_profile {fallback!r} does not exist",
                )
            if fallback == profile_id:
                raise HTTPException(
                    status_code=422, detail="fallback_profile must not be the profile itself"
                )
            if profile_id is not None and _fallback_cycle_reaches(profile_id, fallback):
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"fallback_profile {fallback!r} leads back to "
                        f"{profile_id!r}; fallback chains must stay acyclic"
                    ),
                )
        fields["fallback_profile"] = fallback
        fields["input_price_per_million"] = body.input_price_per_million
        fields["output_price_per_million"] = body.output_price_per_million
        return fields

    def _reject_max_tokens_conflict(
        max_output_tokens: int | None, extra_body: dict | None
    ) -> None:
        """Refuse max_tokens set through both channels at once.

        extra_body reaches the provider verbatim and max_output_tokens is
        injected as max_tokens at model construction; keeping both would
        make the effective cap depend on which path wins, so the request
        is rejected instead of silently resolved.
        """
        if max_output_tokens is not None and extra_body and "max_tokens" in extra_body:
            raise HTTPException(
                status_code=422,
                detail="extra_body already sets max_tokens; remove one of the two",
            )

    def _reject_context_limit_conflict(
        context_window: int | None, max_output_tokens: int | None
    ) -> None:
        """Keep at least one input token inside the configured window."""
        if (
            context_window is not None
            and max_output_tokens is not None
            and max_output_tokens >= context_window
        ):
            raise HTTPException(
                status_code=422,
                detail="max_output_tokens must be smaller than context_window",
            )

    @app.post("/api/models", status_code=201)
    def create_model_profile(body: ModelProfileCreate) -> dict:
        """Add one model profile; the id defaults to a slug of the label."""
        explicit_id = (body.id or "").strip()
        profile_id = explicit_id or _slug(body.label.strip())
        if not explicit_id and profiles.get(profile_id) is not None:
            suffix = 2
            while profiles.get(f"{profile_id}-{suffix}") is not None:
                suffix += 1
            profile_id = f"{profile_id}-{suffix}"
        elif explicit_id and profiles.get(profile_id) is not None:
            raise HTTPException(status_code=409, detail="a model profile with this id exists")
        fields = _validated_profile_fields(body, profile_id)
        saved = profiles.upsert(profile_id, **fields)
        return {"model": saved}

    @app.put("/api/models/{profile_id}")
    def update_model_profile(profile_id: str, body: ModelProfileCreate) -> dict:
        """Replace one profile's fields; keep the stored api_key and
        context fields when omitted. The fallback and price fields keep
        their stored values when the key is absent from the body; an
        explicitly sent null clears the stored value."""
        existing = profiles.credentials(profile_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="unknown model profile")
        fields = _validated_profile_fields(body, profile_id)
        if not fields["api_key"]:
            fields["api_key"] = existing["api_key"]
        for key in ("context_window", "max_output_tokens", "compaction_ratio"):
            if fields[key] is None:
                fields[key] = existing.get(key)
        for key in (
            "fallback_profile",
            "input_price_per_million",
            "output_price_per_million",
        ):
            if key not in body.model_fields_set:
                fields[key] = existing.get(key)
        # The keep-old fill can itself produce the double-write: a profile
        # with a stored output cap edited to add an extra_body max_tokens.
        _reject_max_tokens_conflict(fields["max_output_tokens"], fields["extra_body"])
        _reject_context_limit_conflict(fields["context_window"], fields["max_output_tokens"])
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

        try:
            overrides: dict[str, Any] = {}
            if body.api_key and body.api_key.strip():
                overrides["api_key"] = body.api_key.strip()
            if isinstance(body.extra_body, dict):
                overrides["extra_body_json"] = json.dumps(
                    body.extra_body, ensure_ascii=False
                )
            settings = Settings(
                model=body.model.strip(),
                base_url=body.base_url.strip(),
                **overrides,
            )
            reply = build_chat_model(settings).invoke("Reply with exactly: ok")
            text = getattr(reply, "content", "")
            return {"ok": True, "reply": text if isinstance(text, str) else str(text)[:80]}
        except Exception as exc:  # provider errors carry actionable messages
            raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.get("/api/permissions")
    def get_permissions() -> dict:
        """The whole permissions document plus the built-in sensitive
        pattern tables (read-only display: those layers cannot be turned
        off from here).

        The policy is rebuilt from the file at every run start, so rule
        and entry changes take effect on the next run - runs already in
        flight keep the policy they were built with. A file that cannot
        be parsed answers 500 with the reason: never a silently reset
        document.
        """
        try:
            document = permission_policy.load_document()
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {
            "version": document["version"],
            "file": str(permission_policy.PERMISSIONS_FILE),
            "allow": document["allow"],
            "rules": document["rules"],
            "sensitive": {
                "deny": list(permission_policy.SENSITIVE_DENY_GLOBS),
                "ask": list(permission_policy.SENSITIVE_ASK_GLOBS),
            },
        }

    @app.post("/api/permissions/rules", status_code=201)
    def create_permission_rule(body: PermissionRuleCreate) -> dict:
        """Add one user rule to the permissions file; the next run's
        policy is built from the result."""
        cleaned = {
            key: (value or "").strip()
            for key, value in {
                "command_prefix": body.command_prefix,
                "path_glob": body.path_glob,
                "env_var": body.env_var,
                "domain_glob": body.domain_glob,
            }.items()
        }
        if not any(cleaned.values()):
            raise HTTPException(
                status_code=422,
                detail=f"a rule needs at least one of {list(cleaned)}",
            )
        try:
            document = permission_policy.load_document()
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        rule_id = (body.id or "").strip() or _slug(
            f"{body.effect} {next(value for value in cleaned.values() if value)}"
        )
        if any(rule["id"] == rule_id for rule in document["rules"]):
            raise HTTPException(
                status_code=409, detail=f"a rule with id {rule_id!r} exists"
            )
        rule = permission_policy.RuleEntry(
            id=rule_id,
            effect=body.effect,
            tool=(body.tool or "*").strip() or "*",
            note=(body.note or "").strip() or None,
            **{key: value or None for key, value in cleaned.items()},
        )
        try:
            permission_policy.append_rule(rule)
        except ValueError as exc:
            # The pre-check above owns the 409; reaching here means the
            # file turned unreadable underneath the request.
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"rule": permission_policy.rule_to_dict(rule)}

    @app.delete("/api/permissions/rules/{rule_id}")
    def delete_permission_rule(rule_id: str) -> dict:
        """Remove one user rule; an unknown id answers 404."""
        try:
            removed = permission_policy.remove_rule(rule_id)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        if not removed:
            raise HTTPException(status_code=404, detail=f"unknown rule {rule_id!r}")
        return {"removed": rule_id}

    @app.delete("/api/permissions/allow")
    def delete_remembered_entry(
        tool: str = "", path: str | None = None, command: str | None = None,
        domain: str | None = None,
    ) -> dict:
        """Remove remembered allowance entries by their natural key:
        the tool plus the path, command, and/or domain they were pinned
        to (omitted query parameters read as the nulls they were stored
        as). The domain axis is what makes a remembered web_fetch host
        deletable - the entry stores it, so the delete must carry it."""
        if not tool.strip():
            raise HTTPException(status_code=422, detail="tool is required")
        try:
            removed = permission_policy.remove_allow_entry(
                tool.strip(), path=path, command=command, domain=domain
            )
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        if not removed:
            raise HTTPException(
                status_code=404, detail="no remembered entry matches that key"
            )
        return {"removed": True}

    def _memory_namespace(scope: str, workspace: str | None) -> tuple[str, ...]:
        """The store namespace of one memory tier for a management call.

        The user tier is global; the project tier is keyed by an explicit
        workspace path, and a call without one is refused rather than
        fallen back to the app's default workspace - the caller's screen
        may be showing a different project, and a silent fallback would
        read or write a tier the caller cannot even see.
        """
        if scope == "user":
            return USER_NAMESPACE
        if not workspace or not str(workspace).strip():
            raise HTTPException(
                status_code=422,
                detail="workspace is required for project-tier memory operations",
            )
        root = Path(str(workspace)).expanduser().resolve()
        return project_namespace(str(root))

    def _reject_sensitive_memory(content: str) -> None:
        """400 when content carries a credential-shaped value.

        The same pure screen the save tool applies, so the human channel
        cannot park what the model channel would refuse; the stored item
        (if any) stays untouched on refusal.
        """
        label = find_sensitive_content(content)
        if label is not None:
            raise HTTPException(
                status_code=400,
                detail=f"content matches sensitive pattern '{label}'; rewrite without the secret",
            )

    def _reject_bad_memory_key(key: str) -> None:
        """422 unless the key has the shape every memory key must have
        and carries no credential-shaped value (a key rides the run-start
        snapshot into every system prompt, exactly like content)."""
        if not KEY_PATTERN.match(key):
            raise HTTPException(
                status_code=422,
                detail="key must match [A-Za-z0-9._-] and be 1-64 characters",
            )
        label = find_sensitive_content(key)
        if label is not None:
            raise HTTPException(
                status_code=422,
                detail=f"key matches sensitive pattern '{label}'; rewrite without the secret",
            )

    @app.get("/api/memory")
    async def list_memory(
        scope: Literal["user", "project"] = "user",
        workspace: str | None = None,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict:
        """One memory tier as management rows, newest first.

        The project tier requires its ``workspace``; without one the call
        answers 422 rather than listing the default workspace's tier.
        Every physical row is listed - duplicates are counted per item
        (same normalized content within the fetched window), never
        hidden, because this is the view deletion operates on. Each row
        carries the sensitive-pattern label (for hunting secrets saved
        before the screen existed) and the TTL expiry flag, both derived
        at read time; pagination rides the store's own offset.
        """
        namespace = _memory_namespace(scope, workspace)
        cutoff = memory_ttl_cutoff(_memory_ttl_days())
        async with open_store(db) as memory:
            # Fetch the whole leading window, then slice, so duplicate
            # counts stay stable across pages.
            found = await memory.asearch(namespace, limit=limit + offset)
        rows = []
        for item in found:
            value = item.value if isinstance(item.value, dict) else {}
            content = str(value.get("content", ""))
            rows.append(
                {
                    "moment": as_utc(item.updated_at),
                    "row": {
                        "scope": scope,
                        "key": item.key,
                        "content": content,
                        "first_written": value.get("first_written"),
                        "updated_at": item.updated_at.isoformat()
                        if item.updated_at is not None
                        else None,
                        "sensitive": find_sensitive_content(content),
                        "expired": is_expired(item.updated_at, cutoff),
                    },
                }
            )
        rows.sort(key=lambda pair: pair["moment"], reverse=True)
        duplicate_counts: dict[str, int] = {}
        for pair in rows:
            normalized = normalize_memory_content(pair["row"]["content"])
            duplicate_counts[normalized] = duplicate_counts.get(normalized, 0) + 1
        items = []
        for pair in rows[offset : offset + limit]:
            row = pair["row"]
            row["duplicates"] = duplicate_counts[normalize_memory_content(row["content"])] - 1
            items.append(row)
        return {"items": items, "count": len(items)}

    @app.post("/api/memory", status_code=201)
    async def create_memory(body: MemoryWrite) -> dict:
        """Create or overwrite one memory item from the management UI.

        Shares the write path with the model-facing save tool
        (``first_written`` survives an overwrite) and its sensitive-
        content screen; a refusal stores nothing.
        """
        _reject_sensitive_memory(body.content)
        _reject_bad_memory_key(body.key)
        namespace = _memory_namespace(body.scope, body.workspace)
        async with open_store(db) as memory:
            saved = await upsert_memory(memory, namespace, body.key, body.content)
        return {"memory": saved | {"scope": body.scope}}

    @app.put("/api/memory")
    async def update_memory(body: MemoryWrite) -> dict:
        """Edit one item's content in place; ``first_written`` survives.

        An unknown key answers 404 (creation is the POST channel);
        sensitive content answers 400 with the stored value unchanged.
        """
        _reject_sensitive_memory(body.content)
        _reject_bad_memory_key(body.key)
        namespace = _memory_namespace(body.scope, body.workspace)
        async with open_store(db) as memory:
            if await memory.aget(namespace, body.key) is None:
                raise HTTPException(status_code=404, detail="unknown memory key")
            saved = await upsert_memory(memory, namespace, body.key, body.content)
        return {"memory": saved | {"scope": body.scope}}

    @app.delete("/api/memory")
    async def delete_memory(
        scope: Literal["user", "project"],
        key: str,
        workspace: str | None = None,
    ) -> dict:
        """Delete one memory item; an unknown key answers 404.

        The project tier requires its ``workspace`` (422 without one)."""
        namespace = _memory_namespace(scope, workspace)
        async with open_store(db) as memory:
            if await memory.aget(namespace, key) is None:
                raise HTTPException(status_code=404, detail="unknown memory key")
            await memory.adelete(namespace, key)
        return {"removed": key, "scope": scope}

    @app.delete("/api/memory/all")
    async def purge_memory(
        scope: Literal["user", "project", "both"],
        workspace: str | None = None,
    ) -> dict:
        """Clear whole tiers: one tier, or both (user plus this
        workspace's project tier).

        Any scope that touches the project tier (project or both)
        requires its ``workspace`` - 422 without one, so a "clear both"
        click can never fall through to a default-workspace tier the
        caller cannot see. Deletion is physical and immediate - this is
        the one path that retires expired rows. A run already in flight
        keeps the memory block it was built with; new runs see the
        cleared tiers.
        """
        targets: list[tuple[str, tuple[str, ...]]] = []
        if scope in ("user", "both"):
            targets.append(("user", USER_NAMESPACE))
        if scope in ("project", "both"):
            targets.append(("project", _memory_namespace("project", workspace)))
        purged = 0
        async with open_store(db) as memory:
            for _, namespace in targets:
                purged += await purge_namespace(memory, namespace)
        return {"purged": purged, "scope": scope}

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
            threads = await asyncio.to_thread(
                lambda: [
                    row
                    for row in registry.list_threads()
                    if os.path.normcase(row.workspace) == os.path.normcase(workspace_key)
                ]
            )
        finally:
            registry.close()
        if not threads:
            raise HTTPException(status_code=404, detail="unknown project")
        if any(_runner().active_runs(row.thread_id) for row in threads):
            raise HTTPException(status_code=409, detail="a run is active in this project; cancel it first")
        terminals = _runner().terminals
        if any(
            record.status == TASK_STATUS_RUNNING
            for record in terminals.list_tasks(workspace_key)
        ):
            raise HTTPException(
                status_code=409,
                detail="a background task is still running in this project; stop it first",
            )
        removed_ids = {row.thread_id for row in threads}

        def _project_threads() -> list:
            """Current registry rows of this workspace (a raced run can
            re-register a thread that was just removed)."""
            reg = ThreadRegistry(db)
            try:
                return [
                    r
                    for r in reg.list_threads()
                    if os.path.normcase(r.workspace) == os.path.normcase(workspace_key)
                ]
            finally:
                reg.close()

        # The guards above ran before several awaits, so a run or task may
        # have started in that window - anything that did must not survive
        # its own bookkeeping. Each pass removes the thread rows (including
        # any a raced run re-registered), then stops/cancels whatever raced
        # in BEFORE dropping its rows: a task cleared while its process
        # lives would be a leak with no bookkeeping left to stop it through.
        tasks_cleared = 0
        swept_clean = False
        for _ in range(3):
            pass_rows = _project_threads()
            # A thread registered in the window joins the sweep set: its
            # runs and tasks raced in just like the original ones.
            removed_ids.update(row.thread_id for row in pass_rows)
            for row in pass_rows:
                # The thread removal takes its own per-thread queue lock
                # and pushes blocking SQLite work off the loop thread.
                await remove_thread(row.thread_id)
            raced_runs = [
                run_id
                for run_id, tid in _runner().active_runs().items()
                if tid in removed_ids
            ]
            raced_tasks = [
                record
                for record in terminals.list_tasks(workspace_key)
                if record.status == TASK_STATUS_RUNNING
            ]
            if not raced_runs and not raced_tasks:
                swept_clean = True
                break
            for run_id in raced_runs:
                await _runner().cancel(run_id, "project removed")
            for record in raced_tasks:
                try:
                    await terminals.stop(record.task_id, reason="project removed")
                except TerminalTaskError:
                    pass  # finalized concurrently; the final clear still drops its rows
        if not swept_clean:
            ev(
                log,
                "project.remove_race_unsettled",
                workspace=workspace_key,
            )
        # Terminal task rows are workspace-scoped and must not outlive the
        # project either: a workspace recreated at this path would inherit
        # a foreign task history. Only terminal rows remain by now (the
        # live-task guard above refused otherwise, and the sweep stopped
        # whatever raced into the window).
        tasks_cleared += terminals.clear_workspace(workspace_key)
        # Worktree bindings followed their threads out (the per-thread
        # cascade inside remove_thread); any row a race left behind must
        # not outlive the project either - a workspace recreated at this
        # path would inherit a foreign isolation.
        project_worktrees = WorktreeStore(db)
        try:
            worktrees_cleared = project_worktrees.remove_for_workspace(workspace_key)
        finally:
            project_worktrees.close()
        # Runs cancelled by the sweep wrote their terminal events after the
        # thread rows were deleted; drop those ghost rows so the project
        # leaves nothing behind in the event log either.
        event_store = EventStore(db)
        try:
            for thread_id in removed_ids:
                event_store.remove_thread(thread_id)
        finally:
            event_store.close()
        # Project-tier memories must not outlive the project: a workspace
        # recreated at the same path would otherwise inherit them.
        async with open_store(db) as memory_store:
            purged = await purge_project_memory(memory_store, workspace_key)
        return {
            "removed": len(threads),
            "memories_purged": purged,
            "tasks_cleared": tasks_cleared,
            "worktrees_cleared": worktrees_cleared,
            "workspace": workspace_key,
        }

    @app.get("/api/threads")
    async def list_threads() -> dict:
        """Every recorded thread, most recently active first.

        Each row carries the thread's live worktree binding additively
        (``worktree_status``/``worktree_branch``, null when the thread
        runs in the shared workspace) so clients can badge isolated
        threads from this one listing."""
        registry = ThreadRegistry(db)
        try:
            rows = await asyncio.to_thread(
                lambda: [asdict(row) for row in registry.list_threads()]
            )
        finally:
            registry.close()
        bindings = {
            row["thread_id"]: row for row in _worktree_store().list_active()
        }
        for row in rows:
            binding = bindings.get(row["thread_id"])
            row["worktree_status"] = binding["status"] if binding else None
            row["worktree_branch"] = binding["branch"] if binding else None
        return {"threads": rows}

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
    async def remove_thread(thread_id: str) -> dict:
        """Drop one conversation: checkpoints, journal, registry, events.

        The check and the cascade run under the queue manager's thread
        lock: a dispatch that has claimed a waiting row but not yet
        started its run holds that lock, so removal cannot delete every
        trace of the thread and then watch the in-flight start
        re-register it as a ghost run. A direct REST start shares no
        queue lock, so after the cascade a short sweep re-checks for runs
        that raced in, cancels them, and drops whatever they wrote -
        the same discipline project removal follows.
        """

        def _drop_records() -> bool | None:
            """One full cascade pass; None when the thread is unknown.

            Every store here is opened and closed locally: this runs on a
            worker thread, and the runner's long-lived queue connection
            belongs to the serving loop alone. The registry row goes LAST
            (the CLI's discipline): the stores share no transaction, so an
            interrupted pass leaves the row in place and the request can
            simply be repeated instead of 404-ing over orphaned records.
            """
            registry = ThreadRegistry(db)
            try:
                if registry.workspace_for(thread_id) is None:
                    return None
            finally:
                registry.close()
            # The thread's worktree binding row dies with it (the
            # directory and branch went in the locked cascade discard
            # the endpoint ran before this pass); any row a failure left
            # behind still goes, so no ghost isolation outlives its
            # thread.
            worktrees = WorktreeStore(db)
            try:
                worktrees.remove(thread_id)
            finally:
                worktrees.close()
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
            # Snapshots belong to the thread's runs; their blobs go through
            # the same reference-counted GC, so snapshots other threads in a
            # shared workspace still reference keep their content.
            snapshots = SnapshotStore(db)
            try:
                snapshots.remove_thread(thread_id)
            finally:
                snapshots.close()
            # Queued rows must not outlive their thread either: a recreated
            # thread id would inherit a foreign waiting queue.
            queue_store = TaskQueueStore(db)
            try:
                queue_store.remove_thread(thread_id)
            finally:
                queue_store.close()
            # The thread's budget override dies with it too: a recreated
            # id starts from whatever the global default says.
            budgets = ThreadBudgetStore(db)
            try:
                budgets.remove(thread_id)
            finally:
                budgets.close()
            registry = ThreadRegistry(db)
            try:
                removed = registry.remove(thread_id)
            finally:
                registry.close()
            return removed

        async def _cascade_discard_worktree() -> None:
            """The thread's worktree dies with it, under the same
            serialization the discard endpoint uses (best-effort: a
            directory held by a Windows file lock must not block the
            deletion - the failure is logged and the branch may need a
            manual `git worktree prune`)."""
            binding = _worktree_store().get(thread_id)
            if binding is None or binding["status"] != WORKTREE_STATUS_ACTIVE:
                return
            async with worktree_lock:
                async with _workspace_lock(
                    _workspace_lock_key(binding["base_workspace"])
                ):
                    try:
                        await asyncio.to_thread(
                            worktree_manager.discard,
                            binding["base_workspace"],
                            worktree_path=binding["worktree_path"],
                            branch=binding["branch"],
                        )
                    except WorktreeError as exc:
                        ev(
                            log,
                            "worktree.cascade_failed",
                            thread_id=thread_id,
                            branch=binding["branch"],
                            error=f"{exc.code}: {exc.message}",
                        )

        async with _queue().exclusive(thread_id):
            if _runner().active_runs(thread_id):
                raise HTTPException(
                    status_code=409,
                    detail="a run is active on this thread; cancel it first",
                )
            await _cascade_discard_worktree()
            removed = await asyncio.to_thread(_drop_records)
            if removed is None:
                raise HTTPException(status_code=404, detail="unknown thread")
            swept_clean = False
            for _ in range(3):
                raced = list(_runner().active_runs(thread_id))
                if not raced:
                    swept_clean = True
                    break
                for run_id in raced:
                    await _runner().cancel(run_id, "thread removed")
                # The cancelled runs wrote their terminal bookkeeping after
                # the rows were dropped; remove it before re-checking.
                await asyncio.to_thread(_drop_records)
            if not swept_clean:
                ev(log, "thread.remove_race_unsettled", thread_id=thread_id)
            return {"removed": removed}

    async def _start_run_for_thread(
        thread_id: str,
        task: str,
        permission_mode: str | None,
        model_profile: str | None,
        run_budget: BudgetBody | None = None,
    ):
        """Start one run on a thread the way the start endpoint does.

        The single start path shared by the REST endpoint and the queue
        manager's dispatch: the model chain is resolved per run (the
        explicit profile, then the activation, then the inline stored
        overrides, then the environment; fallback links trail the pick),
        the permission mode falls back body-first to the stored default,
        and a registered thread runs inside its own workspace. Raises
        ``ValueError`` for a model profile that no longer resolves,
        :class:`ThreadBusyError` when the thread still has a live run,
        and :class:`ThreadBudgetExceededError` when the thread's spend
        already crossed the effective budget - the endpoint maps all
        three to HTTP, the queue manager leaves the row pending. Every
        run started here also notifies the queue manager when it ends, so
        a waiting task dispatches into the freed slot whatever started
        the run before it.
        """
        # Resolved in this module's namespace so tests keep one seam to
        # inject a model double through.
        if model_profile is not None and profiles.get(model_profile) is None:
            raise ValueError(f"unknown model profile {model_profile!r}")
        # The spend gate runs before any model is built: refusing an
        # overspent thread must cost nothing and succeed whatever the
        # chain resolution would do.
        budget = _effective_budget(thread_id, run_budget)
        if budget is not None:
            _enforce_budget_gate(thread_id, budget)
        chain = _resolve_model_chain(model_profile)
        # Every chain - depth one included - rides the fallback wrapper:
        # its runtime log is where usage and switch records live, so a
        # priced single profile must cost its runs exactly like a chain
        # does instead of silently reporting nothing.
        model = build_chat_model_chain(chain, builder=build_chat_model)
        # The context limits ride beside the model: the window sizes this
        # run's compaction (narrowed to the chain's smallest configured
        # window, so a fallback backup never receives an oversized
        # prompt), and the output cap already reached each delegate
        # through chat_model_kwargs.
        model_limits = chain_model_limits(chain)
        stored = settings_store.get_all()
        mode = permission_mode or stored.get("permission_mode") or "default"
        # A registered thread runs inside its own workspace (the same
        # guard the CLI enforces); unregistered ids take the app default.
        workspace = app.state.workspace
        registry = ThreadRegistry(db)
        try:
            registered = registry.workspace_for(thread_id)
        finally:
            registry.close()
        if registered is not None:
            workspace = registered
        # Held only across the run's registration: a restore's workspace
        # guard (taken under the same lock) can then never slip between
        # this run becoming visible and its driving task starting, and a
        # merge or discard of the thread's worktree (which holds this
        # lock inside the worktree lock) cannot delete the directory
        # under a registration reading it. The run itself executes
        # outside the lock. The key stays the BASE workspace: that is
        # the tree a restore rewrites, whether or not this particular
        # run is rooted in a worktree of it.
        workspace_key = os.path.normcase(
            str(Path(str(workspace)).expanduser().resolve())
        )
        async with _workspace_lock(workspace_key):
            # An active worktree binding reroots this run into the
            # isolated checkout while every durable key (registry,
            # memory, snapshots) stays on the base workspace - exactly
            # the split start_run's ``base_workspace`` parameter exists
            # for. The binding is (re-)read INSIDE the lock so the
            # discard-vs-start race resolves one way or the other: a
            # discard that won leaves a terminal row and this run goes
            # shared, never into a directory mid-deletion. A binding
            # whose directory was deleted by hand fails closed here:
            # the run must never fall back to the shared workspace it
            # was isolated from.
            run_workspace = workspace
            base_workspace = None
            bindings = getattr(app.state, "worktrees", None)
            binding = bindings.get(thread_id) if bindings is not None else None
            if binding is not None and binding["status"] == WORKTREE_STATUS_ACTIVE:
                worktree_dir = Path(binding["worktree_path"])
                if not worktree_dir.is_dir():
                    raise HTTPException(
                        status_code=409,
                        detail={
                            "code": "WORKTREE_MISSING",
                            "message": "the thread's worktree directory does not "
                            "exist; discard the isolation and create a new one",
                            "worktree_path": binding["worktree_path"],
                        },
                    )
                run_workspace = str(worktree_dir)
                base_workspace = binding["base_workspace"]
            handle = await _runner().start_run(
                task,
                thread_id=thread_id,
                model=model,
                permission_mode=cast(PermissionMode, mode),
                workspace=run_workspace,
                base_workspace=base_workspace,
                approval_wait=True,
                model_limits=model_limits,
                budget=budget,
            )
        queue_manager = getattr(app.state, "queue", None)
        if queue_manager is not None:
            handle.task.add_done_callback(
                lambda _task, tid=thread_id: queue_manager.on_run_end(tid)
            )
        return handle

    @app.post("/api/threads/{thread_id}/runs", status_code=201)
    async def start_run(thread_id: str, body: RunCreate) -> dict:
        """Start one run on a thread; its events stream from /events."""
        if _runner().active_runs(thread_id):
            raise HTTPException(
                status_code=409,
                detail="a run is already active on this thread; wait for it or cancel it",
            )
        try:
            handle = await _start_run_for_thread(
                thread_id,
                body.task,
                body.permission_mode,
                body.model_profile,
                run_budget=body.budget,
            )
        except ThreadBusyError as exc:
            # The runner's own busy guard is the authority: a start
            # that slipped past the endpoint's check still answers as
            # the same usage error, not a 500.
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ThreadBudgetExceededError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="unknown model profile") from exc
        return {"run_id": handle.run_id, "thread_id": thread_id}

    @app.get("/api/runs/{run_id}")
    async def run_detail(run_id: str) -> dict:
        """One run's record plus live ownership.

        ``active`` says whether this process's executor still drives the
        run; a row stuck at running with active=false is an orphan (the
        process that owned it died) and safe to treat as dead.
        """
        runner = _runner()
        row = await asyncio.to_thread(runner.run_row, run_id)
        if row is None:
            raise HTTPException(status_code=404, detail="unknown run")
        return {"run": dict(row), "active": runner.is_active(run_id)}

    @app.get("/api/threads/{thread_id}/events")
    async def thread_events(thread_id: str, after: int = 0) -> dict:
        """A thread's persisted events past a cursor (history/reconnect)."""
        runner = _runner()
        events = await asyncio.to_thread(runner.replay_thread, thread_id, after=after)
        next_cursor = events[-1]["seq"] if events else after
        return {"events": events, "next_cursor": next_cursor}

    @app.post("/api/threads/{thread_id}/queue", status_code=201)
    async def enqueue_task(thread_id: str, body: QueueCreate) -> dict:
        """Park one task in the thread's queue until a run slot opens.

        An idle thread dispatches the row right away (the row is its own
        receipt: the answer contains the stored item and its position,
        and the queue.enqueued event is already on the thread timeline).
        The permission mode and model profile are stored as given and
        resolved at dispatch time, like every start does.
        """
        if not body.task.strip():
            raise HTTPException(status_code=422, detail="task must not be blank")
        if body.model_profile is not None and profiles.get(body.model_profile) is None:
            raise HTTPException(status_code=404, detail="unknown model profile")
        if _runner().queue_store is None:
            raise HTTPException(
                status_code=503, detail="the thread queue requires a durable server"
            )
        row = await _queue().enqueue(
            thread_id,
            body.task.strip(),
            permission_mode=body.permission_mode,
            model_profile=body.model_profile,
        )
        # The row may already have left pending: a dispatch task in flight
        # (an earlier kick) can claim it during the enqueue's own await,
        # and a claimed row is dispatched until a pre-flight refusal
        # requeues it. A row that is no longer waiting has no position -
        # report 0 instead of crashing on the index.
        pending_rows = await asyncio.to_thread(_queue().pending, thread_id)
        pending_ids = [item["item_id"] for item in pending_rows]
        position = (
            pending_ids.index(row["item_id"]) + 1
            if row["item_id"] in pending_ids
            else 0
        )
        return {"item": row, "position": position}

    @app.get("/api/threads/{thread_id}/queue")
    async def list_queue(thread_id: str) -> dict:
        """The thread's pending queue rows, oldest first.

        Reading also schedules one dispatch attempt: a row left pending
        by a trigger that never fired (a run end nobody hooked) gets its
        chance here, so polling alone keeps the queue draining. The read
        is poll-sourced, so its budget refusals never count toward a
        row's auto-skip cap. Each row carries ``blocked`` - True while
        the manager stopped auto-dispatching it over repeated budget
        refusals - so a waiting task says why it waits."""
        if _runner().queue_store is None:
            raise HTTPException(
                status_code=503, detail="the thread queue requires a durable server"
            )
        _queue().kick(thread_id, source="poll")
        pending_rows = await asyncio.to_thread(_queue().pending, thread_id)
        items = [
            {**row, "blocked": _queue().is_budget_blocked(row["item_id"])}
            for row in pending_rows
        ]
        return {"items": items}

    @app.delete("/api/threads/{thread_id}/queue")
    async def clear_queue(thread_id: str) -> dict:
        """Cancel every pending queue row; one queue.canceled event each."""
        if _runner().queue_store is None:
            raise HTTPException(
                status_code=503, detail="the thread queue requires a durable server"
            )
        canceled = await _queue().clear(thread_id)
        return {"canceled": canceled}

    @app.delete("/api/threads/{thread_id}/queue/{item_id}")
    async def cancel_queue_item(thread_id: str, item_id: str) -> dict:
        """Drop one pending queue row; dispatched rows are a run's to cancel."""
        if _runner().queue_store is None:
            raise HTTPException(
                status_code=503, detail="the thread queue requires a durable server"
            )
        try:
            row = await _queue().cancel_item(thread_id, item_id)
        except QueueItemUnknownError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except QueueItemNotPendingError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"item_id": item_id, "status": "canceled", "task": row["task"]}

    def _budget_view(thread_id: str, override: dict | None) -> dict:
        """The budget answer body: override, effective scope, and spend."""
        effective = override
        if effective is None or (
            effective.get("max_total_tokens") is None
            and effective.get("max_cost_usd") is None
        ):
            stored_global = settings_store.get_all().get("budget")
            if isinstance(stored_global, dict):
                effective = stored_global
        store = EventStore(db)
        try:
            spend = store.thread_spend(thread_id)
        finally:
            store.close()
        return {
            "thread_id": thread_id,
            "budget": override,
            "effective": effective,
            "spend": spend,
        }

    @app.get("/api/threads/{thread_id}/budget")
    def get_thread_budget(thread_id: str) -> dict:
        """The thread's budget override, the effective ceiling in force
        (thread override, else global default), and the thread's spend."""
        registry = ThreadRegistry(db)
        try:
            known = registry.workspace_for(thread_id) is not None
        finally:
            registry.close()
        if not known:
            raise HTTPException(status_code=404, detail="unknown thread")
        budgets = ThreadBudgetStore(db)
        try:
            row = budgets.get(thread_id)
        finally:
            budgets.close()
        override = (
            {
                "max_total_tokens": row["max_total_tokens"],
                "max_cost_usd": row["max_cost_usd"],
            }
            if row is not None
            else None
        )
        return _budget_view(thread_id, override)

    @app.put("/api/threads/{thread_id}/budget")
    async def put_thread_budget(thread_id: str, body: ThreadBudgetUpdate) -> dict:
        """Replace the thread's budget override (both axes at once).

        Sent-null clears an axis; a body of two nulls clears the override
        entirely (the global default, if any, takes over). Values must be
        positive when present.
        """
        registry = ThreadRegistry(db)
        try:
            known = (await asyncio.to_thread(registry.workspace_for, thread_id)) is not None
        finally:
            registry.close()
        if not known:
            raise HTTPException(status_code=404, detail="unknown thread")
        budgets = ThreadBudgetStore(db)
        try:
            row = await asyncio.to_thread(
                budgets.upsert,
                thread_id,
                max_total_tokens=body.max_total_tokens,
                max_cost_usd=body.max_cost_usd,
            )
        finally:
            budgets.close()
        # A raised (or lowered) ceiling may unblock capped queue rows.
        queue_manager = getattr(app.state, "queue", None)
        if queue_manager is not None:
            queue_manager.budget_changed(thread_id)
        override = (
            None
            if row is None
            else {
                "max_total_tokens": row["max_total_tokens"],
                "max_cost_usd": row["max_cost_usd"],
            }
        )
        return await asyncio.to_thread(_budget_view, thread_id, override)

    @app.delete("/api/threads/{thread_id}/budget")
    async def delete_thread_budget(thread_id: str) -> dict:
        """Clear the thread's budget override; the global default, if any,
        becomes the effective ceiling again."""
        registry = ThreadRegistry(db)
        try:
            known = (await asyncio.to_thread(registry.workspace_for, thread_id)) is not None
        finally:
            registry.close()
        if not known:
            raise HTTPException(status_code=404, detail="unknown thread")
        budgets = ThreadBudgetStore(db)
        try:
            removed = await asyncio.to_thread(budgets.remove, thread_id)
        finally:
            budgets.close()
        # Removing the override changes the effective ceiling exactly as a
        # PUT does: queue rows capped by budget refusals get their dispatch
        # chance again.
        queue_manager = getattr(app.state, "queue", None)
        if queue_manager is not None:
            queue_manager.budget_changed(thread_id)
        return (await asyncio.to_thread(_budget_view, thread_id, None)) | {"removed": removed}

    def _registered_workspace(thread_id: str) -> str:
        """The workspace a thread is registered in; 404 when unknown.

        Worktree operations key on the registered workspace, so an
        unregistered id has no base to isolate and is refused rather than
        fallen back to the app default (unlike runs, which may register a
        thread lazily)."""
        registry = ThreadRegistry(db)
        try:
            registered = registry.workspace_for(thread_id)
        finally:
            registry.close()
        if registered is None:
            raise HTTPException(status_code=404, detail="unknown thread")
        return registered

    def _active_binding(thread_id: str) -> dict:
        """The thread's live worktree binding; 404 when it has none.

        A binding that already told its end story (merged, discarded) is
        not an error: the thread simply runs shared again, and the next
        creation replaces the row."""
        binding = _worktree_store().get(thread_id)
        if binding is None or binding["status"] != WORKTREE_STATUS_ACTIVE:
            raise HTTPException(
                status_code=404, detail="the thread has no active worktree"
            )
        return binding

    def _worktree_preview_diff(base_workspace: str, base_ref: str, branch: str) -> tuple[str, bool]:
        """The three-dot diff a merge of ``branch`` would land, assembled
        with the same fixed-argv read-only discipline and truncation the
        git_diff tool view applies. A refusal degrades to an empty
        preview: the manager's own state call owns the fail-closed
        guards, and the preview must never fail the request they passed."""
        try:
            cp = _run_git(
                Path(base_workspace),
                "diff", "--no-textconv", "--no-ext-diff",
                f"{base_ref}...{branch}",
            )
            _check_git_result(cp, "diff")
        except ToolException:
            return "", False
        return _truncate_middle(cp.stdout.decode("utf-8", errors="replace"))

    @app.post("/api/threads/{thread_id}/worktree", status_code=201)
    async def create_worktree(thread_id: str) -> dict:
        """Give one thread a private worktree of its workspace.

        A human action, not a model tool, and not permission-gated - like
        cancelling a run, the POST itself is the decision. Guards: the
        thread must be registered and idle, the installation-wide ceiling
        on active worktrees must have room, and a thread with an active
        binding is refused (the store's upsert-overwrite is reserved for
        rebuilding after a terminal status, never for silently replacing
        a live isolation). Every guard and the store write run inside
        both locks: the worktree lock keeps concurrent creates from
        doubling directories or slipping past the ceiling, and the base
        workspace lock closes the window where a run of this thread
        registers shared while the binding row is still landing."""
        base = _registered_workspace(thread_id)
        store = _worktree_store()
        async with worktree_lock:
            async with _workspace_lock(_workspace_lock_key(base)):
                _run_active(thread_id, "isolating the thread in a worktree")
                existing = store.get(thread_id)
                if existing is not None and existing["status"] == WORKTREE_STATUS_ACTIVE:
                    raise HTTPException(
                        status_code=409,
                        detail={
                            "code": "ALREADY_EXISTS",
                            "message": "this thread already has an active worktree; "
                            "merge or discard it first",
                            "branch": existing["branch"],
                            "worktree_path": existing["worktree_path"],
                        },
                    )
                if store.active_count() >= MAX_ACTIVE_WORKTREES:
                    raise HTTPException(
                        status_code=409,
                        detail={
                            "code": "WORKTREE_LIMIT",
                            "message": f"at most {MAX_ACTIVE_WORKTREES} worktrees may "
                            "be active at once; merge or discard one first",
                            "limit": MAX_ACTIVE_WORKTREES,
                        },
                    )
                try:
                    binding = await asyncio.to_thread(worktree_manager.create, base)
                except WorktreeError as exc:
                    raise _worktree_error(exc) from exc
                store.upsert(
                    thread_id,
                    base_workspace=binding["base_workspace"],
                    worktree_path=binding["worktree_path"],
                    branch=binding["branch"],
                    base_ref=binding["base_ref"],
                    base_commit=binding["base_commit"],
                )
        ev(
            log,
            "worktree.created",
            thread_id=thread_id,
            branch=binding["branch"],
            worktree_path=binding["worktree_path"],
        )
        return binding

    @app.get("/api/threads/{thread_id}/worktree")
    async def get_worktree(thread_id: str) -> dict:
        """The thread's isolation state, or null when it runs shared.

        ``dirty_files`` lists the worktree's uncommitted paths (a merge
        auto-commits them), ``commits_ahead`` counts the branch's commits
        past the base, and ``preview_diff`` is the three-dot diff a merge
        would land. A directory deleted by hand answers 409
        WORKTREE_MISSING - fail-closed, never a silent shared-mode
        fallback."""
        _registered_workspace(thread_id)
        binding = _worktree_store().get(thread_id)
        if binding is None or binding["status"] != WORKTREE_STATUS_ACTIVE:
            return {"worktree": None}
        try:
            state = await asyncio.to_thread(
                worktree_manager.state,
                binding["base_workspace"],
                worktree_path=binding["worktree_path"],
                branch=binding["branch"],
            )
        except WorktreeError as exc:
            raise _worktree_error(exc) from exc
        preview, truncated = _worktree_preview_diff(
            binding["base_workspace"], state["base_branch"], binding["branch"]
        )
        return {
            "worktree": {
                "status": binding["status"],
                "branch": binding["branch"],
                "base_branch": state["base_branch"],
                "base_commit": binding["base_commit"],
                "worktree_path": binding["worktree_path"],
                "base_workspace": binding["base_workspace"],
                "dirty_files": state["dirty_files"],
                "commits_ahead": state["commits_ahead"],
                "preview_diff": preview,
                "preview_truncated": truncated,
            }
        }

    @app.post("/api/threads/{thread_id}/worktree/merge")
    async def merge_worktree(
        thread_id: str, body: WorktreeMergeRequest | None = None
    ) -> dict:
        """Merge the thread's worktree branch into the base workspace.

        Serialized app-wide against discards: both mutate repository
        state. The merge also holds the base workspace's lock - the same
        key run starts and snapshot restores take - so no run of this or
        any other thread can register into the main tree (or a restore
        start rewriting it) between the guards here and the merge's
        writes; a shared run already live in the workspace refuses the
        merge with RUN_ACTIVE. The merge itself is the manager's guarded
        sequence (a dirty main tree refuses, a dirty worktree is
        auto-committed with the committed files disclosed, conflicts are
        detected losslessly and answer 409 with the conflicted paths).
        ``merged`` false with ``reason`` nothing-to-merge still
        terminal-marks the binding: there is nothing left to merge, so
        the thread runs shared."""
        _registered_workspace(thread_id)
        binding = _active_binding(thread_id)
        message = body.message.strip() if body is not None and body.message else None
        async with worktree_lock:
            async with _workspace_lock(_workspace_lock_key(binding["base_workspace"])):
                _run_active(thread_id, "merging its worktree")
                if _workspace_tree_runs(binding["base_workspace"], thread_id):
                    raise HTTPException(
                        status_code=409,
                        detail={
                            "code": "RUN_ACTIVE",
                            "message": "a run is active in this workspace; "
                            "cancel or wait for it before merging a worktree",
                        },
                    )
                try:
                    result = await asyncio.to_thread(
                        worktree_manager.merge,
                        binding["base_workspace"],
                        worktree_path=binding["worktree_path"],
                        branch=binding["branch"],
                        message=message,
                    )
                except WorktreeError as exc:
                    raise _worktree_error(exc) from exc
                _worktree_store().set_status(thread_id, WORKTREE_STATUS_MERGED)
        ev(
            log,
            "worktree.merged",
            thread_id=thread_id,
            branch=binding["branch"],
            merged=result["merged"],
            merge_commit=result.get("merge_commit"),
            changed_files=len(result.get("changed_files", [])),
        )
        return result

    @app.delete("/api/threads/{thread_id}/worktree")
    async def discard_worktree(thread_id: str) -> dict:
        """Discard the thread's worktree: directory and branch both go.

        Every change made inside the worktree is lost - that is what
        discarding means - so this is a human action guarded like the
        merge: idle thread, app-wide serialization, and the base
        workspace's lock so a run start of this thread cannot register
        into the very directory the discard is deleting. A directory
        held by another process answers 409 WORKTREE_BUSY and may be
        retried."""
        _registered_workspace(thread_id)
        binding = _active_binding(thread_id)
        async with worktree_lock:
            async with _workspace_lock(_workspace_lock_key(binding["base_workspace"])):
                _run_active(thread_id, "discarding its worktree")
                try:
                    await asyncio.to_thread(
                        worktree_manager.discard,
                        binding["base_workspace"],
                        worktree_path=binding["worktree_path"],
                        branch=binding["branch"],
                    )
                except WorktreeError as exc:
                    raise _worktree_error(exc) from exc
                _worktree_store().set_status(thread_id, WORKTREE_STATUS_DISCARDED)
        ev(
            log,
            "worktree.discarded",
            thread_id=thread_id,
            branch=binding["branch"],
            worktree_path=binding["worktree_path"],
        )
        return {
            "discarded": True,
            "branch": binding["branch"],
            "worktree_path": binding["worktree_path"],
        }

    def _thread_workspace(thread_id: str) -> str:
        """The workspace a thread's tasks live in: its own when
        registered, the app default otherwise (the start_run rule).

        The result is resolved to an absolute path the way thread
        registration and the task tools resolve theirs, so a default
        workspace given as "." compares equal to the absolute keys tasks
        are stored under."""
        workspace = app.state.workspace
        registry = ThreadRegistry(db)
        try:
            stored = registry.workspace_for(thread_id)
        finally:
            registry.close()
        return str(Path(str(stored) if stored is not None else str(workspace)).expanduser().resolve())

    def _task_in_workspace(task_id: str, workspace: str) -> bool:
        """Whether the task exists and belongs to the workspace.

        A task of another workspace is indistinguishable from an unknown
        id, the same scoping the task tools apply."""
        record = _runner().terminals.snapshot(task_id)
        key = os.path.normcase(str(Path(workspace).expanduser().resolve()))
        return record is not None and record.workspace == key

    def _task_row(record) -> dict:
        """One task record as the API shows it (log tails stay behind)."""
        ended = record.ended_at
        return {
            "task_id": record.task_id,
            "name": record.name,
            "command": record.command,
            "status": record.status,
            "pid": record.pid,
            "exit_code": record.exit_code,
            "started_at": record.started_at,
            "ended_at": ended,
            "duration_s": round((ended if ended is not None else time.time()) - record.started_at, 3),
            "started_by_run": record.started_by_run,
            "started_by_thread": record.started_by_thread,
        }

    @app.get("/api/threads/{thread_id}/tasks")
    async def list_thread_tasks(thread_id: str) -> dict:
        """The background terminal tasks of the thread's workspace.

        Async on purpose: the manager's task table and byte logs are
        mutated only on the serving loop's thread, and a sync endpoint
        would read them from a worker thread mid-mutation. An unregistered
        thread id falls back to the app default workspace - the same
        fallback start_run and the snapshot endpoints apply."""
        try:
            records = _runner().terminals.list_tasks(_thread_workspace(thread_id))
        except ManagerClosedError:
            raise HTTPException(
                status_code=503, detail="server is shutting down; task records are unavailable"
            ) from None
        return {"tasks": [_task_row(record) for record in records]}

    @app.get("/api/threads/{thread_id}/tasks/{task_id}/output")
    async def read_thread_task_output(
        thread_id: str,
        task_id: str,
        stream: str = "combined",
        after: int = 0,
        max_chars: int = MAX_TASK_OUTPUT_CHARS,
    ) -> dict:
        """One task's output increment past a byte cursor.

        Async for the same reason the task listing is: the byte logs are
        loop-thread state, read here on the loop."""
        try:
            in_scope = _task_in_workspace(task_id, _thread_workspace(thread_id))
        except ManagerClosedError:
            raise HTTPException(
                status_code=503, detail="server is shutting down; task output is unavailable"
            ) from None
        if not in_scope:
            raise HTTPException(status_code=404, detail="unknown task")
        try:
            return _runner().terminals.read_output(
                task_id, stream=stream, after=after, max_chars=max_chars
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except ManagerClosedError:
            raise HTTPException(
                status_code=503, detail="server is shutting down; task output is unavailable"
            ) from None
        except TaskUnknownError:
            raise HTTPException(status_code=404, detail="unknown task") from None

    @app.post("/api/threads/{thread_id}/tasks/{task_id}/stop")
    async def stop_thread_task(thread_id: str, task_id: str) -> dict:
        """Stop one running background task of the thread's workspace.

        A human action, not a model tool call: like cancelling a run it
        bypasses the permission gate, but only after the task is proven
        to belong to this thread's workspace.
        """
        try:
            in_scope = _task_in_workspace(task_id, _thread_workspace(thread_id))
        except ManagerClosedError:
            raise HTTPException(
                status_code=409, detail="server is shutting down; try again after restart"
            ) from None
        if not in_scope:
            raise HTTPException(status_code=404, detail="unknown task")
        try:
            return await _runner().terminals.stop(task_id, reason="requested")
        except TaskNotRunningError as exc:
            raise HTTPException(
                status_code=409, detail=f"task is not running (status: {exc.status})"
            ) from None
        except ManagerClosedError:
            raise HTTPException(
                status_code=409, detail="server is shutting down; try again after restart"
            ) from None
        except TaskUnknownError:
            raise HTTPException(status_code=404, detail="unknown task") from None

    def _snapshot_error_status(exc: SnapshotError) -> int:
        """Map a structured snapshot refusal onto its HTTP status."""
        if isinstance(exc, SnapshotUnknownError):
            return 404
        return {
            "PATH_OUTSIDE_WORKSPACE": 400,
            "PROTECTED_PATH": 400,
            "INVALID_ARGUMENT": 400,
            "SNAPSHOT_TRUNCATED": 400,
            "WORKSPACE_MISSING": 400,
            "SNAPSHOTS_UNAVAILABLE": 503,
        }.get(exc.code, 500)

    @app.get("/api/threads/{thread_id}/snapshots")
    def list_thread_snapshots(thread_id: str) -> dict:
        """A thread's snapshots, newest first: run-boundary and
        pre-restore ones alike, the workspace being the unit of
        protection throughout.

        ``restorable`` says whether the snapshot is complete enough to
        roll the whole workspace back to; truncated snapshots can still
        serve single-file restores of paths their manifest lists.
        """
        store = SnapshotStore(db)
        try:
            snapshots = store.list_for_thread(thread_id)
        finally:
            store.close()
        return {"snapshots": snapshots}

    @app.post("/api/threads/{thread_id}/snapshots/{snapshot_id}/restore")
    async def restore_thread_snapshot(
        thread_id: str, snapshot_id: str, body: SnapshotRestoreRequest
    ) -> dict:
        """Roll the workspace back to one snapshot; a human action.

        Not a model tool and not permission-gated - like cancelling a
        run, the POST itself is the human decision - but guarded on all
        sides: the snapshot must belong to this thread's workspace, no
        run may be active anywhere in that workspace, no background task
        of it may still be running, and every listed path must stay
        inside the workspace cage. A pre-restore snapshot is taken first,
        so the rollback itself can be undone by restoring that one.

        The workspace, not the thread, is the guard unit: snapshots of
        any thread sharing this workspace restore through this endpoint,
        and a live run of any of them refuses it. An unregistered thread
        id falls back to the app default workspace - the same fallback
        the task endpoints use. A terminal task orphaned by a previous
        server process does not block the restore even though its process
        may still linger; a file it still holds surfaces as a disclosed
        skip count rather than a refusal.
        """
        workspace_key = _thread_workspace(thread_id)
        guard_store = SnapshotStore(db)
        try:
            record = guard_store.get(snapshot_id)
        finally:
            guard_store.close()
        if record is None:
            raise HTTPException(status_code=404, detail="unknown snapshot")
        if os.path.normcase(str(record["workspace"])) != os.path.normcase(workspace_key):
            raise HTTPException(
                status_code=409,
                detail="snapshot belongs to another workspace",
            )
        paths = body.paths or None
        restore_id = new_restore_id()

        def _restore_in_worker() -> dict:
            # The store is opened and closed on the worker thread itself:
            # a disconnect or shutdown closing it from the loop thread
            # mid-restore would lose the audit row while the files have
            # already changed.
            store = SnapshotStore(db)
            try:
                return store.restore(
                    snapshot_id,
                    thread_id=thread_id,
                    paths=paths,
                    restore_id=restore_id,
                )
            finally:
                store.close()

        # The lock spans the guards and the whole write phase, so a run
        # cannot register (and start writing) between the guard check and
        # the restore's own writes, and two restores of one workspace
        # cannot interleave.
        async with _workspace_lock(os.path.normcase(workspace_key)):
            # Any live run in the workspace - not just this thread's -
            # races the restore's writes; refuse until it ends.
            registry = ThreadRegistry(db)
            try:
                # Start with the runner's actual live set, not the registry's
                # known threads. A lazily registered thread is already active
                # before its first driver step writes the registry row; under
                # the shared start path its workspace is the app default.
                for candidate in _runner().active_runs().values():
                    candidate_workspace = (
                        registry.workspace_for(candidate) or app.state.workspace
                    )
                    if os.path.normcase(candidate_workspace) == os.path.normcase(
                        workspace_key
                    ):
                        raise HTTPException(
                            status_code=409,
                            detail="a run is active in this workspace; cancel it first",
                        )
            finally:
                registry.close()
            try:
                live_tasks = _runner().terminals.list_tasks(workspace_key)
            except ManagerClosedError:
                raise HTTPException(
                    status_code=503,
                    detail="server is shutting down; try again after restart",
                ) from None
            if any(task.status == TASK_STATUS_RUNNING for task in live_tasks):
                raise HTTPException(
                    status_code=409,
                    detail="a background task is still running in this workspace; stop it first",
                )
            try:
                # The restore is blocking file I/O over a whole tree: off
                # the loop thread, like every other heavy store operation.
                result = await asyncio.to_thread(_restore_in_worker)
            except SnapshotError as exc:
                raise HTTPException(
                    status_code=_snapshot_error_status(exc), detail=exc.message
                ) from None
        ev(
            log,
            "snapshot.restored",
            restore_id=result["restore_id"],
            snapshot_id=snapshot_id,
            thread_id=thread_id,
            restored=result["restored"],
            deleted=result["deleted"],
            paths=paths,
        )
        return {
            "restore_id": result["restore_id"],
            "pre_restore_snapshot_id": result["pre_restore_snapshot_id"],
            "restored_files": result["restored"],
            "deleted_files": result["deleted"],
            "skipped_files": result["skipped"],
        }

    @app.get("/api/runs/{run_id}/events")
    async def run_events(run_id: str, after: int = 0) -> Any:
        """One run's events as SSE: the persisted tail, then the live tail."""
        if await asyncio.to_thread(_runner().run_row, run_id) is None:
            raise HTTPException(status_code=404, detail="unknown run")

        async def stream() -> AsyncIterator[dict[str, Any]]:
            runner = _runner()
            last = after
            # Subscribe before replaying so nothing persisted in between
            # is lost; the seq guard skips what both paths delivered.
            queue = runner.subscribe(run_id)
            try:
                replayed = await asyncio.to_thread(runner.replay_run, run_id, after=last)
                for event in replayed:
                    last = event["seq"]
                    yield {"event": event["type"], "data": json.dumps(event, ensure_ascii=False)}
                row = await asyncio.to_thread(runner.run_row, run_id)
                if row is not None and row["status"] in _TERMINAL_STATUSES:
                    replayed = await asyncio.to_thread(runner.replay_run, run_id, after=last)
                    for event in replayed:
                        last = event["seq"]
                        yield {"event": event["type"], "data": json.dumps(event, ensure_ascii=False)}
                    return
                while True:
                    item = await queue.get()
                    if item is None:
                        return
                    if item.get("run_id") == "":
                        # Thread-level facts (queue and steering rows)
                        # never appear in this run's replay, so they must
                        # not ride its live tail either - a reconnection
                        # would silently lose whatever arrived in the
                        # window. Skipping them leaves the thread-scoped
                        # seq gap for the client to backfill from the
                        # thread events endpoint, the one stream that
                        # carries them on both paths.
                        continue
                    if item.get("seq", 0) > last:
                        last = item["seq"]
                        yield {"event": item["type"], "data": json.dumps(item, ensure_ascii=False)}
            finally:
                runner.unsubscribe(run_id, queue)

        return EventSourceResponse(stream(), ping=15)

    @app.post("/api/runs/{run_id}/approval")
    async def submit_approval(run_id: str, body: ApprovalCreate) -> dict:
        """Answer a run that is waiting on an approval batch."""
        if await asyncio.to_thread(_runner().run_row, run_id) is None:
            raise HTTPException(status_code=404, detail="unknown run")
        accepted = await _runner().submit_approval(run_id, body.decisions)
        if not accepted:
            raise HTTPException(status_code=409, detail="run is not waiting for approval")
        return {"accepted": True}

    @app.post("/api/runs/{run_id}/cancel")
    async def cancel_run(run_id: str, body: CancelRequest) -> dict:
        """Cancel a running run; its thread keeps the last superstep."""
        if await asyncio.to_thread(_runner().run_row, run_id) is None:
            raise HTTPException(status_code=404, detail="unknown run")
        cancelled = await _runner().cancel(run_id, body.reason)
        if not cancelled:
            raise HTTPException(status_code=409, detail="run is not running")
        return {"cancelled": True}

    @app.post("/api/runs/{run_id}/steer")
    async def steer_run(run_id: str, body: SteerCreate) -> dict:
        """Steer one live run: the text joins its next model turn.

        The row lands in the thread queue targeting the run and surfaces
        as a thread-level steer.queued event; a run that is not currently
        driven by this process (finished, orphaned, unknown-but-recorded)
        answers 409, an id unknown to the run store answers 404, and
        blank text is a usage error.
        """
        if await asyncio.to_thread(_runner().run_row, run_id) is None:
            raise HTTPException(status_code=404, detail="unknown run")
        try:
            row = await _runner().steer(run_id, body.text)
        except SteerTargetNotActiveError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"item": row}

    # Mounted after every API route: a mount swallows all unmatched paths,
    # so /api/* must already be registered. html=True serves index.html
    # at "/"; a client-side router with deep links would need a catch-all
    # FileResponse fallback instead.
    dist = Path(static_dist) if static_dist is not None else None
    if dist is not None and (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="frontend")

    return app


def _default_dist_dir() -> Path | None:
    """The built frontend: the wheel-bundled copy first, then the checkout.

    A wheel install carries the assets inside the package (hatchling
    remaps frontend/dist to alkaid/_frontend); a source checkout keeps
    them next to the repository. Either way a missing build degrades to
    API-only instead of a broken mount.
    """
    bundled = Path(__file__).resolve().parent.parent / "_frontend"
    if (bundled / "index.html").is_file():
        return bundled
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
