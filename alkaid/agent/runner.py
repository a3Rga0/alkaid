"""Driving runs: one asyncio task per run, its stream turned into events.

The runner owns the durable machinery a run needs (checkpointer, journal,
registry, event store), decides what a process feeds the thread first (a
pending approval to answer, an unfinished run to replay, or the task
itself), and consumes the graph's v2 multi-mode stream once, converting
every part into the run event protocol while rendering the same trace
lines the CLI has always shown.

Tool facts are reported once, from the tools-mode lifecycle parts: the
same ToolMessage reaches the stream up to three times (a messages part
from the executor, the tool-finished event, and the executor's update),
so the converter skips ToolMessage chunks and leaves update-payload
ToolMessages to the trace renderer.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
from contextlib import AsyncExitStack, suppress
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from alkaid.agent.events import (
    RUN_CANCELLED,
    RUN_STATUS_REFUSED,
    RUN_STATUS_AWAITING_APPROVAL,
    RUN_STATUS_CANCELLED,
    RUN_STATUS_COMPLETED,
    RUN_STATUS_FAILED,
    SUBAGENT_COMPLETED,
    SUBAGENT_PROGRESS,
    TASK_EXITED,
    TASK_STOPPED,
    EventStore,
    FileChanged,
    MessageDelta,
    ModelSwitched,
    RunCancelled,
    RunCompleted,
    RunEvent,
    RunFailed,
    RunStarted,
    SnapshotCreated,
    SteerDelivered,
    SteerQueued,
    SubagentCompleted,
    SubagentProgress,
    TaskExited,
    TaskStarted,
    TaskStopped,
    TodoUpdated,
    ToolOutput,
    ToolProposed,
    ToolStarted,
    jsonable,
)
from alkaid.agent.context import (
    DEFAULT_CONTEXT_TARGET_TOKENS,
    DEFAULT_CONTEXT_THRESHOLD_TOKENS,
    context_budget,
    usage_calibration_ratio,
)
from alkaid.agent.graph import (
    DEFAULT_MAX_TOOL_ROUNDS,
    MAX_STEER_ROUNDS,
    RECURSION_LIMIT,
    STEER_MESSAGE_PREFIX,
    build_agent,
)
from alkaid.agent.memory import load_memory_snapshot
from alkaid.agent.model import build_chat_model, classify_model_error
from alkaid.agent.prompts import memory_block
from alkaid.agent.subagent import make_task_tool
from alkaid.agent.todo import TODO_TOOL_NAME
from alkaid.agent.trace import content_text, trace_lines
from alkaid.agent.usage import merge_usage
from alkaid.config import ModelLimits, get_settings
from alkaid.permissions.policy import PermissionMode, PermissionPolicy
from alkaid.runlog import ev
from alkaid.runtime.storage import (
    QUEUE_KIND_STEER,
    TASK_STATUS_EXITED,
    TASK_STATUS_STOPPED,
    SqliteIntentLedger,
    TaskQueueStore,
    TerminalTaskRecord,
    TerminalTaskStore,
    ThreadRegistry,
    open_checkpointer,
    open_store,
    read_app_setting,
)
from alkaid.runtime.snapshots import SnapshotStore
from alkaid.runtime.tasks import TerminalTaskManager
from alkaid.tools.file_edit import FILE_EDIT_TOOL_NAMES
from alkaid.tools.lsp import LSP_EDIT_TOOL_NAMES

FILE_CHANGE_TOOL_NAMES = FILE_EDIT_TOOL_NAMES | LSP_EDIT_TOOL_NAMES
"""Tools whose result envelope reports changed files: the edit tools by
their path field, the language-server rename by its changed_files list.
Both surface as file.changed events; a rename names every file it
rewrote."""

log = logging.getLogger("alkaid.runner")

ApprovalPrompt = Callable[[list[dict]], list[dict]]
"""Answers one interrupted approval batch with one decision per call."""


def _log_settle_failure(task: asyncio.Task) -> None:
    """Report a shielded steering settlement a cancellation detached from.

    The teardown's settle runs on a worker thread behind a shield so a
    second cancel cannot skip the bookkeeping after it; this callback is
    how a write that fails after its waiter walked away still leaves a
    trace instead of an unretrieved-exception warning.
    """
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        ev(log, "steer.settle_failed", error=f"{type(exc).__name__}: {exc}")

_TERMINAL_RUN_STATUSES = frozenset(
    {RUN_STATUS_COMPLETED, RUN_STATUS_FAILED, RUN_STATUS_CANCELLED, RUN_STATUS_REFUSED}
)
"""Row statuses after which cancel bookkeeping must not rewrite history."""

STEER_RECURSION_HEADROOM = MAX_STEER_ROUNDS * 4 * DEFAULT_MAX_TOOL_ROUNDS
"""Extra supersteps a durable run's recursion budget carries for steering.

Every delivered steer re-arms the tool-round budget, so a steered run may
legitimately consume up to the steer ceiling's worth of extra rounds
(within a single stream call - the library's per-call budget is what the
graceful budget and steer-cap stops must outrun). Without this headroom
a late steer followed by a fully used budget ends the run with
GraphRecursionError instead of the graceful report; with it, the backstop
still exists for loops none of the designed stops catch, far below the
library default. Non-durable runs cannot be steered and keep the bare
base so their fail-fast behavior is unchanged."""


def _merge_usage(total: dict | None, meta: dict) -> dict:
    """Fold one model turn's ``usage_metadata`` into a run-scoped total.

    Thin alias of :func:`alkaid.agent.usage.merge_usage`, which the
    subagent task tool shares: both accumulate run-scoped totals the same
    way, and neither should import the other to get it.
    """
    return merge_usage(total, meta)


def _usage_delta(seen: dict, cumulative: dict) -> dict:
    """Field-wise growth of a cumulative usage report since ``seen``.

    Subagent progress and completion payloads both carry cumulative
    figures, so folding them raw would count every round many times over;
    this turns one report into the part not yet folded. Numeric fields
    subtract (clamped at zero - cumulative totals only grow), nested
    detail dicts recurse, and non-numeric fields count only the first
    time they appear.
    """
    delta: dict = {}
    for key, value in cumulative.items():
        if isinstance(value, dict):
            prior = seen.get(key)
            growth = _usage_delta(prior if isinstance(prior, dict) else {}, value)
            if growth:
                delta[key] = growth
        elif isinstance(value, (int, float)):
            prior = seen.get(key)
            growth = value - (prior if isinstance(prior, (int, float)) else 0)
            if growth > 0:
                delta[key] = growth
        elif key not in seen:
            delta[key] = value
    return delta


class WorkspaceMismatchError(ValueError):
    """A thread was resumed inside a workspace other than its own.

    Subclasses ValueError so callers that only care about "the run was
    refused" can keep catching that, while the API boundary can single
    this refusal out as a usage error instead of a run failure.
    """


class ThreadBusyError(RuntimeError):
    """A start was refused because the thread already has a live run.

    One thread runs one run at a time: two concurrent drives would write
    the same checkpoint thread with no defined ordering. Queuing and
    steering both build on this invariant. Callers surface it as a
    "wait or cancel" usage error (the API answers 409).
    """


def _runtime_cost_usd(model: BaseChatModel | None) -> float | None:
    """Cost of everything a fallback-wrappered model streamed, if priceable."""
    cost_fn = getattr(model, "runtime_cost_usd", None)
    if cost_fn is None:
        return None
    return cost_fn()


class SteerTargetNotActiveError(RuntimeError):
    """A steer arrived for a run this process is not currently driving.

    Delivered steering needs a live drain loop, so anything else - an
    unknown id, a finished run, a row orphaned by a restart - is a
    "not active" usage error (the API answers 409, reserving 404 for ids
    unknown to the run record store).
    """


class RunSteerInbox:
    """One run's view over the thread queue; the graph's drain surface.

    Implements the SteerInbox protocol of :mod:`alkaid.agent.graph`. Every
    model turn asks :meth:`pending`: rows of this run still pending get
    delivered (a node retry re-delivers its item, because the attempt
    being retried never committed - the stable message id keeps the state
    a single copy), rows whose message already sits in the state are
    settled as consumed and never returned again. The delivery ceiling
    withholds excess rows and flags ``exhausted`` so the model node can
    stop the run gracefully instead of spinning on fresh steering.

    Both queue touches run off the loop thread: the drain happens inside
    the model node, right at the superstep boundary where checkpoint
    saves are most frequent, and a synchronous write there would park
    the serving loop behind whatever page the checkpointer's worker is
    writing.
    """

    def __init__(
        self,
        store: TaskQueueStore,
        thread_id: str,
        run_id: str,
        cap: int = MAX_STEER_ROUNDS,
    ) -> None:
        self._store = store
        self._thread_id = thread_id
        self._run_id = run_id
        self._cap = cap
        self._delivered: set[str] = set()
        self.exhausted = False

    @property
    def delivered_count(self) -> int:
        """Distinct items delivered so far this run."""
        return len(self._delivered)

    @property
    def delivered_ids(self) -> frozenset[str]:
        """Every item id this run handed to a model turn, committed or not.

        The run-end settlement treats these as delivered even when the
        final state no longer vouches for the message (a compaction that
        predates anchoring, or a crash between the drain and its
        checkpoint): the model already saw the text, so re-running it as
        a fresh queued task would duplicate work, while leaving the row
        pending would re-inject it on the next turn of this run."""
        return frozenset(self._delivered)

    async def pending(self, known_ids: set[str]) -> list[dict]:
        """The items this turn should inject, settling the delivered ones."""
        rows = await asyncio.to_thread(
            self._store.pending_steers, self._thread_id, self._run_id
        )
        settled = [
            row["item_id"]
            for row in rows
            if f"{STEER_MESSAGE_PREFIX}{row['item_id']}" in known_ids
        ]
        if settled:
            await asyncio.to_thread(
                self._store.mark_consumed, self._thread_id, settled
            )
        waiting = [
            row
            for row in rows
            if f"{STEER_MESSAGE_PREFIX}{row['item_id']}" not in known_ids
        ]
        room = max(0, self._cap - len(self._delivered))
        take = waiting[:room]
        self._delivered.update(row["item_id"] for row in take)
        self.exhausted = bool(waiting) and not take
        return take


@dataclass
class RunHandle:
    """What a started run is known by."""

    run_id: str
    thread_id: str
    task: asyncio.Task = field(repr=False)

    def done(self) -> bool:
        """Whether the driving task has finished."""
        return self.task.done()


class RunRunner:
    """Starts runs, streams their events, and keeps them answerable.

    One instance is meant to live as long as its database: the CLI makes
    one per invocation, the server keeps one for the process. Live
    subscribers get every event the store persists, in order; replay
    readers get the persisted tail from any cursor.
    """

    def __init__(self, db_path: str | Path | None) -> None:
        self._db_path = db_path
        self._store = EventStore(db_path) if db_path is not None else None
        self._memory_seq: dict[str, int] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._thread_runs: dict[str, str] = {}
        self._outcomes: dict[str, dict] = {}
        self._subscribers: dict[str, list[asyncio.Queue]] = {}
        self._approval_events: dict[str, asyncio.Event] = {}
        self._approval_decisions: dict[str, list[dict]] = {}
        self._usage_totals: dict[str, dict] = {}
        # Per subagent, the cumulative usage report already folded into
        # the run's totals: progress and completion payloads both carry
        # cumulative figures, and this high-water mark is what keeps each
        # round's spend counted exactly once.
        self._subagent_usage_seen: dict[str, dict[str, dict]] = {}
        # The model object each live run was built with: the cancel
        # bookkeeping reads a wrapper's cost surface after the driving
        # task has already ended, when no other handle exists.
        self._run_models: dict[str, BaseChatModel] = {}
        # Models of just-finished runs, held briefly: a cancellation the
        # library absorbs into its superstep drain never reaches the
        # driver's own handler, so the caller-side recorder runs after
        # the task ended - and needs the model's name, cost, and any
        # undrained switch records that teardown left behind. Bounded:
        # the recorder pops its entry, and older ones evict.
        self._finished_models: dict[str, BaseChatModel] = {}
        # Latest model-reported input tokens per live run: the actual side
        # of the context-estimate calibration. Overwritten per model turn
        # (a turn's final chunk carries its full usage), so the value is
        # always the most recent measurement of what the model saw.
        self._context_inputs: dict[str, int] = {}
        # One terminal task manager per process, sharing the runner's
        # database file through its own single-writer connection. Its
        # exit callback is the bridge that turns a finished background
        # process into a persisted task event, often long after the run
        # that spawned it has ended - which is why the emit goes through
        # the store (replay readers) and not only the live subscribers.
        self._terminals = TerminalTaskManager(
            TerminalTaskStore(db_path) if db_path is not None else None
        )
        self._terminals.on_exit(self._on_task_exit)
        self._task_origins: dict[str, tuple[str, str]] = {}
        self._pending_task_exits: dict[str, TerminalTaskRecord] = {}
        # The durable thread queue carrying steering (and, later, queued
        # tasks): one more single-writer connection on the shared database.
        # Memory mode has none - steering and queuing are durable-only,
        # like every other persisted structure there.
        self._queue_store = TaskQueueStore(db_path) if db_path is not None else None
        # The memory TTL applies to runs started from now on; read here
        # (once, before any run can race it) rather than per run - the
        # settings endpoint pushes later changes through set_memory_ttl_days.
        self._memory_ttl_days: int | None = (
            _stored_memory_ttl_days(db_path) if db_path is not None else None
        )

    @property
    def terminals(self) -> TerminalTaskManager:
        """The process-wide background terminal task manager."""
        return self._terminals

    @property
    def queue_store(self) -> TaskQueueStore | None:
        """The durable thread queue steering (and queued tasks) live in."""
        return self._queue_store

    def set_memory_ttl_days(self, days: int | None) -> None:
        """Update the memory TTL for runs started after this call.

        The settings endpoint calls this after persisting the change, so
        a new value reaches the next run without a restart.
        """
        self._memory_ttl_days = days if isinstance(days, int) and days > 0 else None

    async def aclose(self) -> None:
        """Stop every background task, cancel every live run, close up.

        Terminal tasks close first so their stop events (the exit bridge
        reports each one as task.stopped with the shutdown reason) are
        persisted while the event store is still open; runs cancelled
        here get the same terminal bookkeeping an explicit cancel
        produces, so shutdown never leaves a run recorded as running
        forever.
        """
        try:
            await self._terminals.aclose()
        except Exception as exc:  # noqa: BLE001 - shutdown must go on
            ev(log, "runner.terminals_close_failed", error=f"{type(exc).__name__}: {exc}")
        live = {
            run_id: task
            for run_id, task in list(self._tasks.items())
            if not task.done()
        }
        for task in live.values():
            task.cancel()
        for task in live.values():
            with suppress(BaseException):
                await task
        for run_id, thread_id in list(self._thread_runs.items()):
            with suppress(Exception):
                await self._record_cancelled(run_id, thread_id, "runner closed")
        if self._store is not None:
            with suppress(Exception):
                self._store.close()
        if self._queue_store is not None:
            with suppress(Exception):
                self._queue_store.close()

    # -- lifecycle ---------------------------------------------------------

    async def start_run(
        self,
        task: str,
        *,
        thread_id: str | None = None,
        model: BaseChatModel | None = None,
        policy: PermissionPolicy | None = None,
        permission_mode: PermissionMode = "default",
        approval_prompt: ApprovalPrompt | None = None,
        approval_wait: bool = False,
        workspace: str | None = None,
        base_workspace: str | None = None,
        recursion_limit: int = RECURSION_LIMIT,
        model_limits: ModelLimits | None = None,
        budget: dict | None = None,
        echo: Callable[[str], None] | None = None,
    ) -> RunHandle:
        """Start one run as its own asyncio task and return its handle.

        ``approval_prompt`` answers interrupt batches in-process (the
        terminal flow); ``approval_wait`` parks the run on
        :meth:`submit_approval` instead (the server flow). Neither means
        approval-needing calls are refused on replay, per the permission
        policy in force. ``model_limits`` carries the resolved context
        limits (profile or environment); None falls back to the
        environment settings. ``budget`` is the effective spend ceiling
        (``max_total_tokens``/``max_cost_usd``, either optional): the
        runner adds the thread's prior spend and its own live usage
        before the graph's soft stop fires. None means no budget.
        ``base_workspace`` keys an isolated run (``workspace`` pointing
        at a git worktree) back to the workspace the thread belongs to:
        the registry guard, the thread registration, the project-memory
        snapshot, and the run snapshot all use it while the tools run
        rooted at ``workspace``. None keeps every key on ``workspace``
        itself, exactly as before the parameter existed.
        """
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1_000_000:06d}"
        tid = thread_id or f"run-{stamp}"
        run_id = f"{tid}@{stamp}"
        # The busy check is atomic: nothing between here and the task
        # creation yields to the loop, so a second start on the same
        # thread can never slip past it. A finished task whose done
        # callback has not run yet does not count - its run is over and
        # the thread is free even though the mapping lingers.
        for other_run, other_tid in self._thread_runs.items():
            if other_tid != tid:
                continue
            other_task = self._tasks.get(other_run)
            if other_task is None or not other_task.done():
                raise ThreadBusyError(
                    f"thread {tid!r} already has an active run ({other_run}); "
                    "wait for it to finish or cancel it before starting another"
                )
        if self._store is not None:
            self._store.create_run(run_id, tid, task)
        # An injected model registers synchronously with the task: a
        # cancellation that lands before the driver's first step must
        # still find the model's name and cost surface for its terminal
        # record. Models the driver builds itself (the settings fallback)
        # register inside the drive.
        if model is not None:
            self._run_models[run_id] = model
        driver = asyncio.create_task(
            self._drive(
                run_id,
                tid,
                task,
                model=model,
                policy=policy,
                permission_mode=permission_mode,
                approval_prompt=approval_prompt,
                approval_wait=approval_wait,
                workspace=workspace,
                base_workspace=base_workspace,
                recursion_limit=recursion_limit,
                model_limits=model_limits,
                budget=budget,
                echo=echo,
            ),
            name=f"alkaid-run-{run_id}",
        )
        self._tasks[run_id] = driver
        self._thread_runs[run_id] = tid
        driver.add_done_callback(lambda _: self._retire_run(run_id))
        return RunHandle(run_id=run_id, thread_id=tid, task=driver)

    def _retire_run(self, run_id: str) -> None:
        """Drop a finished driver's mappings; retain the model briefly.

        The model moves to the bounded finished set instead of being
        dropped outright: late terminal bookkeeping (a cancellation the
        library absorbed before the driver's own handler) reads the
        model's name, cost, and undrained switch records through
        :meth:`_model_of` once the task has fully ended.
        """
        self._tasks.pop(run_id, None)
        self._thread_runs.pop(run_id, None)
        model = self._run_models.pop(run_id, None)
        if model is not None:
            self._finished_models[run_id] = model
            while len(self._finished_models) > 16:
                self._finished_models.pop(next(iter(self._finished_models)), None)

    def _model_of(self, run_id: str) -> BaseChatModel | None:
        """The run's model, live or just-finished (None once retired)."""
        return self._run_models.get(run_id) or self._finished_models.get(run_id)

    async def wait(self, run_id: str) -> dict:
        """Await a run's completion and return its outcome record.

        Raises whatever the run raised (after its failure was recorded),
        so callers keep the exception semantics of a direct call.
        """
        task = self._tasks.get(run_id)
        if task is None:
            outcome = self._outcomes.get(run_id)
            if outcome is None:
                raise KeyError(f"unknown run {run_id!r}")
            return outcome
        await asyncio.wait([task])
        if not task.cancelled():
            _ = task.exception()  # retrieve: a raised run must not warn
        outcome = self._outcomes[run_id]
        exception = outcome.get("exception")
        if exception is not None:
            raise exception
        return outcome

    def outcome(self, run_id: str) -> dict | None:
        """A finished run's outcome record, or None while it runs."""
        return self._outcomes.get(run_id)

    def _set_outcome(self, run_id: str, outcome: dict) -> None:
        """Record one run's terminal outcome, keeping the history bounded.

        A long-lived runner cannot keep every run's full message list in
        memory: past the cap the oldest outcome goes, and readers fall
        back to the durable run record.
        """
        self._outcomes[run_id] = outcome
        while len(self._outcomes) > 256:
            oldest = next(iter(self._outcomes))
            self._outcomes.pop(oldest, None)

    def active_runs(self, thread_id: str | None = None) -> dict[str, str]:
        """Live runs as {run_id: thread_id}, optionally one thread's."""
        return {
            run_id: tid
            for run_id, tid in self._thread_runs.items()
            if thread_id is None or tid == thread_id
        }

    async def cancel(self, run_id: str, reason: str = "cancelled by user") -> bool:
        """Cancel a running run; returns whether a run was cancelled.

        The driving task sees ``CancelledError`` at its next await and the
        thread keeps its last complete superstep - a checkpoint save
        already in flight is allowed to land, which the journal's replay
        triage keeps safe. The library may absorb the cancellation into
        its superstep drain before the driver's own handler runs, so the
        terminal record is written here too when the driver never got
        to. A run that still completed on its own stays completed: the
        record follows what the driver actually did, not what was asked.
        """
        task = self._tasks.get(run_id)
        if task is None or task.done():
            return False
        # captured before the cancel: the done-callback drops the mapping
        # the moment the task ends
        thread_id = self._thread_runs.get(run_id, "")
        task.cancel()
        with suppress(asyncio.CancelledError):
            await asyncio.wait([task])
        if task.done() and not task.cancelled():
            _ = task.exception()  # retrieve: cancel reports via the outcome
        try:
            # The task has fully ended here, so its teardown released
            # whatever write lock the drain held; the ladder only covers
            # stragglers.
            await self._record_cancelled(
                run_id, thread_id, reason, backoff=(0.5, 1.0, 2.0, 3.0)
            )
        except Exception as exc:
            # The fallback recorder must never fail the cancel itself.
            # A row that still stays non-terminal is healed by the
            # startup reap or a fresh run in the thread - better a
            # healable row than a 500 that leaves the caller thinking
            # the cancel never happened.
            ev(
                log,
                "run.cancel_record_failed",
                run_id=run_id,
                thread_id=thread_id,
                error=f"{type(exc).__name__}: {exc}",
            )
        return True

    async def _record_cancelled(
        self,
        run_id: str,
        thread_id: str,
        reason: str,
        *,
        backoff: tuple[float, ...] = (),
    ) -> None:
        """Terminal-cancel bookkeeping: idempotent, row-driven, retried.

        The database row is the authority, not in-memory state: either
        half of the bookkeeping (event or row status) can have failed on
        a locked database while the other landed, so each piece is
        checked against the store and only the missing pieces are
        written. An existing outcome (completed, failed, ...) is never
        overwritten.

        Retries need care about WHO is waiting: a cancelled task's own
        handler must not retry (``backoff`` empty) - the write lock it
        would wait on is held by the checkpointer drain that only
        releases when this very handler returns and the teardown finally
        runs. The caller-side fallback runs after the task fully ended,
        so it gets the full ladder.
        """
        last_error: Exception | None = None
        for delay in (0.0, *backoff):
            if delay:
                await asyncio.sleep(delay)
            try:
                recorded = (
                    self._store.events_for_run(run_id) if self._store is not None else []
                )
                if thread_id and not any(e["type"] == RUN_CANCELLED for e in recorded):
                    # Fallback switches recorded before the cancellation
                    # still belong on this run's timeline: drain them
                    # first so the switch card precedes the terminal event.
                    # Works through the finished-model retention too - the
                    # library may absorb the cancellation before the
                    # driver's own handler ever runs.
                    model = self._model_of(run_id)
                    self._drain_model_switches(run_id, thread_id)
                    self._emit(
                        run_id,
                        thread_id,
                        RunCancelled(
                            run_id=run_id,
                            thread_id=thread_id,
                            reason=reason,
                            usage=jsonable(self._usage_totals.get(run_id)),
                            cost_usd=_runtime_cost_usd(model),
                            model=getattr(model, "model_name", None),
                        ),
                    )
                row = self.run_row(run_id) if self._store is not None else None
                row_terminal = row is not None and row["status"] in _TERMINAL_RUN_STATUSES
                if not row_terminal:
                    self._status(run_id, RUN_STATUS_CANCELLED)
                self._finished_models.pop(run_id, None)
            except sqlite3.OperationalError as exc:
                last_error = exc
            else:
                # A recovered attempt is a success, even when an earlier
                # attempt saw a transient lock. Only exhausting the whole
                # ladder may report the final error to the caller.
                break
        else:
            if last_error is not None:
                raise last_error
        if self._outcomes.get(run_id) is None:
            self._set_outcome(
                run_id,
                {
                    "run_id": run_id,
                    "thread_id": thread_id,
                    "cancelled": True,
                    "messages": [],
                    "trace": [],
                    "duration_s": 0.0,
                    "exception": asyncio.CancelledError(),
                },
            )

    def is_active(self, run_id: str) -> bool:
        """Whether this process's executor currently drives the run.

        The durable row alone cannot say so: a run orphaned by a server
        restart keeps its ``running`` status forever because nothing owns
        it anymore. This is the live-ownership signal clients pair with
        the row status to tell a long task from a dead one.
        """
        return run_id in self._tasks

    def reap_orphans(self) -> int:
        """Mark every non-terminal run row cancelled; return the count.

        Called at server startup, where by construction no run is being
        driven: anything still marked running or awaiting approval was
        orphaned by the previous process. The thread's checkpoints are
        untouched, so the documented recovery path (send a new message;
        the pending approval or unfinished work replays) still works.
        """
        if self._store is None:
            return 0
        reaped = self._store.reap_orphaned_runs()
        if reaped:
            ev(log, "run.reaped_orphans", count=reaped)
        return reaped

    # -- events ------------------------------------------------------------

    def subscribe(self, run_id: str) -> asyncio.Queue:
        """A queue receiving this run's events as they are persisted.

        Bounded, dropping oldest under pressure: a stalled live consumer
        loses its head, which reconnect replay from the store restores.
        """
        queue: asyncio.Queue = asyncio.Queue(maxsize=1024)
        self._subscribers.setdefault(run_id, []).append(queue)
        return queue

    def unsubscribe(self, run_id: str, queue: asyncio.Queue) -> None:
        """Stop one queue from receiving this run's events."""
        queues = self._subscribers.get(run_id, [])
        if queue in queues:
            queues.remove(queue)
        if not queues:
            self._subscribers.pop(run_id, None)

    def replay_thread(self, thread_id: str, after: int = 0) -> list[dict]:
        """A thread's persisted events past a cursor, in sequence order."""
        if self._store is None:
            return []
        return self._store.events_for_thread(thread_id, after)

    def runs_for_thread(self, thread_id: str) -> list[dict]:
        """Every recorded run of one thread, oldest first (empty without a store)."""
        if self._store is None:
            return []
        return [dict(row) for row in self._store.runs_for_thread(thread_id)]

    def replay_run(self, run_id: str, after: int = 0) -> list[dict]:
        """One run's persisted events past a cursor, in sequence order."""
        if self._store is None:
            return []
        return self._store.events_for_run(run_id, after)

    def run_row(self, run_id: str):
        """The recorded run row, or None (durable runners only)."""
        if self._store is None:
            return None
        return self._store.run_row(run_id)

    # -- approval ----------------------------------------------------------

    async def submit_approval(self, run_id: str, decisions: list[dict]) -> bool:
        """Answer a run that is waiting on an approval batch.

        Returns whether a waiter took the decisions; the run resumes on
        its next superstep with them.
        """
        if run_id not in self._approval_events:
            return False
        self._approval_decisions[run_id] = decisions
        self._approval_events[run_id].set()
        return True

    # -- steering ----------------------------------------------------------

    async def steer(self, run_id: str, text: str) -> dict:
        """Queue one mid-run course correction for a live run.

        The row lands in the thread queue targeting the run and surfaces
        as a thread-level ``steer.queued`` event; the run's next model
        turn drains it into the conversation, and a run parked on
        approval drains on its resume. Returns the queued row.

        The liveness check runs on the loop and the insert runs off it
        (``asyncio.to_thread``): a synchronous insert here would park the
        serving loop behind whatever page the checkpointer's worker is
        writing, the exact stall the queue's writers are offloaded to
        avoid. The offload opens a window where the run ends between the
        check and the insert - a row that slips through it targets a run
        that can no longer drain it and the next stale-steer sweep (a
        dispatch pass or the startup scan) flips it back into a plain
        queued task, the same healing a locked-database failure already
        relied on, so steered input is never silently lost. Raises
        :class:`SteerTargetNotActiveError` unless this process is driving
        the run right now, ValueError on blank text, and RuntimeError in
        memory mode, where nothing durable exists to carry the row.
        """
        if not text.strip():
            raise ValueError("steer text must not be blank")
        if self._queue_store is None:
            raise RuntimeError(
                "steering requires a durable runner: without a database "
                "there is no queue to carry the row"
            )
        driver = self._tasks.get(run_id)
        if driver is None or driver.done():
            raise SteerTargetNotActiveError(
                f"run {run_id!r} is not active; steering targets a live run"
            )
        tid = self._thread_runs.get(run_id)
        if tid is None:
            raise SteerTargetNotActiveError(
                f"run {run_id!r} has no thread mapping; steering targets a live run"
            )
        row = await asyncio.to_thread(
            self._queue_store.enqueue,
            tid,
            text,
            kind=QUEUE_KIND_STEER,
            target_run_id=run_id,
        )
        self.emit_thread(
            tid,
            SteerQueued(
                thread_id=tid,
                item_id=row["item_id"],
                target_run_id=run_id,
                task=text,
            ),
        )
        return row

    # -- internals ---------------------------------------------------------

    def _emit(self, run_id: str, thread_id: str, event: RunEvent) -> RunEvent:
        """Persist one event (durable runners) and fan it out live."""
        if self._store is not None:
            self._store.append(event)
        else:
            self._memory_seq[thread_id] = self._memory_seq.get(thread_id, 0) + 1
            event.seq = self._memory_seq[thread_id]
        payload = event.model_dump()
        queues = list(self._subscribers.get(run_id, []))
        if payload["type"] in (TASK_EXITED, TASK_STOPPED):
            # A background task can outlive its spawning run: its terminal
            # event lands under the spawning run_id but must also reach the
            # thread's CURRENT live subscribers, whose stream would filter
            # it out by run_id. Replays and the client's thread-scoped seq
            # deduplication make the double delivery harmless.
            for other_run, other_tid in self._thread_runs.items():
                if other_tid == thread_id and other_run != run_id:
                    queues.extend(self._subscribers.get(other_run, []))
        self._fanout(queues, payload)
        return event

    def emit_thread(self, thread_id: str, event: RunEvent) -> RunEvent:
        """Persist one thread-level event and fan it out live.

        Thread-level events (queue and steering facts that belong to the
        conversation, not to one run) carry an empty ``run_id`` in their
        envelope; persistence still runs through the same store so the
        thread's seq stays gapless, and live delivery rides every run of
        the thread that currently has subscribers - an idle thread's
        readers catch up through replay or polling, the same deal
        outlived background-task events get.
        """
        if self._store is not None:
            self._store.append(event)
        else:
            self._memory_seq[thread_id] = self._memory_seq.get(thread_id, 0) + 1
            event.seq = self._memory_seq[thread_id]
        payload = event.model_dump()
        queues: list[asyncio.Queue] = []
        for run_id, tid in self._thread_runs.items():
            if tid == thread_id:
                queues.extend(self._subscribers.get(run_id, []))
        self._fanout(queues, payload)
        return event

    @staticmethod
    def _fanout(queues: list[asyncio.Queue], payload: dict | None) -> None:
        """Push an event or terminal sentinel, dropping oldest under pressure."""
        for queue in queues:
            if queue.full():
                with suppress(asyncio.QueueEmpty):
                    queue.get_nowait()  # drop oldest: replay covers the gap
            with suppress(asyncio.QueueFull):
                queue.put_nowait(payload)

    def _status(self, run_id: str, status: str) -> None:
        if self._store is not None:
            self._store.set_run_status(run_id, status)

    def _on_task_exit(self, record: TerminalTaskRecord) -> None:
        """Manager exit hook: the one owner of terminal task events.

        Exactly one event per terminal task, whatever ended it: a natural
        exit reports task.exited, a kill reports task.stopped with the
        stopper's reason (a tool call, a REST stop, or the server
        shutdown sweep). Deriving stops from the stop tool's stream result
        would miss every stop that arrives outside a run, so the bridge -
        which observes the process itself - is the single voice. The
        spawning run owns the event's ``run_id``: background tasks
        routinely outlive their run, so persistence and the thread-wide
        fan-out (not the run's own subscribers) carry the fact.
        """
        origin = self._task_origins.pop(record.task_id, None) or (
            (record.started_by_run, record.started_by_thread)
            if record.started_by_run and record.started_by_thread
            else None
        )
        if origin is None:
            # A process can die before its start result reached the stream
            # consumer; hold the terminal fact until the start derivation
            # names the thread, so the exit is never silently dropped.
            self._pending_task_exits[record.task_id] = record
            ev(
                log,
                "task.exit_unattributed",
                task_id=record.task_id,
                status=record.status,
            )
            return
        run_id, thread_id = origin
        self._emit_task_terminal(record, run_id, thread_id)

    def _emit_task_terminal(
        self, record: TerminalTaskRecord, run_id: str, thread_id: str
    ) -> None:
        """Emit one terminal task event under its spawning run."""
        if record.status == TASK_STATUS_EXITED:
            ended = record.ended_at if record.ended_at is not None else time.time()
            self._emit(
                run_id,
                thread_id,
                TaskExited(
                    run_id=run_id,
                    thread_id=thread_id,
                    task_id=record.task_id,
                    exit_code=record.exit_code,
                    duration_s=round(ended - record.started_at, 3),
                ),
            )
        elif record.status == TASK_STATUS_STOPPED:
            self._emit(
                run_id,
                thread_id,
                TaskStopped(
                    run_id=run_id,
                    thread_id=thread_id,
                    task_id=record.task_id,
                    reason=record.stop_reason or "requested",
                ),
            )

    async def _drive(
        self,
        run_id: str,
        tid: str,
        task: str,
        *,
        model: BaseChatModel | None,
        policy: PermissionPolicy | None,
        permission_mode: PermissionMode,
        approval_prompt: ApprovalPrompt | None,
        approval_wait: bool,
        workspace: str | None,
        base_workspace: str | None,
        recursion_limit: int,
        model_limits: ModelLimits | None,
        budget: dict | None,
        echo: Callable[[str], None] | None,
    ) -> None:
        # resolved inside the guarded region: a failure here must reach the
        # failure bookkeeping like any other, not vanish the run
        settings = get_settings()
        limits = (
            model_limits if model_limits is not None else ModelLimits.from_settings(settings)
        )
        # A configured window sizes compaction from the profile; without
        # one the graph's historic fixed defaults stay in force.
        compaction_budget = context_budget(limits)
        budget_threshold, budget_target = compaction_budget
        if budget_threshold is None or budget_target is None:
            context_threshold = DEFAULT_CONTEXT_THRESHOLD_TOKENS
            context_target = DEFAULT_CONTEXT_TARGET_TOKENS
        else:
            context_threshold, context_target = budget_threshold, budget_target
        # The graceful tool-round budget must beat the recursion backstop
        # to its stop; a larger configured round budget therefore lifts
        # the step budget with it (4 supersteps per round plus replay
        # headroom).
        tool_rounds = settings.max_tool_rounds
        effective_recursion_limit = max(recursion_limit, 4 * tool_rounds + 13)
        config: RunnableConfig = {
            "recursion_limit": effective_recursion_limit
            + (STEER_RECURSION_HEADROOM if self._queue_store is not None else 0),
            "configurable": {"thread_id": tid},
        }

        trace: list[str] = []
        message_count = 0
        final_state: dict | None = None
        steer_inbox: RunSteerInbox | None = None
        started = time.perf_counter()
        root = workspace or settings.workspace
        chat_model = model if model is not None else build_chat_model(settings)
        # The cost/switch surface of the run's model, keyed by run for the
        # paths that outlive the try block (a cancel recorded by the
        # caller-side fallback). Plain models simply have no runtime log.
        # An injected model is already registered (start_run did it
        # synchronously); this covers the settings-fallback build.
        if run_id not in self._run_models:
            self._run_models[run_id] = chat_model
        effective_policy = (
            policy if policy is not None else PermissionPolicy.from_file(permission_mode)
        )
        # Spend budget: the caller hands in the effective ceilings (run
        # explicit, thread override, or global default - resolved at the
        # boundary that knows all three); this run adds the thread's
        # prior spend (durable runners) and its own live accumulation,
        # and the graph's context gate asks at every turn boundary.
        prior_spend = (
            self._store.thread_spend(tid) if self._store is not None else None
        )

        def _budget_exceeded() -> dict | None:
            """Report dict when cumulative spend crossed a ceiling."""
            live = self._usage_totals.get(run_id) or {}
            max_tokens = budget.get("max_total_tokens") if budget else None
            max_cost = budget.get("max_cost_usd") if budget else None
            prior_tokens = int(prior_spend.get("total_tokens") or 0) if prior_spend else 0
            used_tokens = prior_tokens + int(live.get("total_tokens") or 0)
            live_cost = _runtime_cost_usd(self._run_models.get(run_id))
            prior_cost = float(prior_spend.get("cost_usd") or 0) if prior_spend else 0.0
            # The thread's cumulative cost is only known while the live
            # half is priced; an unpriced run makes the total unknown, not
            # zero - the same direction discipline the cost surface keeps.
            thread_cost = prior_cost + live_cost if live_cost is not None else None
            if max_tokens is not None and used_tokens > max_tokens:
                return {
                    "run_usage": live,
                    "thread_total_tokens": used_tokens,
                    "thread_total_cost_usd": thread_cost,
                    "max_total_tokens": max_tokens,
                    "max_cost_usd": max_cost,
                }
            if max_cost is not None:
                if thread_cost is not None and thread_cost > max_cost:
                    return {
                        "run_usage": live,
                        "thread_total_tokens": used_tokens,
                        "thread_total_cost_usd": thread_cost,
                        "max_total_tokens": max_tokens,
                        "max_cost_usd": max_cost,
                    }
            return None

        budget_check = (
            _budget_exceeded
            if budget
            and (budget.get("max_total_tokens") is not None or budget.get("max_cost_usd") is not None)
            else None
        )

        def _context_calibration(estimated: int, prefix_estimated: int) -> float | None:
            """Scale the heuristic estimate by the latest provider usage.

            The actual side is this run's most recent model-reported input
            tokens, which describe the prefix BEFORE the newest AI message;
            comparing them against that prefix's estimate (not the full
            history, which already carries tool results the report never
            saw) keeps the ratio a true chars-per-token correction instead
            of collapsing to the clamp floor after a large tool result.
            Before the first report there is nothing to calibrate against.
            """
            return usage_calibration_ratio(
                prefix_estimated, self._context_inputs.get(run_id)
            )

        model_id = getattr(chat_model, "model_name", None) or settings.model
        registry: ThreadRegistry | None = None
        ledger: SqliteIntentLedger | None = None
        stack = AsyncExitStack()
        try:
            self._emit(
                run_id,
                tid,
                RunStarted(
                    run_id=run_id,
                    thread_id=tid,
                    task=task,
                    model=model_id,
                    permission_mode=effective_policy.mode,
                    context_window=limits.context_window,
                ),
            )
            ev(
                log,
                "run.started",
                task_length=len(task),
                workspace=str(root),
                model=model_id,
                permission_mode=effective_policy.mode,
                thread_id=tid,
                db=str(self._db_path) if self._db_path is not None else None,
            )

            if self._db_path is not None:
                registry = ThreadRegistry(self._db_path)
                stack.callback(registry.close)
                ledger = SqliteIntentLedger(self._db_path)
                stack.callback(ledger.close)
                saver_cm = open_checkpointer(self._db_path)
                saver = await stack.enter_async_context(saver_cm)
                store_cm = open_store(self._db_path)
                memory_store = await stack.enter_async_context(store_cm)
            else:
                saver = InMemorySaver()  # type: ignore[assignment]
                memory_store = None
            # An isolated run executes inside a worktree (``root``), but
            # everything durable keys to the base workspace: the thread
            # belongs to the workspace it was created in, the project
            # memory must stay continuous across isolated and shared
            # runs of one workspace, and the run snapshot's rollback
            # scope is the main workspace (a worktree's rollback is its
            # own merge or discard). Without an override the key is the
            # run root itself, exactly the behavior that predates
            # isolated runs.
            workspace_key = str(Path(base_workspace or root).resolve())
            if registry is not None:
                stored_workspace = registry.workspace_for(tid)
                if stored_workspace is not None and _normcase(stored_workspace) != _normcase(
                    workspace_key
                ):
                    raise WorkspaceMismatchError(
                        f"thread {tid!r} belongs to workspace {stored_workspace!r}; refusing "
                        f"to resume it inside workspace {workspace_key!r} - use "
                        "the original workspace or a fresh thread id"
                    )
                registry.register(
                    tid,
                    title=task.strip()[:80] or "(untitled task)",
                    workspace=workspace_key,
                )
            if self._db_path is not None:
                # The run-boundary snapshot: one capture per run, after the
                # workspace guard and before any model call, so it is exactly
                # "the code as it stood when this task started". The walk and
                # hashing are blocking file I/O, hence the worker thread; a
                # failed capture must never fail the run - the snapshot is an
                # insurance, not a precondition. Memory mode (no database)
                # takes no snapshots at all, matching every other durable
                # structure's degradation there.
                def _capture_run_snapshot() -> dict | None:
                    # The store is opened and closed on the worker thread
                    # itself: closing it from the loop thread on cancel
                    # would pull the connection out from under a capture
                    # still using it.
                    store = SnapshotStore(self._db_path)
                    try:
                        return store.capture(workspace_key, tid, run_id)
                    finally:
                        store.close()

                try:
                    summary = await asyncio.to_thread(_capture_run_snapshot)
                except Exception as exc:  # noqa: BLE001 - insurance, not a precondition
                    ev(
                        log,
                        "snapshot.capture_failed",
                        run_id=run_id,
                        thread_id=tid,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                else:
                    if summary is not None:
                        self._emit(
                            run_id,
                            tid,
                            SnapshotCreated(
                                run_id=run_id,
                                thread_id=tid,
                                snapshot_id=summary["snapshot_id"],
                                file_count=summary["file_count"],
                                total_bytes=summary["total_bytes"],
                                status=summary["status"],
                                skipped_count=summary["skipped_count"],
                            ),
                        )
            memory_text: str | None = None
            # The TTL rides a runner-level value read once at
            # construction and pushed by the settings endpoint: touching
            # the settings table from inside the driver perturbs the
            # database timings the queue's concurrent writers race on.
            memory_ttl_days = self._memory_ttl_days
            if memory_store is not None:
                # Cross-thread memory rides the prompt like project
                # instructions: read once per run, before the graph exists.
                snapshot = await load_memory_snapshot(
                    memory_store, workspace_key, memory_ttl_days
                )
                memory_text = memory_block(snapshot)
            # The inbox is a thin per-run view over the durable queue: it
            # re-queries on every model turn, so a steer enqueued any time
            # after this point is visible at the next superstep boundary.
            # (Pre-initialized to None above: a failure before this line
            # must leave the teardown below with a defined name.)
            steer_inbox = (
                RunSteerInbox(self._queue_store, tid, run_id)
                if self._queue_store is not None
                else None
            )
            graph = build_agent(
                chat_model,
                root,
                policy=effective_policy,
                ledger=ledger,
                checkpointer=saver,
                store=memory_store,
                memory_block=memory_text,
                memory_ttl_days=memory_ttl_days,
                memory_workspace=workspace_key if base_workspace is not None else None,
                task_record_workspace=base_workspace,
                bocha_api_key=settings.bocha_api_key.get_secret_value(),
                ask_interrupts=approval_prompt is not None or approval_wait,
                context_threshold_tokens=context_threshold,
                context_target_tokens=context_target,
                max_tool_rounds=tool_rounds,
                recursion_limit=effective_recursion_limit,
                context_calibration=_context_calibration,
                budget_check=budget_check,
                terminals=self._terminals,
                task_provenance=(run_id, tid),
                steer_inbox=steer_inbox,
                extra_tools=[
                    # The subagent dispatch tool rides every driven run,
                    # sharing the run's model (fallback chain included) and
                    # its spend budget, so delegated research is priced and
                    # capped like any other model work.
                    make_task_tool(chat_model, root, budget_check=budget_check),
                ],
            )

            # Decide what this run feeds the thread first: a pending
            # approval, the replay of an unfinished run, or the task
            # itself. The read must take the async path: the async
            # saver's sync surface refuses calls from the loop's thread.
            snapshot = await graph.aget_state(config)
            pending_approval = [
                intr
                for intr in snapshot.interrupts
                if isinstance(getattr(intr, "value", None), dict)
            ]
            task_input: dict = {"messages": [HumanMessage(content=task)]}
            inputs: list[dict | Command | None] = []
            if pending_approval and (approval_prompt is not None or approval_wait):
                decisions = await self._answer(
                    run_id, tid, [intr.value for intr in pending_approval], approval_prompt
                )
                inputs.append(Command(resume={"decisions": decisions}))
                inputs.append(task_input)
                ev(log, "run.resume", reason="approval_pending", thread_id=tid)
            elif pending_approval or snapshot.next:
                # No interactive approver, so the paused permission node
                # replays under the current policy: default-mode asks are
                # refused (nobody can answer), while a more permissive mode
                # may allow them on replay. A half-finished run replays its
                # interrupted node, where the journal decides what may
                # re-execute. Either way the task follows as the next turn.
                inputs.append(None)
                inputs.append(task_input)
                reason = "approval_pending_unanswered" if pending_approval else "unfinished_run"
                ev(log, "run.resume", reason=reason, thread_id=tid)
            else:
                inputs.append(task_input)

            approval_rounds = 0
            while inputs:
                resume_input = inputs.pop(0)
                interrupted: list[dict] = []
                # durability="sync" persists each superstep before the next
                # one starts, so a crash mid-node replays exactly that node
                # instead of losing the step to a background save.
                stream = graph.astream(
                    resume_input,
                    config,
                    stream_mode=["messages", "custom", "tools", "updates", "values"],
                    version="v2",
                    durability="sync",
                )
                async for part in stream:
                    # Drain the model's runtime log BEFORE converting the
                    # part: a fallback switch is recorded upstream of the
                    # backup profile's first chunk, so the switch event
                    # lands ahead of that chunk's delta on the timeline.
                    self._drain_model_switches(run_id, tid)
                    # A v2 stream part is a TypedDict; the consumer indexes
                    # it as the plain dict it is at runtime.
                    self._consume_part(
                        cast(dict[str, Any], part),
                        run_id=run_id,
                        tid=tid,
                        interrupted=interrupted,
                    )
                    if part["type"] == "updates":
                        message_count = self._render_update(
                            part["data"], echo, trace, message_count
                        )
                    elif part["type"] == "values":
                        final_state = part["data"]
                self._drain_model_switches(run_id, tid)
                if not interrupted or (approval_prompt is None and not approval_wait):
                    continue
                # Each resume re-anchors the library's per-call step budget,
                # so the loop itself carries the run-wide bound: a model that
                # keeps re-proposing what an approver keeps denying must end,
                # not spin forever.
                approval_rounds += 1
                if approval_rounds > recursion_limit:
                    raise GraphRecursionError(
                        f"approval rounds exceeded {recursion_limit}: the run was interrupted "
                        "for approval more times than the step budget allows"
                    )
                decisions = await self._answer(run_id, tid, interrupted, approval_prompt)
                inputs.insert(0, Command(resume={"decisions": decisions}))
            if registry is not None:
                registry.touch(tid)
        except WorkspaceMismatchError as e:
            # A usage-shaped refusal, not a run failure: the run record
            # says refused and no failure event pollutes the thread.
            self._status(run_id, RUN_STATUS_REFUSED)
            self._set_outcome(run_id, {
                "run_id": run_id, "thread_id": tid,
                "error": f"{type(e).__name__}: {e}",
                "messages": [], "trace": trace,
                "duration_s": round(time.perf_counter() - started, 3),
                "exception": e,
            })
            raise
        except asyncio.CancelledError:
            # One canonical, lock-tolerant bookkeeping path: an inline
            # emit here used to die on a locked database mid-write,
            # leaving the row running with half the bookkeeping done.
            try:
                await self._record_cancelled(run_id, tid, "cancelled")
            except Exception as exc:
                ev(
                    log,
                    "run.cancel_record_failed",
                    run_id=run_id,
                    thread_id=tid,
                    error=f"{type(exc).__name__}: {exc}",
                )
            raise
        except Exception as e:
            duration = round(time.perf_counter() - started, 3)
            # Fallback switches recorded before the failing exception
            # still belong on the timeline: drain them so the switch card
            # lands ahead of the run.failed event, exactly as it would
            # have on the stream-part boundary of a surviving stream.
            self._drain_model_switches(run_id, tid)
            # A failed run's tokens are spent too: report them so the
            # usage aggregates and budget gates see repeated failures.
            usage = jsonable(self._usage_totals.pop(run_id, None))
            self._emit(
                run_id,
                tid,
                RunFailed(
                    run_id=run_id, thread_id=tid,
                    error=f"{type(e).__name__}: {e}",
                    usage=usage,
                    cost_usd=_runtime_cost_usd(self._run_models.get(run_id)),
                    category=classify_model_error(e),
                    model=model_id,
                ),
            )
            self._status(run_id, RUN_STATUS_FAILED)
            ev(
                log,
                "run.failed",
                error=f"{type(e).__name__}: {e}",
                message_count=message_count,
                duration_s=duration,
            )
            self._set_outcome(run_id, {
                "run_id": run_id, "thread_id": tid, "error": f"{type(e).__name__}: {e}",
                "messages": [], "trace": trace, "duration_s": duration,
                "exception": e,
            })
            raise
        else:
            duration = round(time.perf_counter() - started, 3)
            messages = (final_state or {}).get("messages", [])
            final_text = ""
            for message in reversed(messages):
                if isinstance(message, AIMessage):
                    final_text = content_text(message.content)
                    break
            usage = jsonable(self._usage_totals.pop(run_id, None))
            self._emit(
                run_id,
                tid,
                RunCompleted(
                    run_id=run_id, thread_id=tid,
                    message_count=message_count, duration_s=duration,
                    final_text=final_text, usage=usage,
                    cost_usd=_runtime_cost_usd(self._run_models.get(run_id)),
                    model=model_id,
                ),
            )
            self._status(run_id, RUN_STATUS_COMPLETED)
            ev(log, "run.completed", message_count=message_count, duration_s=duration)
            self._set_outcome(run_id, {
                "run_id": run_id, "thread_id": tid,
                "messages": messages, "trace": trace, "duration_s": duration,
            })
        finally:
            # LIFO: the checkpointer's shielded close drains pending saves
            # before the journal and registry connections shut. A second
            # cancellation arriving exactly here used to blow the settle
            # below out of the finally; it is captured instead and
            # re-raised once the await-free bookkeeping has run, so a
            # cancelled run still settles its steering.
            recancelled = False
            try:
                await stack.aclose()
            except asyncio.CancelledError:
                recancelled = True
            if self._queue_store is not None:
                # Settle this run's steering: a row counts as delivered
                # when its message reached the final state OR the run's
                # drain already handed it to a model turn (the inbox's
                # record covers a compaction that dropped the message or
                # a crash between drain and checkpoint). Anything still
                # pending targets a run that can no longer drain it, so
                # it flips back into a plain queued task - steered input
                # is never silently dropped. Best-effort on purpose: a
                # locked database leaves the rows pending, and the next
                # flip (the thread's next run end, or the queue manager's
                # sweep) heals them. The writes run on a worker thread so
                # a busy page cannot stall the loop here either; a second
                # cancel landing on the await is captured (not propagated
                # past the bookkeeping below) while the shielded write
                # runs on to land whatever it can.
                try:
                    delivered_ids = {
                        message_id[len(STEER_MESSAGE_PREFIX):]
                        for message_id in (
                            getattr(m, "id", None)
                            for m in ((final_state or {}).get("messages") or [])
                        )
                        if isinstance(message_id, str)
                        and message_id.startswith(STEER_MESSAGE_PREFIX)
                    }
                    if steer_inbox is not None:
                        delivered_ids |= set(steer_inbox.delivered_ids)
                    queue_store = self._queue_store

                    def _settle_steering() -> None:
                        queue_store.settle_steers(tid, run_id, sorted(delivered_ids))
                        queue_store.flip_stale_steers(tid)

                    settle_task = asyncio.ensure_future(
                        asyncio.to_thread(_settle_steering)
                    )
                    try:
                        await asyncio.shield(settle_task)
                    except asyncio.CancelledError:
                        recancelled = True
                        settle_task.add_done_callback(_log_settle_failure)
                except Exception as exc:  # noqa: BLE001 - teardown must go on
                    ev(
                        log,
                        "steer.settle_failed",
                        run_id=run_id,
                        thread_id=tid,
                        error=f"{type(exc).__name__}: {exc}",
                    )
            self._usage_totals.pop(run_id, None)
            self._subagent_usage_seen.pop(run_id, None)
            self._context_inputs.pop(run_id, None)
            waiter = self._approval_events.pop(run_id, None)
            if waiter is not None:
                waiter.set()
            self._approval_decisions.pop(run_id, None)
            # The terminator must fit even when a slow consumer filled its
            # queue. Dropping one old event is safe (replay covers gaps);
            # losing the terminator would leave the SSE request hanging.
            self._fanout(self._subscribers.pop(run_id, []), None)
            if recancelled:
                raise asyncio.CancelledError

    def _fold_subagent_usage(self, run_id: str, subagent_id: str, cumulative: dict) -> None:
        """Fold one subagent's newly reported spend into the run's totals.

        Progress payloads arrive at every round boundary and the
        completion payload repeats the final figure, all cumulative; the
        per-subagent high-water mark converts each report into the growth
        since the last one, so the run's totals - what the budget gate
        reads mid-run and the terminal usage report states - count every
        subagent turn exactly once, however many rounds reported in
        between.
        """
        seen = self._subagent_usage_seen.get(run_id, {}).get(subagent_id)
        if seen == cumulative:
            return
        delta = _usage_delta(seen or {}, cumulative)
        if delta:
            self._usage_totals[run_id] = merge_usage(
                self._usage_totals.get(run_id), delta
            )
        self._subagent_usage_seen.setdefault(run_id, {})[subagent_id] = {
            key: dict(value) if isinstance(value, dict) else value
            for key, value in cumulative.items()
        }

    def _drain_model_switches(self, run_id: str, tid: str) -> None:
        """Emit one model.switched event per pending fallback record.

        The fallback wrapper records into its shared runtime log the
        moment it advances; this drain runs at every stream-part boundary
        so the events interleave with the deltas exactly where the
        switch happened. It also runs from the terminal bookkeeping
        paths, through the finished-model retention when the driver
        already ended. Models without a log (plain builds, injected
        doubles) skip this silently.
        """
        runtime_log = getattr(self._model_of(run_id), "runtime_log", None)
        if runtime_log is None:
            return
        for record in runtime_log.drain_switches():
            self._emit(
                run_id,
                tid,
                ModelSwitched(
                    run_id=run_id,
                    thread_id=tid,
                    from_profile=record.get("from", ""),
                    to_profile=record.get("to", ""),
                    model=record.get("model"),
                    reason=record.get("reason", ""),
                    attempt=record.get("attempt", 0),
                ),
            )

    async def _answer(
        self,
        run_id: str,
        tid: str,
        payloads: list[dict],
        approval_prompt: ApprovalPrompt | None,
    ) -> list[dict]:
        """Resolve one approval batch via the prompt or the waiter."""
        if approval_prompt is not None:
            decisions = approval_prompt(payloads)
        else:
            waiter = self._approval_events.setdefault(run_id, asyncio.Event())
            self._status(run_id, RUN_STATUS_AWAITING_APPROVAL)
            try:
                await waiter.wait()
            finally:
                self._approval_events.pop(run_id, None)
            decisions = self._approval_decisions.pop(run_id, [])
        ev(
            log,
            "approval.resumed",
            decisions=[
                {
                    "tool_call_id": d.get("tool_call_id"),
                    "decision": d.get("decision"),
                    "remember": bool(d.get("remember")),
                }
                for d in decisions
                if isinstance(d, dict)
            ],
        )
        self._status(run_id, "running")
        return decisions

    def _consume_part(
        self,
        part: dict,
        *,
        run_id: str,
        tid: str,
        interrupted: list[dict],
    ) -> None:
        """Convert one v2 stream part into run events.

        ``interrupted`` collects approval payloads from interrupt
        parts; the trace renderer runs separately over updates parts.
        """
        ptype = part["type"]
        data = part["data"]
        if ptype == "messages":
            chunk, _meta = data
            if isinstance(chunk, ToolMessage):
                return  # tool facts are reported from the tools mode
            usage_meta = getattr(chunk, "usage_metadata", None)
            if isinstance(usage_meta, dict):
                # The run-scoped accumulator, not the final state: the
                # values snapshot carries the whole thread's messages, so
                # summing it would re-count every earlier run.
                self._usage_totals[run_id] = _merge_usage(
                    self._usage_totals.get(run_id), usage_meta
                )
                reported_input = usage_meta.get("input_tokens")
                if isinstance(reported_input, int) and reported_input > 0:
                    # The calibration probe keeps only the latest report:
                    # a turn's final chunk carries the full context the
                    # model just saw, which is exactly the quantity the
                    # heuristic estimate tries to predict.
                    self._context_inputs[run_id] = reported_input
            self._emit(run_id, tid, _delta_event(chunk, run_id, tid))
        elif ptype == "tools":
            event_name = data.get("event")
            if event_name == "tool-started":
                self._emit(
                    run_id,
                    tid,
                    ToolStarted(
                        run_id=run_id, thread_id=tid,
                        tool_call_id=data.get("tool_call_id", ""),
                        name=data.get("tool_name", ""),
                        input=jsonable(data.get("input")),
                    ),
                )
            elif event_name in ("tool-finished", "tool-error"):
                output = data.get("output")
                tool_message = output if isinstance(output, ToolMessage) else None
                content = (
                    tool_message.content if tool_message is not None
                    else str(output if output is not None else data.get("message", ""))
                )
                status = (
                    tool_message.status if tool_message is not None
                    else ("error" if event_name == "tool-error" else "success")
                )
                name = tool_message.name if tool_message is not None else ""
                self._emit(
                    run_id,
                    tid,
                    ToolOutput(
                        run_id=run_id, thread_id=tid,
                        tool_call_id=data.get("tool_call_id", ""),
                        name=name or "", status=status or "success",
                        content=content if isinstance(content, str) else str(content),
                    ),
                )
                if tool_message is not None and tool_message.name in FILE_CHANGE_TOOL_NAMES:
                    for changed in _file_changed(tool_message, run_id, tid):
                        self._emit(run_id, tid, changed)
                if tool_message is not None and tool_message.name == TODO_TOOL_NAME:
                    self._emit(run_id, tid, _todo_updated(tool_message, run_id, tid))
                if tool_message is not None and tool_message.name == "task_start":
                    started = _task_started(tool_message, run_id, tid)
                    if started is not None:
                        # Remembered before emitting: the task can die (and
                        # the exit hook fire) before this turn's stream part
                        # reaches the consumer. The record's own provenance
                        # columns back this table up once it evicts old ids.
                        self._task_origins[started.task_id] = (run_id, tid)
                        while len(self._task_origins) > 1024:
                            self._task_origins.pop(next(iter(self._task_origins)), None)
                        self._emit(run_id, tid, started)
                        pending = self._pending_task_exits.pop(started.task_id, None)
                        if pending is not None:
                            self._emit_task_terminal(pending, run_id, tid)
        elif ptype == "custom":
            payload = data
            if not isinstance(payload, dict):
                return
            kind = payload.get("kind")
            if kind == SUBAGENT_PROGRESS:
                subagent_id = str(payload.get("subagent_id") or "")
                usage_total = payload.get("usage_total")
                if isinstance(usage_total, dict):
                    # The round's cumulative spend joins the run's totals
                    # while the subagent is still running: the custom part
                    # reaches this consumer before the executor node
                    # finishes, so the budget gate (shared with the
                    # subagent's own graph) reads delegated work in flight
                    # instead of a total frozen at dispatch time.
                    self._fold_subagent_usage(run_id, subagent_id, usage_total)
                self._emit(
                    run_id,
                    tid,
                    SubagentProgress(
                        run_id=run_id,
                        thread_id=tid,
                        subagent_id=subagent_id,
                        goal=str(payload.get("goal") or ""),
                        round=_payload_int(payload.get("round")),
                        max_rounds=_payload_int(payload.get("max_rounds")),
                        detail=str(payload.get("detail") or ""),
                        usage_total=(
                            jsonable(usage_total)
                            if isinstance(usage_total, dict)
                            else None
                        ),
                    ),
                )
            elif kind == SUBAGENT_COMPLETED:
                subagent_id = str(payload.get("subagent_id") or "")
                usage = payload.get("usage")
                if isinstance(usage, dict):
                    # The subagent's final cumulative spend joins the run's
                    # totals as the growth past whatever its progress
                    # payloads already folded, so delegated research is
                    # counted once in the terminal usage report and the
                    # budget gates alike.
                    self._fold_subagent_usage(run_id, subagent_id, usage)
                self._emit(
                    run_id,
                    tid,
                    SubagentCompleted(
                        run_id=run_id,
                        thread_id=tid,
                        subagent_id=subagent_id,
                        goal=str(payload.get("goal") or ""),
                        status=str(payload.get("status") or ""),
                        rounds_used=_payload_int(payload.get("rounds_used")),
                        duration_s=float(payload.get("duration_s") or 0.0),
                        usage=jsonable(usage) if isinstance(usage, dict) else None,
                    ),
                )
            # any other kind is a payload from a newer producer: ignored
            # silently so forward additions cannot break old replays
        elif ptype == "updates":
            for node, update in data.items():
                if node == "__interrupt__":
                    for intr in update or []:
                        value = getattr(intr, "value", None)
                        if isinstance(value, dict):
                            interrupted.append(value)
                            # the waiter exists before the ask is visible,
                            # so an answer arriving in the same tick as the
                            # event is never rejected as "not waiting"
                            self._approval_events.setdefault(run_id, asyncio.Event())
                            self._emit(
                                run_id,
                                tid,
                                _approval_event(intr, run_id, tid),
                            )
                    continue
                messages = (update or {}).get("messages") or []
                replayed = data.get("__metadata__", {}).get("cached") is True
                if not replayed:
                    for message in messages:
                        message_id = getattr(message, "id", None)
                        if (
                            isinstance(message, HumanMessage)
                            and isinstance(message_id, str)
                            and message_id.startswith(STEER_MESSAGE_PREFIX)
                        ):
                            # A steered instruction reached the conversation:
                            # report it as delivered under this run's id, so
                            # the client can flip its "intervention" bubble.
                            self._emit(
                                run_id,
                                tid,
                                SteerDelivered(
                                    run_id=run_id,
                                    thread_id=tid,
                                    item_id=message_id[len(STEER_MESSAGE_PREFIX):],
                                ),
                            )
                proposed = (
                    None if replayed
                    else next(
                        (m for m in messages if isinstance(m, AIMessage) and m.tool_calls),
                        None,
                    )
                )
                if proposed is not None:
                    for call in proposed.tool_calls:
                        self._emit(
                            run_id,
                            tid,
                            ToolProposed(
                                run_id=run_id, thread_id=tid,
                                tool_call_id=cast(str, call["id"]), name=call["name"],
                                args=jsonable(call.get("args") or {}),
                            ),
                        )

    def _render_update(
        self,
        data: dict,
        echo: Callable[[str], None] | None,
        trace: list[str],
        message_count: int,
    ) -> int:
        """Render trace lines for one updates part; returns new count."""
        for node, update in data.items():
            if node == "__interrupt__":
                continue
            new_messages = (update or {}).get("messages", [])
            message_count += sum(
                1 for m in new_messages if not isinstance(m, RemoveMessage)
            )
            step_lines = trace_lines(node, new_messages)
            for line in step_lines:
                numbered = f"[{message_count}] {line}"
                trace.append(numbered)
                if echo is not None:
                    echo(numbered)
            ev(
                log,
                "graph.update",
                node=node,
                message_count=message_count,
                summary="; ".join(step_lines),
            )
        return message_count


def _normcase(path: str) -> str:
    import os.path

    return os.path.normcase(path)


def _payload_int(value: object) -> int:
    """One custom-payload number as an int; anything else reads as zero."""
    return int(value) if isinstance(value, (int, float)) else 0


def _stored_memory_ttl_days(db_path: str | Path) -> int | None:
    """The persisted memory TTL setting, sanitized; None disables expiry."""
    stored = read_app_setting(db_path, "memory_ttl_days")
    return stored if isinstance(stored, int) and stored > 0 else None


def _delta_event(chunk: Any, run_id: str, tid: str) -> MessageDelta:
    """One streamed model chunk as a delta event.

    Text arrives as a plain string or as content blocks; reasoning
    arrives as ``reasoning``/``thinking`` blocks or, from providers the
    upstream conversion does not unwrap, as the ``reasoning_content``
    additional kwarg. Tool-call fragments pass through for the client to
    aggregate; single-chunk ``tool_calls`` are partial parses and not
    reported.
    """
    delta_text = ""
    thinking_text = ""
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        delta_text = content
    elif isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                delta_text += block.get("text", "")
            elif btype in ("thinking", "reasoning"):
                thinking_text += block.get(
                    "thinking", block.get("reasoning", "")
                )
    kwargs = getattr(chunk, "additional_kwargs", None) or {}
    reasoning = kwargs.get("reasoning_content")
    if isinstance(reasoning, str):
        thinking_text += reasoning
    return MessageDelta(
        run_id=run_id,
        thread_id=tid,
        message_id=getattr(chunk, "id", None),
        delta_text=delta_text,
        thinking_text=thinking_text,
        tool_call_chunks=jsonable(
            [
                {
                    "index": c.get("index"),
                    "name": c.get("name"),
                    "args": c.get("args"),
                    "id": c.get("id"),
                    "type": "tool_call_chunk",
                }
                for c in (getattr(chunk, "tool_call_chunks", None) or [])
                if isinstance(c, dict)
            ]
        ),
        chunk_position=getattr(chunk, "chunk_position", None),
        usage=jsonable(getattr(chunk, "usage_metadata", None)),
    )


def _approval_event(intr: Any, run_id: str, tid: str):
    from alkaid.agent.events import ApprovalRequired

    return ApprovalRequired(
        run_id=run_id,
        thread_id=tid,
        interrupt_id=getattr(intr, "id", "") or "",
        calls=jsonable((getattr(intr, "value", None) or {}).get("calls", [])),
    )


def _file_changed(tool_message: ToolMessage, run_id: str, tid: str) -> list[FileChanged]:
    """File-change events from a tool's result envelope, if it has any.

    The edit tools report one file (path, action, diff); the
    language-server rename reports every file it rewrote through its
    changed_files list, with no diff - one event per file, action
    "renamed", so the UI's per-file attribution keeps working for
    multi-file renames."""
    import json as _json

    try:
        payload = _json.loads(cast(str, tool_message.content))
    except (TypeError, ValueError):
        return []
    if not isinstance(payload, dict):
        return []
    if isinstance(payload.get("changed_files"), list):
        return [
            FileChanged(
                run_id=run_id,
                thread_id=tid,
                path=str(path),
                action="renamed",
                diff=None,
                diff_truncated=False,
            )
            for path in payload["changed_files"]
            if isinstance(path, str) and path
        ]
    if "path" not in payload:
        return []
    if payload.get("diff") is None and not payload.get("action"):
        return []
    return [
        FileChanged(
            run_id=run_id,
            thread_id=tid,
            path=str(payload.get("path", "")),
            action=str(payload.get("action", "")),
            diff=payload.get("diff"),
            diff_truncated=bool(payload.get("diff_truncated")),
        )
    ]


def _todo_updated(tool_message: ToolMessage, run_id: str, tid: str) -> TodoUpdated:
    """A task-list event from the todo tool's result envelope."""
    import json as _json

    try:
        payload = _json.loads(cast(str, tool_message.content))
        todos = payload.get("todos") or []
        count = payload.get("count", len(todos))
    except (TypeError, ValueError):
        todos, count = [], 0
    return TodoUpdated(
        run_id=run_id, thread_id=tid, todos=jsonable(todos), count=count
    )


def _task_started(tool_message: ToolMessage, run_id: str, tid: str) -> TaskStarted | None:
    """A task-started event from a successful task_start result envelope."""
    import json as _json

    try:
        payload = _json.loads(cast(str, tool_message.content))
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict) or "task_id" not in payload:
        return None  # error envelopes never carry a task_id
    pid = payload.get("pid")
    return TaskStarted(
        run_id=run_id,
        thread_id=tid,
        task_id=str(payload["task_id"]),
        name=payload.get("name") if isinstance(payload.get("name"), str) else None,
        command=str(payload.get("command", "")),
        pid=pid if isinstance(pid, int) else 0,
    )
