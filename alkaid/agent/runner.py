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
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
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
    EventStore,
    FileChanged,
    MessageDelta,
    RunCancelled,
    RunCompleted,
    RunEvent,
    RunFailed,
    RunStarted,
    TodoUpdated,
    ToolOutput,
    ToolProposed,
    ToolStarted,
    jsonable,
)
from alkaid.agent.graph import RECURSION_LIMIT, build_agent
from alkaid.agent.memory import load_memory_snapshot
from alkaid.agent.model import build_chat_model
from alkaid.agent.prompts import memory_block
from alkaid.agent.todo import TODO_TOOL_NAME
from alkaid.agent.trace import content_text, trace_lines
from alkaid.config import get_settings
from alkaid.permissions.policy import PermissionMode, PermissionPolicy
from alkaid.runlog import ev
from alkaid.runtime.storage import (
    SqliteIntentLedger,
    ThreadRegistry,
    open_checkpointer,
    open_store,
)
from alkaid.tools.file_edit import FILE_EDIT_TOOL_NAMES

log = logging.getLogger("alkaid.runner")

ApprovalPrompt = Callable[[list[dict]], list[dict]]
"""Answers one interrupted approval batch with one decision per call."""

_TERMINAL_RUN_STATUSES = frozenset(
    {RUN_STATUS_COMPLETED, RUN_STATUS_FAILED, RUN_STATUS_CANCELLED, RUN_STATUS_REFUSED}
)
"""Row statuses after which cancel bookkeeping must not rewrite history."""


def _merge_usage(total: dict | None, meta: dict) -> dict:
    """Fold one model turn's ``usage_metadata`` into a run-scoped total.

    Run-scoped by construction: the accumulator only ever sees chunks the
    current run's stream produced, so earlier runs in the same thread can
    never leak in. Nested detail dicts are copied before mutation, so the
    source message's metadata stays untouched.
    """
    if total is None:
        return {k: dict(v) if isinstance(v, dict) else v for k, v in meta.items()}
    for key, value in meta.items():
        if isinstance(value, (int, float)) and isinstance(total.get(key), (int, float)):
            total[key] += value
        elif isinstance(value, dict):
            bucket = total.get(key)
            if not isinstance(bucket, dict):
                bucket = {}
                total[key] = bucket
            for sub, amount in value.items():
                if isinstance(amount, (int, float)):
                    bucket[sub] = bucket.get(sub, 0) + amount
        elif key not in total:
            total[key] = value
    return total


class WorkspaceMismatchError(ValueError):
    """A thread was resumed inside a workspace other than its own.

    Subclasses ValueError so callers that only care about "the run was
    refused" can keep catching that, while the API boundary can single
    this refusal out as a usage error instead of a run failure.
    """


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

    async def aclose(self) -> None:
        """Cancel every live run and close the store.

        Runs cancelled here get the same terminal bookkeeping an explicit
        cancel produces, so shutdown never leaves a run recorded as
        running forever.
        """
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
                self._record_cancelled(run_id, thread_id, "runner closed")
        if self._store is not None:
            with suppress(Exception):
                self._store.close()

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
        recursion_limit: int = RECURSION_LIMIT,
        echo: Callable[[str], None] | None = None,
    ) -> RunHandle:
        """Start one run as its own asyncio task and return its handle.

        ``approval_prompt`` answers interrupt batches in-process (the
        terminal flow); ``approval_wait`` parks the run on
        :meth:`submit_approval` instead (the server flow). Neither means
        approval-needing calls are refused on replay, per the permission
        policy in force.
        """
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1_000_000:06d}"
        tid = thread_id or f"run-{stamp}"
        run_id = f"{tid}@{stamp}"
        if self._store is not None:
            self._store.create_run(run_id, tid, task)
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
                recursion_limit=recursion_limit,
                echo=echo,
            ),
            name=f"alkaid-run-{run_id}",
        )
        self._tasks[run_id] = driver
        self._thread_runs[run_id] = tid
        driver.add_done_callback(
            lambda _: (self._tasks.pop(run_id, None), self._thread_runs.pop(run_id, None))
        )
        return RunHandle(run_id=run_id, thread_id=tid, task=driver)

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
            self._record_cancelled(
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

    def _record_cancelled(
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
                time.sleep(delay)
            try:
                recorded = (
                    self._store.events_for_run(run_id) if self._store is not None else []
                )
                if thread_id and not any(e["type"] == RUN_CANCELLED for e in recorded):
                    self._emit(
                        run_id,
                        thread_id,
                        RunCancelled(run_id=run_id, thread_id=thread_id, reason=reason),
                    )
                row = self.run_row(run_id) if self._store is not None else None
                row_terminal = row is not None and row["status"] in _TERMINAL_RUN_STATUSES
                if not row_terminal:
                    self._status(run_id, RUN_STATUS_CANCELLED)
                break
            except sqlite3.OperationalError as exc:
                last_error = exc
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

    # -- internals ---------------------------------------------------------

    def _emit(self, run_id: str, thread_id: str, event: RunEvent) -> RunEvent:
        """Persist one event (durable runners) and fan it out live."""
        if self._store is not None:
            self._store.append(event)
        else:
            self._memory_seq[thread_id] = self._memory_seq.get(thread_id, 0) + 1
            event.seq = self._memory_seq[thread_id]
        payload = event.model_dump()
        for queue in self._subscribers.get(run_id, []):
            if queue.full():
                with suppress(asyncio.QueueEmpty):
                    queue.get_nowait()  # drop oldest: replay covers the gap
            with suppress(asyncio.QueueFull):
                queue.put_nowait(payload)
        return event

    def _status(self, run_id: str, status: str) -> None:
        if self._store is not None:
            self._store.set_run_status(run_id, status)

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
        recursion_limit: int,
        echo: Callable[[str], None] | None,
    ) -> None:
        config = {
            "recursion_limit": recursion_limit,
            "configurable": {"thread_id": tid},
        }

        trace: list[str] = []
        message_count = 0
        final_state: dict | None = None
        started = time.perf_counter()
        # resolved inside the guarded region: a failure here must reach the
        # failure bookkeeping like any other, not vanish the run
        settings = get_settings()
        root = workspace or settings.workspace
        chat_model = model if model is not None else build_chat_model(settings)
        effective_policy = (
            policy if policy is not None else PermissionPolicy.from_file(permission_mode)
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
                ),
            )
            ev(
                log,
                "run.started",
                task=task,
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
            workspace_key = str(Path(root).resolve())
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
            memory_text: str | None = None
            if memory_store is not None:
                # Cross-thread memory rides the prompt like project
                # instructions: read once per run, before the graph exists.
                snapshot = await load_memory_snapshot(memory_store, workspace_key)
                memory_text = memory_block(snapshot)
            graph = build_agent(
                chat_model,
                root,
                policy=effective_policy,
                ledger=ledger,
                checkpointer=saver,
                store=memory_store,
                memory_block=memory_text,
                ask_interrupts=approval_prompt is not None or approval_wait,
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
                    self._consume_part(part, run_id=run_id, tid=tid, interrupted=interrupted)
                    if part["type"] == "updates":
                        message_count = self._render_update(
                            part["data"], echo, trace, message_count
                        )
                    elif part["type"] == "values":
                        final_state = part["data"]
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
                self._record_cancelled(run_id, tid, "cancelled")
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
            self._emit(run_id, tid, RunFailed(run_id=run_id, thread_id=tid, error=f"{type(e).__name__}: {e}"))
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
            # before the journal and registry connections shut.
            await stack.aclose()
            self._usage_totals.pop(run_id, None)
            waiter = self._approval_events.pop(run_id, None)
            if waiter is not None:
                waiter.set()
            self._approval_decisions.pop(run_id, None)
            for queue in self._subscribers.pop(run_id, []):
                queue.put_nowait(None)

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
                if tool_message is not None and tool_message.name in FILE_EDIT_TOOL_NAMES:
                    changed = _file_changed(tool_message, run_id, tid)
                    if changed is not None:
                        self._emit(run_id, tid, changed)
                if tool_message is not None and tool_message.name == TODO_TOOL_NAME:
                    self._emit(run_id, tid, _todo_updated(tool_message, run_id, tid))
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
                                tool_call_id=call["id"], name=call["name"],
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
    import os

    return os.path.normcase(path)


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


def _file_changed(tool_message: ToolMessage, run_id: str, tid: str) -> FileChanged | None:
    """A file-change event from an edit tool's result envelope, if it has one."""
    import json as _json

    try:
        payload = _json.loads(tool_message.content)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict) or "path" not in payload:
        return None
    if payload.get("diff") is None and not payload.get("action"):
        return None
    return FileChanged(
        run_id=run_id,
        thread_id=tid,
        path=str(payload.get("path", "")),
        action=str(payload.get("action", "")),
        diff=payload.get("diff"),
        diff_truncated=bool(payload.get("diff_truncated")),
    )


def _todo_updated(tool_message: ToolMessage, run_id: str, tid: str) -> TodoUpdated:
    """A task-list event from the todo tool's result envelope."""
    import json as _json

    try:
        payload = _json.loads(tool_message.content)
        todos = payload.get("todos") or []
        count = payload.get("count", len(todos))
    except (TypeError, ValueError):
        todos, count = [], 0
    return TodoUpdated(
        run_id=run_id, thread_id=tid, todos=jsonable(todos), count=count
    )
