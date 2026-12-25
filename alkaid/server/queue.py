"""Server-side dispatching of the durable thread queue.

The queue table holds rows; this manager moves them. A row leaves the
pending state only when the run it stands for actually started, so a
thread that refuses the start (busy, an unknown model profile) keeps its
rows waiting for the next trigger. Three things trigger a dispatch
attempt: an enqueue on an idle thread, the end of any run of the thread
(attached by the shared start helper), and the startup scan that heals
rows orphaned by a crash or restart. Dispatch is serialized per thread:
one lock, one row claimed at a time, the run started through the same
REST path a direct start takes.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable

from alkaid.agent.events import QueueCanceled, QueueDispatched, QueueEnqueued
from alkaid.agent.runner import RunRunner, ThreadBusyError
from alkaid.runlog import ev
from alkaid.runtime.storage import (
    QUEUE_KIND_AFTER_RUN,
    QUEUE_STATUS_PENDING,
    TaskQueueStore,
)

log = logging.getLogger("alkaid.server.queue")

StartForThread = Callable[[str, str, str | None, str | None], Awaitable[Any]]
"""Starts one run the way the REST endpoint does: resolves the model,
workspace, and guards, then hands the thread to the runner. Raises
:class:`ThreadBusyError` when the thread still has a live run and
``ValueError`` when the row's model profile no longer resolves."""


class QueueItemUnknownError(KeyError):
    """A cancel named an item id this thread's queue never held."""

    def __str__(self) -> str:
        return f"unknown queue item {self.args[0]!r}"


class QueueItemNotPendingError(RuntimeError):
    """A cancel named a row that already left the pending state."""


class ThreadBudgetExceededError(RuntimeError):
    """A start was refused because the thread's spend already crossed its
    budget ceiling.

    Raised by the shared start helper's pre-run gate (run-explicit,
    thread override, or global default budget - whatever resolved) once
    the thread's accumulated spend sits at or over the ceiling. The REST
    start endpoint answers 422 with the spent/ceiling numbers; the queue
    manager treats it as a quiet block, not a failure to retry forever.
    """


MAX_BUDGET_BLOCK_ATTEMPTS = 2
"""Dispatch attempts a budget-refused row gets before the manager stops
picking it automatically. The row stays pending and visible: the user
cancels it, raises the thread budget, or lets it wait - the queue never
spins on a refusal no retry can satisfy."""


class RunQueueManager:
    """Dispatches queued tasks into free run slots, one thread at a time.

    A row the start refuses leaves the row pending for the next trigger.
    Budget refusals get special handling: unlike a busy thread (whose
    next trigger may legitimately find it free) or a vanished model
    profile (which may come back), a budget ceiling only changes when
    the user changes it, so after :data:`MAX_BUDGET_BLOCK_ATTEMPTS`
    consecutive refusals the row is skipped by later dispatch passes -
    it stays pending in the queue view until cancelled or unblocked -
    and each refusal leaves a ``queue.dispatch_budget_blocked`` trace in
    the run log. No retry storm, no silent drop.
    """

    def __init__(self, runner: RunRunner, start_fn: StartForThread) -> None:
        self._runner = runner
        self._start_fn = start_fn
        self._locks: dict[str, asyncio.Lock] = {}
        self._dispatch_tasks: set[asyncio.Task] = set()
        self._budget_blocks: dict[str, int] = {}
        self._closed = False

    # -- enqueue and reads -------------------------------------------------

    async def enqueue(
        self,
        thread_id: str,
        task: str,
        *,
        permission_mode: str | None = None,
        model_profile: str | None = None,
    ) -> dict:
        """Insert one pending task row and try to dispatch it right away.

        Returns the stored row. The insert runs on a worker thread - the
        serving loop stays free to drain the checkpointer's writes, which
        a synchronous insert here would contend with. The enqueue event
        is thread-level and the dispatch attempt is scheduled, not
        awaited: a busy thread answers immediately and the row simply
        keeps its place.
        """
        store = self._store()
        assert store is not None  # the lifespan binds the store before serving
        row = await asyncio.to_thread(
            store.enqueue,
            thread_id,
            task,
            kind=QUEUE_KIND_AFTER_RUN,
            permission_mode=permission_mode,
            model_profile=model_profile,
        )
        self._runner.emit_thread(
            thread_id,
            QueueEnqueued(
                thread_id=thread_id,
                item_id=row["item_id"],
                task=task,
                kind=QUEUE_KIND_AFTER_RUN,
            ),
        )
        self.kick(thread_id)
        return row

    def pending(self, thread_id: str) -> list[dict]:
        """The thread's pending rows, oldest first (the GET view)."""
        store = self._store()
        return store.pending_for_thread(thread_id) if store is not None else []

    # -- cancellation ------------------------------------------------------

    async def cancel_item(self, thread_id: str, item_id: str) -> dict:
        """Cancel one pending row; the removed row is returned.

        Raises :class:`QueueItemUnknownError` for an id this thread never
        held and :class:`QueueItemNotPendingError` for a row that already
        left the pending state (a dispatched row is running as its own
        run - cancel the run, not the queue row). The thread lock closes
        the window against a dispatch claiming the same row.
        """
        store = self._store()
        async with self._lock(thread_id):
            row = (
                await asyncio.to_thread(store.get, item_id)
                if store is not None
                else None
            )
            if row is None or row["thread_id"] != thread_id:
                raise QueueItemUnknownError(item_id)
            if row["status"] != QUEUE_STATUS_PENDING:
                raise QueueItemNotPendingError(
                    f"queue item {item_id!r} is already {row['status']}"
                )
            # A missing store answered with an unknown item above.
            assert store is not None
            await asyncio.to_thread(store.cancel, item_id)
            self._runner.emit_thread(
                thread_id,
                QueueCanceled(
                    thread_id=thread_id,
                    item_id=item_id,
                    task=row["task"],
                    kind=row["kind"],
                ),
            )
            return row

    async def clear(self, thread_id: str) -> int:
        """Cancel every pending row of the thread; returns how many went."""
        store = self._store()
        if store is None:
            return 0
        async with self._lock(thread_id):
            rows = await asyncio.to_thread(store.pending_for_thread, thread_id)
            for row in rows:
                if await asyncio.to_thread(store.cancel, row["item_id"]):
                    self._runner.emit_thread(
                        thread_id,
                        QueueCanceled(
                            thread_id=thread_id,
                            item_id=row["item_id"],
                            task=row["task"],
                            kind=row["kind"],
                        ),
                    )
        return len(rows)

    # -- dispatching -------------------------------------------------------

    def kick(self, thread_id: str, *, source: str = "trigger") -> None:
        """Schedule one dispatch attempt for the thread (fire and forget).

        ``source`` rides through to the dispatch. A poll-sourced attempt
        still tries, but its budget refusals never count toward the row's
        auto-skip cap: a read is not a signal the ceiling changed, and
        UI polling must not fill the very counter that stops the queue
        from spinning.

        The scheduled task never raises into the void: dispatch guards its
        own body, and the done callback retrieves (and logs) anything that
        still escaped, so a crashed attempt leaves a trace instead of an
        unretrieved-exception warning."""
        if self._closed:
            return
        task = asyncio.create_task(
            self.dispatch(thread_id, source=source), name=f"alkaid-queue-{thread_id}"
        )
        self._dispatch_tasks.add(task)
        task.add_done_callback(self._on_dispatch_done)

    def _on_dispatch_done(self, task: asyncio.Task) -> None:
        """Drop the finished task; report one that died unexpectedly."""
        self._dispatch_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            ev(
                log,
                "queue.dispatch_task_crashed",
                error=f"{type(exc).__name__}: {exc}",
            )

    def on_run_end(self, thread_id: str) -> None:
        """Run-end callback hook: the thread's slot may be free again."""
        self.kick(thread_id)

    def budget_changed(self, thread_id: str) -> None:
        """The thread's budget ceiling changed: forget its refusal caps.

        Capped rows were skipped on the promise that only a user action
        could unblock them - this is that action. The caps of the
        thread's pending rows clear and one dispatch attempt follows, so
        a raised budget restarts the queue without any user poking.
        """
        store = self._store()
        if store is not None:
            for row in store.pending_for_thread(thread_id):
                self._budget_blocks.pop(row["item_id"], None)
        self.kick(thread_id)

    def budgets_changed(self) -> None:
        """A global budget default changed: clear every cap and re-kick."""
        store = self._store()
        if store is None:
            return
        for thread_id in store.pending_threads():
            self.budget_changed(thread_id)

    def exclusive(self, thread_id: str) -> asyncio.Lock:
        """The per-thread serialization lock dispatch and cancels share.

        Whole-thread mutations (session removal) take the same lock, so a
        removal cannot interleave with a dispatch that has already picked
        a row but not yet started its run - the interleaving that would
        delete every trace of a thread and then let the in-flight start
        re-register it as a ghost.
        """
        return self._lock(thread_id)

    async def dispatch(self, thread_id: str, *, source: str = "trigger") -> None:
        """Start pending rows into free run slots until one stays occupied.

        Serialized per thread: the lock spans each claim-start-attach step,
        so a cancel cannot land between claiming a row and reporting its
        dispatch. Each pass first flips stale steering (undelivered rows
        whose target run is already terminal) back into queued tasks and
        reports each flip as a queue.enqueued event - the row becomes a
        visible waiting chip, and a flip that once failed is healed by
        the next trigger instead of stranding the row forever. A thread
        that is busy, or whose row the start refuses, stops the loop with
        the row left pending for the next trigger - a queued task is
        never dropped by a failed attempt. A budget refusal is the one
        exception to "the next trigger retries": after two consecutive
        refusals the row is skipped by later passes (see the class
        docstring), so a thread over its ceiling never becomes a retry
        storm - except on poll-sourced passes, whose refusals leave the
        cap untouched (see :meth:`kick`).
        """
        store = self._store()
        if store is None or self._closed:
            return
        async with self._lock(thread_id):
            # A claim an earlier pass left un-attached (an unexpected start
            # failure, a lost attach) resolves before this pass claims
            # anything: the runs table says whether the task started, so the
            # row either attaches to its run or goes back to pending for the
            # pass below. Once per pass on purpose - a row this pass
            # dispatches must never be requeued by the same pass.
            try:
                await self._heal_dispatched(store, thread_id)
            except Exception as exc:  # noqa: BLE001 - healing never blocks a pass
                ev(
                    log,
                    "queue.heal_failed",
                    thread_id=thread_id,
                    error=f"{type(exc).__name__}: {exc}",
                )
            while not self._closed:
                # Only live runs occupy a slot: a background terminal task
                # the run started keeps no claim on the thread.
                if self._runner.active_runs(thread_id):
                    return
                try:
                    for flipped in await asyncio.to_thread(
                        store.flip_stale_steers, thread_id
                    ):
                        self._runner.emit_thread(
                            thread_id,
                            QueueEnqueued(
                                thread_id=thread_id,
                                item_id=flipped["item_id"],
                                task=flipped["task"],
                                kind=QUEUE_KIND_AFTER_RUN,
                            ),
                        )
                except Exception as exc:  # noqa: BLE001 - flipping is healing
                    ev(
                        log,
                        "queue.flip_failed",
                        thread_id=thread_id,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                row = await asyncio.to_thread(self._claim_next, store, thread_id)
                if row is None:
                    return
                # Claim the receipt BEFORE any side effect. A crash from
                # here on leaves a dispatched row that startup healing
                # resolves by its attached run id - never a pending row
                # that would execute a task whose run already started.
                try:
                    moved = await asyncio.to_thread(
                        store.mark_dispatched, row["item_id"]
                    )
                except Exception as exc:  # noqa: BLE001 - nothing started yet
                    # A failed claim leaves the row pending: nothing has
                    # run, so the next trigger may safely try again.
                    ev(
                        log,
                        "queue.claim_failed",
                        thread_id=thread_id,
                        item_id=row["item_id"],
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    return
                if not moved:
                    return
                try:
                    handle = await self._start_fn(
                        thread_id,
                        row["task"],
                        row["permission_mode"],
                        row["model_profile"],
                    )
                except ThreadBusyError:
                    # A pre-flight refusal: no run was created, the claim
                    # goes back so the next free slot picks the row up.
                    await asyncio.to_thread(store.requeue, row["item_id"])
                    return
                except ThreadBudgetExceededError as exc:
                    # The thread's spend sits at or over its ceiling: the
                    # row cannot run until the user raises the budget or
                    # cancels it. Count the refusal and leave the row
                    # pending; past the cap the next passes skip it. A
                    # poll-sourced pass tries without counting - reads
                    # must not feed the cap.
                    await asyncio.to_thread(store.requeue, row["item_id"])
                    if source != "poll":
                        blocked = self._budget_blocks.get(row["item_id"], 0) + 1
                        self._budget_blocks[row["item_id"]] = blocked
                    else:
                        blocked = self._budget_blocks.get(row["item_id"], 0)
                    ev(
                        log,
                        "queue.dispatch_budget_blocked",
                        thread_id=thread_id,
                        item_id=row["item_id"],
                        blocked=blocked,
                        source=source,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    return
                except ValueError as exc:
                    # The row's model profile no longer resolves; keep the
                    # row pending rather than dropping the user's task, and
                    # let the next trigger try again (the profile may come
                    # back, or the user cancels the row).
                    await asyncio.to_thread(store.requeue, row["item_id"])
                    ev(
                        log,
                        "queue.dispatch_refused",
                        thread_id=thread_id,
                        item_id=row["item_id"],
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    return
                except Exception as exc:  # noqa: BLE001 - at-most-once over retry
                    # An unexpected failure may have created the run before
                    # it raised, and this pass cannot tell. Keep the claim:
                    # requeueing now is what would execute a task that may
                    # already have run. The next pass (or startup) resolves
                    # it from the runs table - attach the run it started, or
                    # requeue when no run was ever created - so the row never
                    # stays stranded.
                    ev(
                        log,
                        "queue.dispatch_failed",
                        thread_id=thread_id,
                        item_id=row["item_id"],
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    return
                run_id = getattr(handle, "run_id", None)
                if isinstance(run_id, str):
                    attached = await asyncio.to_thread(
                        store.attach_run, row["item_id"], run_id
                    )
                    if not attached:
                        ev(
                            log,
                            "queue.attach_failed",
                            thread_id=thread_id,
                            item_id=row["item_id"],
                            run_id=run_id,
                        )
                self._budget_blocks.pop(row["item_id"], None)
                self._runner.emit_thread(
                    thread_id,
                    QueueDispatched(
                        thread_id=thread_id,
                        item_id=row["item_id"],
                        task=row["task"],
                        kind=QUEUE_KIND_AFTER_RUN,
                    ),
                )

    async def _heal_dispatched(self, store: TaskQueueStore, thread_id: str) -> None:
        """Resolve claims whose start never reported a run id.

        A dispatched row with its run id attached is a complete receipt:
        the run (live or reaped) owns the rest, and the row never returns
        to pending. An unattached claim is ambiguous only until the runs
        table answers, and the shared start helper records a run row before
        it returns, so the answer is a fact rather than a guess: a run born
        at or after the claim for this row's task means the task started
        (keep the claim, attach that run); no such run means the failure
        landed before the run existed, so the row goes back to pending and
        dispatches again. Either way the task runs at most once, and a run
        another row already owns is never attached here - an unrelated run
        born in the same window must not swallow a queued task.

        Startup calls this for every thread that holds a claim; every later
        dispatch pass calls it for its own thread, so a claim a failed start
        left behind heals on the next trigger instead of waiting for a
        restart.
        """
        rows = await asyncio.to_thread(store.dispatched_for_thread, thread_id)
        if not rows:
            return
        runs = await asyncio.to_thread(self._runner.runs_for_thread, thread_id)
        taken: set[str] = set()
        for row in rows:
            if row["target_run_id"] is not None:
                continue
            claimed_at = row["updated_at"] or row["created_at"]
            born = [
                run
                for run in runs
                if run["created_at"] >= claimed_at
                and run["task"] == row["task"]
                and run["run_id"] not in taken
            ]
            if born:
                newest = max(born, key=lambda run: run["created_at"])
                taken.add(newest["run_id"])
                attached = await asyncio.to_thread(
                    store.attach_run, row["item_id"], newest["run_id"]
                )
                ev(
                    log,
                    "queue.claim_attached",
                    thread_id=thread_id,
                    item_id=row["item_id"],
                    run_id=newest["run_id"],
                    attached=attached,
                )
                continue
            if not await asyncio.to_thread(store.requeue, row["item_id"]):
                continue
            ev(
                log,
                "queue.claim_requeued",
                thread_id=thread_id,
                item_id=row["item_id"],
            )
            self._runner.emit_thread(
                thread_id,
                QueueEnqueued(
                    thread_id=thread_id,
                    item_id=row["item_id"],
                    task=row["task"],
                    kind=QUEUE_KIND_AFTER_RUN,
                ),
            )

    async def startup_scan(self) -> None:
        """Heal crash-orphaned claims and steering, then dispatch what waits.

        Runs at server startup, after the orphan reaper has terminal-marked
        every row of the dead process: dispatched claims left between claim
        and attach are resolved by the runs table (keep or requeue), steering
        rows whose target run is now terminal flip back into queued tasks,
        and each thread with pending rows gets a dispatch attempt while
        nothing can be live. Every step is guarded: a failure in one
        thread's healing must not abort the scan (or the server's startup)
        for the threads after it.
        """
        store = self._store()
        if store is None:
            return
        for thread_id in await asyncio.to_thread(store.dispatched_threads):
            try:
                await self._heal_dispatched(store, thread_id)
            except Exception as exc:  # noqa: BLE001 - the sweep must go on
                ev(
                    log,
                    "queue.startup_heal_failed",
                    thread_id=thread_id,
                    error=f"{type(exc).__name__}: {exc}",
                )
        for thread_id in await asyncio.to_thread(store.pending_threads):
            try:
                for flipped in await asyncio.to_thread(
                    store.flip_stale_steers, thread_id
                ):
                    self._runner.emit_thread(
                        thread_id,
                        QueueEnqueued(
                            thread_id=thread_id,
                            item_id=flipped["item_id"],
                            task=flipped["task"],
                            kind=QUEUE_KIND_AFTER_RUN,
                        ),
                    )
            except Exception as exc:  # noqa: BLE001 - the sweep must go on
                ev(
                    log,
                    "queue.startup_flip_failed",
                    thread_id=thread_id,
                    error=f"{type(exc).__name__}: {exc}",
                )
            try:
                await self.dispatch(thread_id)
            except Exception as exc:  # noqa: BLE001 - startup must survive
                ev(
                    log,
                    "queue.startup_dispatch_failed",
                    thread_id=thread_id,
                    error=f"{type(exc).__name__}: {exc}",
                )

    async def aclose(self) -> None:
        """Stop dispatching; in-flight attempts are cancelled where they are."""
        self._closed = True
        for task in list(self._dispatch_tasks):
            task.cancel()

    # -- internals ---------------------------------------------------------

    def _store(self) -> TaskQueueStore | None:
        """The runner's durable queue store, when one exists."""
        return self._runner.queue_store

    def is_budget_blocked(self, item_id: str) -> bool:
        """Whether auto-dispatch stopped picking this pending row over its
        budget-refusal cap - the queue view exposes it so a waiting task
        says why it waits."""
        return self._budget_blocks.get(item_id, 0) >= MAX_BUDGET_BLOCK_ATTEMPTS

    def _claim_next(self, store: TaskQueueStore, thread_id: str) -> dict | None:
        """The oldest pending after_run row this pass may still start.

        Rows that hit the budget-refusal cap are skipped - retried never
        by automation, only by the user's budget change (or cancel) -
        while younger rows behind them keep their chance.
        """
        for row in store.pending_for_thread(thread_id):
            if row["kind"] != QUEUE_KIND_AFTER_RUN:
                continue
            if self.is_budget_blocked(row["item_id"]):
                continue
            return row
        return None

    def _lock(self, thread_id: str) -> asyncio.Lock:
        """One serializer per thread: dispatch and cancels share it."""
        lock = self._locks.get(thread_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[thread_id] = lock
        return lock
