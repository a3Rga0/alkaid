"""The queue and steer REST surface over the durable thread queue.

The application is driven through its ASGI interface like the other
server tests: a fake model through the construction seam, a scratch
database, and assertions at the HTTP boundary - here about rows waiting
in the queue, dispatch into freed run slots, steering a live run, and
the crash-restart scan that heals rows the previous process left.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import httpx
import pytest

from alkaid.agent.events import EventStore
from alkaid.agent.runner import RunRunner, ThreadBusyError
from alkaid.runtime.storage import TaskQueueStore
from alkaid.server.app import create_app
from alkaid.server.queue import RunQueueManager
from fakes import StreamingFakeModel, streamed_turn


def _call(call_id: str, name: str, **args: object) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


@pytest.fixture
def api(workspace: Path, tmp_path: Path, monkeypatch):
    """A queue-capable app bound to a scratch database, model seam open."""
    db = tmp_path / "queue.db"
    app = create_app(db_path=db, workspace=str(workspace))
    holder = {"model": None}
    monkeypatch.setattr(
        "alkaid.server.app.build_chat_model", lambda settings=None: holder["model"]
    )
    return app, holder, db


async def _client(app):
    manager = app.router.lifespan_context(app)
    await manager.__aenter__()
    transport = httpx.ASGITransport(app=app)
    client = httpx.AsyncClient(transport=transport, base_url="http://testserver")
    return manager, client


async def _wait_terminal(client: httpx.AsyncClient, run_id: str):
    for _ in range(500):
        detail = (await client.get(f"/api/runs/{run_id}")).json()
        row = detail["run"]
        if row["status"] in ("completed", "failed", "cancelled"):
            if not detail.get("active"):
                return row
        await asyncio.sleep(0.01)
    raise AssertionError("run never reached a terminal status")


async def _events(client: httpx.AsyncClient, thread_id: str) -> list[dict]:
    return (await client.get(f"/api/threads/{thread_id}/events")).json()["events"]


async def _await_parked(client: httpx.AsyncClient, run_id: str) -> None:
    """Wait until the run's driver is fully parked on its approval wait.

    The approval.required EVENT is emitted mid-stream, while the
    interrupt superstep's checkpoint write may still be draining on the
    async saver's worker thread; enqueuing in that window runs a sync
    SQLite INSERT on the loop thread that can deadlock against the
    in-flight write until the busy timeout blows up as "database is
    locked". The run row flips to awaiting_approval only after the
    stream pass has fully ended, so this gate makes the subsequent
    enqueue deterministic.
    """
    for _ in range(500):
        row = (await client.get(f"/api/runs/{run_id}")).json()["run"]
        if row["status"] == "awaiting_approval":
            return
        await asyncio.sleep(0.01)
    raise AssertionError("run never parked on its approval wait")


async def _wait_event(
    client: httpx.AsyncClient, thread_id: str, type_: str, where=None
) -> dict:
    for _ in range(500):
        found = [
            e
            for e in await _events(client, thread_id)
            if e["type"] == type_ and (where is None or where(e))
        ]
        if found:
            return found[0]
        await asyncio.sleep(0.01)
    raise AssertionError(f"event {type_!r} never arrived")


async def test_busy_thread_queues_pending_row_and_cancels_it(api):
    """A busy thread parks the row instead of refusing it; single and bulk
    cancels drop rows (with one event each) and answer the 404/409 matrix."""
    app, holder, _db = api
    holder["model"] = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[_call("c1", "write_file", path="a.txt", content="a\n")]
            )
        ]
    )
    manager, client = await _client(app)
    try:
        tid = "t-busy"
        run_id = (
            await client.post(
                f"/api/threads/{tid}/runs",
                json={"task": "will wait", "permission_mode": "default"},
            )
        ).json()["run_id"]
        await _await_parked(client, run_id)

        queued = await client.post(
            f"/api/threads/{tid}/queue",
            json={"task": "next thing", "permission_mode": "yolo"},
        )
        assert queued.status_code == 201
        item = queued.json()["item"]
        assert item["status"] == "pending" and item["kind"] == "after_run"
        assert queued.json()["position"] == 1
        # the busy thread did not grow a second run
        runs = [e for e in await _events(client, tid) if e["type"] == "run.started"]
        assert len(runs) == 1
        enqueued_event = await _wait_event(client, tid, "queue.enqueued")
        assert enqueued_event["item_id"] == item["item_id"]
        assert enqueued_event["run_id"] == ""
        assert enqueued_event["task"] == "next thing"

        listed = (await client.get(f"/api/threads/{tid}/queue")).json()["items"]
        assert [row["item_id"] for row in listed] == [item["item_id"]]

        # unknown item and other-thread item answer 404
        assert (await client.delete(f"/api/threads/{tid}/queue/nope")).status_code == 404
        assert (
            await client.delete(f"/api/threads/other/queue/{item['item_id']}")
        ).status_code == 404
        # blank task is a usage error
        assert (
            await client.post(f"/api/threads/{tid}/queue", json={"task": "  "})
        ).status_code == 422

        canceled = await client.delete(f"/api/threads/{tid}/queue/{item['item_id']}")
        assert canceled.status_code == 200
        assert canceled.json()["status"] == "canceled"
        assert (await client.get(f"/api/threads/{tid}/queue")).json()["items"] == []
        canceled_event = await _wait_event(client, tid, "queue.canceled")
        assert canceled_event["item_id"] == item["item_id"]
        # a row already canceled is no longer pending: 409, not a second cancel
        assert (
            await client.delete(f"/api/threads/{tid}/queue/{item['item_id']}")
        ).status_code == 409

        # bulk clear: two rows in, two canceled events out
        first = (
            await client.post(f"/api/threads/{tid}/queue", json={"task": "one"})
        ).json()["item"]
        second = (
            await client.post(f"/api/threads/{tid}/queue", json={"task": "two"})
        ).json()["item"]
        cleared = await client.delete(f"/api/threads/{tid}/queue")
        assert cleared.status_code == 200
        assert cleared.json()["canceled"] == 2
        events = await _events(client, tid)
        canceled_ids = {e["item_id"] for e in events if e["type"] == "queue.canceled"}
        assert {first["item_id"], second["item_id"]} <= canceled_ids

        await client.post(f"/api/runs/{run_id}/cancel", json={})
        await _wait_terminal(client, run_id)
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_idle_thread_dispatches_enqueued_row(api):
    """An idle thread starts the queued row's run at once: the row turns
    dispatched, the pending view empties, and the run is ordinary."""
    app, holder, _db = api
    holder["model"] = StreamingFakeModel(turns=[streamed_turn(text="queued ran")])
    manager, client = await _client(app)
    try:
        tid = "t-idle"
        queued = await client.post(
            f"/api/threads/{tid}/queue", json={"task": "queued task"}
        )
        assert queued.status_code == 201
        item_id = queued.json()["item"]["item_id"]

        started = await _wait_event(client, tid, "run.started")
        assert started["task"] == "queued task"
        dispatched = await _wait_event(client, tid, "queue.dispatched")
        assert dispatched["item_id"] == item_id
        assert dispatched["run_id"] == ""
        row = await _wait_terminal(client, started["run_id"])
        assert row["status"] == "completed"
        # the dispatched row left the pending view; cancelling it now
        # answers the not-pending refusal
        assert (await client.get(f"/api/threads/{tid}/queue")).json()["items"] == []
        assert (
            await client.delete(f"/api/threads/{tid}/queue/{item_id}")
        ).status_code == 409
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_queue_row_survives_restart_and_dispatches_on_scan(api):
    """A row enqueued before a crash outlives the process: the rebuilt app
    still sees the row, the dead run is terminal, and the startup scan
    starts the waiting task without anybody poking the queue. The new run
    replays the interrupted approval, so the test answers it."""
    app, holder, db = api
    holder["model"] = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[_call("c1", "write_file", path="a.txt", content="a\n")]
            )
        ]
    )
    manager, client = await _client(app)
    tid = "t-restart"
    run_id = (
        await client.post(
            f"/api/threads/{tid}/runs",
            json={"task": "crash me", "permission_mode": "default"},
        )
    ).json()["run_id"]
    # Gate on the run ROW, not the approval event: the event is emitted
    # mid-stream while the interrupt superstep's checkpoint write may still
    # be draining on the async saver's worker, and the enqueue that follows
    # must not contend with that window even off the loop thread.
    await _await_parked(client, run_id)
    item = (
        await client.post(f"/api/threads/{tid}/queue", json={"task": "after crash"})
    ).json()["item"]
    await client.aclose()
    await manager.__aexit__(None, None, None)

    # the durable row is the receipt the crash could not touch
    store = TaskQueueStore(db)
    try:
        pending = store.pending_for_thread(tid)
        assert [row["item_id"] for row in pending] == [item["item_id"]]
    finally:
        store.close()

    # the model seam reads the holder at call time, so the rebuilt app on
    # the same module picks the revived script up
    holder["model"] = StreamingFakeModel(turns=[streamed_turn(text="revived")])
    app2 = create_app(db_path=db, workspace=str(app.state.workspace))
    manager2, client2 = await _client(app2)
    try:
        # the startup scan dispatched the surviving row on its own
        started = await _wait_event(
            client2, tid, "run.started", where=lambda e: e["task"] == "after crash"
        )
        dispatched = await _wait_event(client2, tid, "queue.dispatched")
        assert dispatched["item_id"] == item["item_id"]
        # the resumed run replays the interrupted approval: it parks on
        # the same ask (no new event), so the answer is polled until the
        # waiter of the new run takes it
        answered = None
        for _ in range(500):
            answered = await client2.post(
                f"/api/runs/{started['run_id']}/approval",
                json={"decisions": [{"tool_call_id": "c1", "decision": "allow"}]},
            )
            if answered.status_code == 200:
                break
            await asyncio.sleep(0.01)
        assert answered is not None and answered.status_code == 200
        row = await _wait_terminal(client2, started["run_id"])
        assert row["status"] == "completed"
        first_row = (await client2.get(f"/api/runs/{run_id}")).json()["run"]
        assert first_row["status"] == "cancelled"  # reaped from the dead process
    finally:
        await client2.aclose()
        await manager2.__aexit__(None, None, None)


async def test_steer_endpoint_matrix(api, workspace: Path):
    """Steering a live run queues a row and an event; unknown runs answer
    404, terminal runs 409, blank text 422."""
    app, holder, db = api
    holder["model"] = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[_call("c1", "write_file", path="s.txt", content="s\n")]
            ),
            streamed_turn(text="steered"),
        ]
    )
    manager, client = await _client(app)
    try:
        tid = "t-steer"
        assert (
            await client.post("/api/runs/nope/steer", json={"text": "x"})
        ).status_code == 404

        run_id = (
            await client.post(
                f"/api/threads/{tid}/runs",
                json={"task": "needs approval", "permission_mode": "default"},
            )
        ).json()["run_id"]
        await _wait_event(client, tid, "approval.required")

        assert (
            await client.post(f"/api/runs/{run_id}/steer", json={"text": "  "})
        ).status_code == 422

        steered = await client.post(
            f"/api/runs/{run_id}/steer", json={"text": "also check line two"}
        )
        assert steered.status_code == 200
        item = steered.json()["item"]
        assert item["kind"] == "steer" and item["target_run_id"] == run_id
        queued_event = await _wait_event(client, tid, "steer.queued")
        assert queued_event["run_id"] == ""
        assert queued_event["item_id"] == item["item_id"]
        assert queued_event["target_run_id"] == run_id

        # answering the approval lets the run drain the steer and finish
        await client.post(
            f"/api/runs/{run_id}/approval",
            json={"decisions": [{"tool_call_id": "c1", "decision": "allow"}]},
        )
        delivered = await _wait_event(client, tid, "steer.delivered")
        assert delivered["item_id"] == item["item_id"]
        assert delivered["run_id"] == run_id
        await _wait_terminal(client, run_id)
        assert (
            await client.post(f"/api/runs/{run_id}/steer", json={"text": "too late"})
        ).status_code == 409
        # the delivered row settled as dispatched at run end
        store = TaskQueueStore(db)
        try:
            assert store.get(item["item_id"])["status"] == "dispatched"
        finally:
            store.close()
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_remove_thread_drops_queue_rows(api):
    """A removed thread leaves no queue rows behind for a recreated id."""
    app, holder, db = api
    holder["model"] = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[_call("c1", "write_file", path="g.txt", content="g\n")]
            )
        ]
    )
    manager, client = await _client(app)
    try:
        tid = "t-gone"
        made = await client.post(
            "/api/threads", json={"thread_id": tid, "title": "gone"}
        )
        assert made.status_code == 201
        run_id = (
            await client.post(
                f"/api/threads/{tid}/runs",
                json={"task": "will wait", "permission_mode": "default"},
            )
        ).json()["run_id"]
        await _await_parked(client, run_id)
        item = (
            await client.post(f"/api/threads/{tid}/queue", json={"task": "waiting"})
        ).json()["item"]
        # the live run refuses the removal, the pending row does not
        assert (await client.delete(f"/api/threads/{tid}")).status_code == 409
        await client.post(f"/api/runs/{run_id}/cancel", json={})
        await _wait_terminal(client, run_id)
        # the freed slot dispatches the row; the new run replays the same
        # interrupted approval, so answer it and let the thread settle
        second = await _wait_event(
            client, tid, "run.started", where=lambda e: e["task"] == "waiting"
        )
        for _ in range(500):
            answered = await client.post(
                f"/api/runs/{second['run_id']}/approval",
                json={"decisions": [{"tool_call_id": "c1", "decision": "allow"}]},
            )
            if answered.status_code == 200:
                break
            await asyncio.sleep(0.01)
        await _wait_terminal(client, second["run_id"])
        # the removal must leave no queue row behind for a recreated id
        assert (await client.delete(f"/api/threads/{tid}")).status_code == 200
        assert (await client.get(f"/api/threads/{tid}/queue")).json()["items"] == []
        store = TaskQueueStore(db)
        try:
            assert store.get(item["item_id"]) is None
        finally:
            store.close()
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_concurrent_runs_on_two_threads_complete_together(api):
    """Two runs on different threads share one runner and one fresh
    database: each opens its own memory store, and both must start and
    complete (the setup-race regression behind this is pinned down at
    the storage level in test_open_store_serializes_concurrent_setups)."""
    app, holder, _db = api
    holder["model"] = StreamingFakeModel(turns=[streamed_turn(text="concurrent")])
    manager, client = await _client(app)
    try:
        posts = [
            asyncio.create_task(
                client.post(
                    f"/api/threads/t-race-{index}/runs",
                    json={"task": f"run {index}", "permission_mode": "yolo"},
                )
            )
            for index in range(2)
        ]
        made = await asyncio.gather(*posts)
        assert [response.status_code for response in made] == [201, 201]
        for response in made:
            row = await _wait_terminal(client, response.json()["run_id"])
            assert row["status"] == "completed"
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


@pytest.mark.skipif(os.name != "nt", reason="terminal tasks target PowerShell")
async def test_live_background_task_does_not_block_dispatch(api, workspace: Path):
    """Only a live run holds a thread's slot: a background terminal task
    the finished run started does not keep the next queued task waiting."""
    app, holder, _db = api
    holder["model"] = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[
                    {
                        "name": "task_start",
                        "args": {
                            "command": "Start-Sleep -Seconds 30",
                            "name": "sleeper",
                        },
                        "id": "c1",
                        "type": "tool_call",
                    }
                ]
            ),
            streamed_turn(text="started it"),
        ]
    )
    manager, client = await _client(app)
    try:
        tid = "t-bg"
        first = (
            await client.post(
                f"/api/threads/{tid}/runs",
                json={"task": "start a sleeper", "permission_mode": "yolo"},
            )
        ).json()["run_id"]
        # queue the follow-up while the spawning run is still going
        await client.post(f"/api/threads/{tid}/queue", json={"task": "follow up"})
        await _wait_terminal(client, first)
        # the background task is still running, yet the queued row dispatches
        started = await _wait_event(
            client, tid, "run.started", where=lambda e: e["task"] == "follow up"
        )
        await _wait_terminal(client, started["run_id"])
        tasks = (await client.get(f"/api/threads/{tid}/tasks")).json()["tasks"]
        for task in tasks:
            if task["status"] == "running":
                await client.post(f"/api/threads/{tid}/tasks/{task['task_id']}/stop")
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


# ---------------------------------------------------------------------------
# dispatch hardening: start failures, stranded steering, startup survival
# ---------------------------------------------------------------------------


async def test_dispatch_guards_start_failure_and_heals_stranded_steers(
    tmp_path: Path, caplog
):
    """A start that dies outside the expected refusals keeps its claim
    (dispatched, at-most-once) with a log trace instead of crashing the
    fire-and-forget dispatch or requeueing a task that may have run; the
    same pass flips stale steering (a steer whose target run is already
    terminal) back into a queued task and reports it with a queue.enqueued
    event, so the stranded row heals and becomes a visible waiting chip."""
    import logging

    db = tmp_path / "mgr.db"
    events = EventStore(db)
    try:
        events.create_run("r-dead", "t-mgr", "original task")
        events.set_run_status("r-dead", "completed")
    finally:
        events.close()
    runner = RunRunner(db)
    store = TaskQueueStore(db)
    try:
        stranded = store.enqueue(
            "t-mgr", "steer that never drained", kind="steer", target_run_id="r-dead"
        )
        waiting = store.enqueue("t-mgr", "queued task", kind="after_run")

        async def broken_start(thread_id, task, permission_mode, model_profile):
            raise RuntimeError("boom")

        manager = RunQueueManager(runner, broken_start)
        with caplog.at_level(logging.INFO, logger="alkaid.server.queue"):
            await manager.dispatch("t-mgr")

        # the unclaimed waiting row keeps its place instead of being dropped
        row = store.get(waiting["item_id"])
        assert row is not None and row["status"] == "pending"
        # the stranded steer healed into a queued task and was reported
        flipped = store.get(stranded["item_id"])
        assert flipped is not None
        assert flipped["kind"] == "after_run"
        assert flipped["target_run_id"] is None
        # the flipped row was the oldest, so the pass claimed it; the
        # unexpected start failure keeps the claim (at-most-once)
        assert flipped["status"] == "dispatched"
        thread_events = runner.replay_thread("t-mgr")
        enqueued = [e for e in thread_events if e["type"] == "queue.enqueued"]
        assert [e["item_id"] for e in enqueued] == [stranded["item_id"]]
        assert enqueued[0]["kind"] == "after_run"
        # the unexpected start failure left a trace instead of a crash
        assert any(
            r.event.get("type") == "queue.dispatch_failed" for r in caplog.records
        )
    finally:
        store.close()
        await runner.aclose()


async def test_preflight_refusal_requeues_the_claim(tmp_path: Path):
    """A documented pre-flight refusal (busy thread) creates no run, so
    the claim goes back to pending and the next free slot retries it."""
    db = tmp_path / "preflight.db"
    runner = RunRunner(db)
    store = TaskQueueStore(db)
    try:
        queued = store.enqueue("t-pre", "wait for the slot", kind="after_run")

        async def busy_start(thread_id, task, permission_mode, model_profile):
            raise ThreadBusyError(thread_id)

        manager = RunQueueManager(runner, busy_start)
        await manager.dispatch("t-pre")

        row = store.get(queued["item_id"])
        assert row is not None and row["status"] == "pending"
        assert runner.replay_thread("t-pre") == []
    finally:
        store.close()
        await runner.aclose()


async def test_a_start_failure_before_any_run_heals_on_the_next_pass(tmp_path: Path):
    """The claim precedes the start and an unexpected failure keeps it, but
    the runs table proves nothing started: the next pass returns the row to
    pending - reported as a queue.enqueued event, so the waiting chip comes
    back - and starts the task again instead of stranding it."""
    db = tmp_path / "once.db"
    runner = RunRunner(db)
    store = TaskQueueStore(db)
    try:
        queued = store.enqueue("t-once", "run exactly once", kind="after_run")
        starts: list[str] = []

        async def broken_start(thread_id, task, permission_mode, model_profile):
            starts.append(task)
            raise RuntimeError("boom before any run row existed")

        manager = RunQueueManager(runner, broken_start)
        await manager.dispatch("t-once")
        # the failing pass keeps its claim: no second start inside it
        assert starts == ["run exactly once"]
        assert store.get(queued["item_id"])["status"] == "dispatched"

        await manager.dispatch("t-once")
        assert starts == ["run exactly once", "run exactly once"]
        healed = [
            e for e in runner.replay_thread("t-once") if e["type"] == "queue.enqueued"
        ]
        assert [e["item_id"] for e in healed] == [queued["item_id"]]
        row = store.get(queued["item_id"])
        assert row is not None and row["status"] == "dispatched"
    finally:
        store.close()
        await runner.aclose()


async def test_a_start_failure_after_the_run_exists_never_restarts(tmp_path: Path):
    """The start helper records the run row before it returns, so a failure
    after that point leaves proof the task ran: the next pass attaches that
    run and never starts the task a second time."""
    db = tmp_path / "kept.db"
    runner = RunRunner(db)
    store = TaskQueueStore(db)
    try:
        queued = store.enqueue("t-kept", "already started", kind="after_run")
        starts: list[str] = []

        async def broken_start(thread_id, task, permission_mode, model_profile):
            starts.append(task)
            runner._store.create_run(  # noqa: SLF001 - the test seeds the run row
                f"r-kept@{len(starts)}", thread_id, task
            )
            raise RuntimeError("boom after the run row existed")

        manager = RunQueueManager(runner, broken_start)
        await manager.dispatch("t-kept")
        await manager.dispatch("t-kept")

        assert starts == ["already started"]
        row = store.get(queued["item_id"])
        assert row is not None and row["status"] == "dispatched"
        assert row["target_run_id"] == "r-kept@1"
    finally:
        store.close()
        await runner.aclose()


async def test_healing_ignores_a_run_born_for_another_task(tmp_path: Path):
    """Only a run born at or after the claim for the row's own task counts as
    its start, so an unrelated run in the same window leaves the queued task
    to dispatch again instead of swallowing it."""
    db = tmp_path / "other.db"
    runner = RunRunner(db)
    store = TaskQueueStore(db)
    try:
        queued = store.enqueue("t-other", "queued task", kind="after_run")
        starts: list[str] = []

        async def broken_start(thread_id, task, permission_mode, model_profile):
            starts.append(task)
            runner._store.create_run(  # noqa: SLF001 - an unrelated run
                f"r-user@{len(starts)}", thread_id, "a different task"
            )
            raise RuntimeError("boom with an unrelated run in the window")

        manager = RunQueueManager(runner, broken_start)
        await manager.dispatch("t-other")
        await manager.dispatch("t-other")

        assert starts == ["queued task", "queued task"]
        row = store.get(queued["item_id"])
        assert row is not None and row["status"] == "dispatched"
        assert row["target_run_id"] is None
    finally:
        store.close()
        await runner.aclose()


async def test_two_unattached_claims_never_share_one_run(tmp_path: Path):
    """Two claims with the same task and one run row in the window: the run
    attaches to the oldest claim only, and the other goes back to pending
    instead of being marked started by a run that never carried it."""
    db = tmp_path / "share.db"
    runner = RunRunner(db)
    store = TaskQueueStore(db)
    try:
        first = store.enqueue("t-share", "same task", kind="after_run")
        second = store.enqueue("t-share", "same task", kind="after_run")
        assert store.mark_dispatched(first["item_id"])
        assert store.mark_dispatched(second["item_id"])
        runner._store.create_run("r-share@1", "t-share", "same task")  # noqa: SLF001

        async def never_start(thread_id, task, permission_mode, model_profile):
            raise AssertionError("healing must never start anything")

        manager = RunQueueManager(runner, never_start)
        await manager._heal_dispatched(store, "t-share")  # noqa: SLF001

        assert store.get(first["item_id"])["target_run_id"] == "r-share@1"
        assert store.get(second["item_id"])["status"] == "pending"
    finally:
        store.close()
        await runner.aclose()


async def test_startup_requeues_a_claim_whose_run_was_never_born(tmp_path: Path):
    """A crash between claim and start leaves a dispatched row with no
    run: the startup scan returns it to pending and dispatches it once."""
    db = tmp_path / "heal-requeue.db"
    runner = RunRunner(db)
    store = TaskQueueStore(db)
    try:
        queued = store.enqueue("t-heal", "never started", kind="after_run")
        assert store.mark_dispatched(queued["item_id"])  # the crash window
        starts: list[str] = []

        async def started(thread_id, task, permission_mode, model_profile):
            starts.append(task)
            return None

        manager = RunQueueManager(runner, started)
        await manager.startup_scan()

        assert starts == ["never started"]
        row = store.get(queued["item_id"])
        assert row is not None and row["status"] == "dispatched"
    finally:
        store.close()
        await runner.aclose()


async def test_startup_keeps_a_claim_whose_run_was_born(tmp_path: Path):
    """A crash between start and attach leaves a dispatched row whose
    run exists: the scan attaches the run and never requeues the task."""
    db = tmp_path / "heal-keep.db"
    runner = RunRunner(db)
    store = TaskQueueStore(db)
    try:
        queued = store.enqueue("t-keep", "already started", kind="after_run")
        assert store.mark_dispatched(queued["item_id"])
        events = runner._store  # noqa: SLF001 - the test seeds the crash state
        assert events is not None
        events.create_run("r-keep@1", "t-keep", "already started")
        starts: list[str] = []

        async def started(thread_id, task, permission_mode, model_profile):
            starts.append(task)
            return None

        manager = RunQueueManager(runner, started)
        await manager.startup_scan()

        assert starts == []
        row = store.get(queued["item_id"])
        assert row is not None and row["status"] == "dispatched"
        assert row["target_run_id"] == "r-keep@1"
    finally:
        store.close()
        await runner.aclose()


async def test_startup_scan_survives_a_dispatch_crash(tmp_path: Path, caplog):
    """A dispatch that explodes during the startup scan must not abort
    the scan (or the server's lifespan): the thread is skipped with a log
    trace and the threads after it still get their attempts."""
    import logging

    runner = RunRunner(tmp_path / "scan.db")
    store = TaskQueueStore(tmp_path / "scan.db")
    try:
        store.enqueue("t-a", "first", kind="after_run")
        store.enqueue("t-b", "second", kind="after_run")
    finally:
        store.close()

    async def quiet_start(thread_id, task, permission_mode, model_profile):
        return None

    manager = RunQueueManager(runner, quiet_start)
    attempted: list[str] = []

    async def crashing_dispatch(thread_id: str) -> None:
        attempted.append(thread_id)
        if thread_id == "t-a":
            raise RuntimeError("scan boom")

    manager.dispatch = crashing_dispatch
    with caplog.at_level(logging.INFO, logger="alkaid.server.queue"):
        await manager.startup_scan()  # must not raise
    assert attempted == ["t-a", "t-b"]
    assert any(
        r.event.get("type") == "queue.startup_dispatch_failed" for r in caplog.records
    )


# ---------------------------------------------------------------------------
# removal racing the automatic dispatch
# ---------------------------------------------------------------------------


async def test_remove_thread_waits_for_a_dispatch_mid_start(api):
    """A dispatch parked between claiming a row and starting its run used
    to let a concurrent removal delete the thread and then watch the
    start re-register it as a ghost. The removal now holds the queue's
    thread lock: it cannot complete while the dispatch is mid-start, and
    once the run is live it refuses - no ghost ever exists."""
    app, holder, _db = api
    holder["model"] = StreamingFakeModel(turns=[streamed_turn(text="queued ran")])
    manager, client = await _client(app)
    gate = asyncio.Event()
    try:
        tid = "t-race"
        made = await client.post("/api/threads", json={"thread_id": tid, "title": "race"})
        assert made.status_code == 201

        # gate the shared start helper so dispatch parks after the claim
        reached_start = asyncio.Event()
        queue_manager = app.state.queue
        original_start = queue_manager._start_fn

        async def gated_start(thread_id, task, permission_mode, model_profile):
            reached_start.set()
            await gate.wait()
            return await original_start(thread_id, task, permission_mode, model_profile)

        queue_manager._start_fn = gated_start
        enqueued = await client.post(
            f"/api/threads/{tid}/queue", json={"task": "queued task"}
        )
        assert enqueued.status_code == 201
        for _ in range(500):
            if reached_start.is_set():
                break
            await asyncio.sleep(0.01)
        assert reached_start.is_set(), "dispatch must park inside the start"

        removal = asyncio.create_task(client.delete(f"/api/threads/{tid}"))
        await asyncio.sleep(0.1)
        # the removal cannot pass: the dispatch holds the thread's lock
        assert not removal.done()

        gate.set()
        response = await removal
        # the raced run is live: refused with 409, or it finished first
        # and the removal cascaded - but it can never slip past the guard
        assert response.status_code in (200, 409)
        started = await _wait_event(client, tid, "run.started")
        await _wait_terminal(client, started["run_id"])
        # exactly one run ever started for the queued task: no ghost
        assert len([e for e in await _events(client, tid) if e["type"] == "run.started"]) == 1
        assert (await client.delete(f"/api/threads/{tid}")).status_code == 200
        assert (await client.get(f"/api/threads/{tid}/events")).json()["events"] == []
        assert (await client.get(f"/api/threads/{tid}/queue")).json()["items"] == []
        threads = (await client.get("/api/threads")).json()["threads"]
        assert tid not in {row["thread_id"] for row in threads}
    finally:
        gate.set()
        await client.aclose()
        await manager.__aexit__(None, None, None)


# ---------------------------------------------------------------------------
# run-level SSE versus thread-level events
# ---------------------------------------------------------------------------


async def test_run_stream_omits_thread_level_events(api):
    """A run's SSE stream never carries thread-level facts: replay always
    filtered them by run id, and the live tail now skips them too, so a
    reconnect loses nothing the first connection would have shown. The
    skipped seq leaves the gap a client backfills from the thread
    endpoint; the delivery itself stays run-scoped and rides the stream.

    The endpoint's generator is consumed directly: the test transport
    buffers ASGI streaming responses whole, so a mid-run SSE read over
    httpx would never observe the live tail this test is about."""
    app, holder, _db = api
    holder["model"] = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[_call("c1", "write_file", path="s.txt", content="s\n")]
            ),
            streamed_turn(text="done"),
        ]
    )
    manager, client = await _client(app)
    try:
        tid = "t-sse-thread"
        run_id = (
            await client.post(
                f"/api/threads/{tid}/runs",
                json={"task": "needs approval", "permission_mode": "default"},
            )
        ).json()["run_id"]
        await _wait_event(client, tid, "approval.required")

        endpoint = next(
            route.endpoint
            for route in app.routes
            if getattr(route, "path", "") == "/api/runs/{run_id}/events"
        )
        response = await endpoint(run_id, 0)
        delivered: list[dict] = []

        async def consume() -> None:
            async for chunk in response.body_iterator:
                delivered.append(json.loads(chunk["data"]))

        consumer = asyncio.create_task(consume())
        for _ in range(500):
            if delivered and delivered[0]["type"] == "run.started":
                break
            await asyncio.sleep(0.01)
        assert delivered, "the stream must deliver its replayed head"

        # steer while the run's stream is live: a thread-level fact
        steered = await client.post(
            f"/api/runs/{run_id}/steer", json={"text": "mention the path"}
        )
        assert steered.status_code == 200
        item_id = steered.json()["item"]["item_id"]
        await client.post(
            f"/api/runs/{run_id}/approval",
            json={"decisions": [{"tool_call_id": "c1", "decision": "allow"}]},
        )
        row = await _wait_terminal(client, run_id)
        assert row["status"] == "completed"
        await asyncio.wait_for(consumer, timeout=10)
        collected = delivered

        names = [e["type"] for e in collected]
        assert "steer.queued" not in names
        assert "steer.delivered" in names
        seqs = [e["seq"] for e in collected]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
        queued = [
            e for e in await _events(client, tid) if e["type"] == "steer.queued"
        ]
        assert len(queued) == 1 and queued[0]["item_id"] == item_id
        # the skipped seq really sat inside the stream's window
        assert queued[0]["seq"] not in seqs
        assert any(s < queued[0]["seq"] for s in seqs)
        assert any(s > queued[0]["seq"] for s in seqs)
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)
