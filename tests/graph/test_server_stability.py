"""The model-stability REST surface: profile fallback/price fields and
their acyclic guarantee, thread budgets and the pre-run 422 gate, the
extended usage aggregates, the chain wiring of the shared start helper,
and the queue manager's budget-block discipline."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from alkaid.agent.events import EventStore, RunCompleted, RunFailed
from alkaid.agent.runner import RunRunner
from alkaid.runtime.storage import TaskQueueStore, ThreadBudgetStore
from alkaid.server.app import create_app
from alkaid.server.queue import RunQueueManager, ThreadBudgetExceededError
from fakes import StreamingFakeModel, streamed_turn


@pytest.fixture
def api(workspace: Path, tmp_path: Path, monkeypatch):
    """A lifespan-ready app bound to a scratch database, model seam open."""
    db = tmp_path / "stability.db"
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


def _seed_spend(db, thread_id: str, run_id: str, total_tokens: int, cost: float | None):
    store = EventStore(db)
    try:
        store.create_run(run_id, thread_id, "spent")
        store.append(
            RunCompleted(
                run_id=run_id,
                thread_id=thread_id,
                message_count=1,
                duration_s=1.0,
                final_text="done",
                usage={
                    "input_tokens": total_tokens - 10,
                    "output_tokens": 10,
                    "total_tokens": total_tokens,
                },
                cost_usd=cost,
                model="spender-model",
            )
        )
        store.set_run_status(run_id, "completed")
    finally:
        store.close()


async def test_profile_fallback_and_price_fields_roundtrip(api):
    app, holder, _db = api
    manager, client = await _client(app)
    try:
        made = await client.post("/api/models", json={
            "label": "Primary", "model": "m-primary", "base_url": "https://p/v1",
            "fallback_profile": None,
            "input_price_per_million": 0.5, "output_price_per_million": 2.0,
        })
        assert made.status_code == 201
        primary = made.json()["model"]
        assert primary["fallback_profile"] is None
        assert primary["input_price_per_million"] == 0.5
        assert primary["output_price_per_million"] == 2.0

        second = await client.post("/api/models", json={
            "label": "Backup", "model": "m-backup", "base_url": "https://b/v1",
        })
        assert second.status_code == 201
        backup_id = second.json()["model"]["id"]

        # PUT sets the fallback; omission keeps it; explicit null clears it
        linked = await client.put(f"/api/models/{primary['id']}", json={
            "label": "Primary", "model": "m-primary", "base_url": "https://p/v1",
            "fallback_profile": backup_id,
        })
        assert linked.status_code == 200
        assert linked.json()["model"]["fallback_profile"] == backup_id
        kept = await client.put(f"/api/models/{primary['id']}", json={
            "label": "Primary", "model": "m-primary", "base_url": "https://p/v1",
        })
        assert kept.json()["model"]["fallback_profile"] == backup_id
        cleared = await client.put(f"/api/models/{primary['id']}", json={
            "label": "Primary", "model": "m-primary", "base_url": "https://p/v1",
            "fallback_profile": None,
        })
        assert cleared.json()["model"]["fallback_profile"] is None

        # prices: negative or zero values are usage errors
        bad_price = await client.post("/api/models", json={
            "label": "Bad", "model": "m", "base_url": "https://x/v1",
            "input_price_per_million": -1,
        })
        assert bad_price.status_code == 422
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_profile_fallback_validation_matrix(api):
    app, holder, _db = api
    manager, client = await _client(app)
    try:
        first = (await client.post("/api/models", json={
            "label": "A", "model": "ma", "base_url": "https://a/v1",
        })).json()["model"]
        second = (await client.post("/api/models", json={
            "label": "B", "model": "mb", "base_url": "https://b/v1",
            "fallback_profile": first["id"],
        })).json()["model"]

        body = {
            "label": "A", "model": "ma", "base_url": "https://a/v1",
        }
        # self-reference
        self_ref = await client.put(f"/api/models/{first['id']}", json={
            **body, "fallback_profile": first["id"],
        })
        assert self_ref.status_code == 422
        # unknown target
        missing = await client.put(f"/api/models/{first['id']}", json={
            **body, "fallback_profile": "ghost",
        })
        assert missing.status_code == 422
        # two-node cycle: B already falls back to A
        cycle = await client.put(f"/api/models/{first['id']}", json={
            **body, "fallback_profile": second["id"],
        })
        assert cycle.status_code == 422
        # POST with its own id as fallback is refused too
        own = await client.post("/api/models", json={
            "label": "C", "model": "mc", "base_url": "https://c/v1",
            "id": "c", "fallback_profile": "c",
        })
        assert own.status_code == 422
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_chain_resolution_builds_every_profile_delegate(api, monkeypatch):
    """A run whose activated profile has a fallback builds BOTH delegates
    through the patchable seam - the wrapper rides the same module name
    the single-entry path uses."""
    from langchain_core.messages import AIMessage
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

    app, holder, _db = api
    built: list[str] = []

    def fake_build(settings=None):
        built.append(settings.model)
        return FakeMessagesListChatModel(responses=[AIMessage(content="ok")])

    monkeypatch.setattr("alkaid.server.app.build_chat_model", fake_build)
    manager, client = await _client(app)
    try:
        main_id = (await client.post("/api/models", json={
            "label": "Main", "model": "main-model", "base_url": "https://m/v1",
        })).json()["model"]["id"]
        backup = (await client.post("/api/models", json={
            "label": "Backup", "model": "backup-model", "base_url": "https://b/v1",
        })).json()["model"]
        linked = await client.put(f"/api/models/{main_id}", json={
            "label": "Main", "model": "main-model", "base_url": "https://m/v1",
            "fallback_profile": backup["id"],
        })
        assert linked.status_code == 200
        await client.post(f"/api/models/{main_id}/activate")

        run = await client.post(
            "/api/threads/t-chain/runs", json={"task": "hi"}
        )
        assert run.status_code == 201
        assert built == ["main-model", "backup-model"]
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_overspent_thread_refuses_new_runs_with_422(api):
    app, holder, db = api
    holder["model"] = StreamingFakeModel(turns=[streamed_turn(text="ok")])
    manager, client = await _client(app)
    try:
        made = await client.post("/api/threads", json={"thread_id": "t-over"})
        assert made.status_code == 201
        _seed_spend(db, "t-over", "t-over@seed", total_tokens=1000, cost=None)

        put = await client.put("/api/threads/t-over/budget", json={
            "max_total_tokens": 800, "max_cost_usd": None,
        })
        assert put.status_code == 200

        refused = await client.post(
            "/api/threads/t-over/runs", json={"task": "more"}
        )
        assert refused.status_code == 422
        assert "800" in refused.json()["detail"]

        # a per-run budget body is validated like the stored one
        assert (
            await client.post(
                "/api/threads/t-over/runs",
                json={"task": "x", "budget": {"max_total_tokens": -5}},
            )
        ).status_code == 422

        # raising the ceiling unblocks the start
        raised = await client.put("/api/threads/t-over/budget", json={
            "max_total_tokens": 5000, "max_cost_usd": None,
        })
        assert raised.status_code == 200
        allowed = await client.post(
            "/api/threads/t-over/runs", json={"task": "more"}
        )
        assert allowed.status_code == 201
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_thread_budget_endpoint_roundtrip(api):
    app, holder, db = api
    manager, client = await _client(app)
    try:
        # unknown thread
        assert (await client.get("/api/threads/ghost/budget")).status_code == 404
        assert (await client.put("/api/threads/ghost/budget", json={})).status_code == 404
        assert (await client.delete("/api/threads/ghost/budget")).status_code == 404

        made = await client.post("/api/threads", json={"thread_id": "t-bud"})
        assert made.status_code == 201

        before = (await client.get("/api/threads/t-bud/budget")).json()
        assert before["budget"] is None and before["effective"] is None
        assert before["spend"]["total_tokens"] == 0

        put = await client.put("/api/threads/t-bud/budget", json={
            "max_total_tokens": 1000, "max_cost_usd": 2.5,
        })
        assert put.status_code == 200
        assert put.json()["budget"] == {
            "max_total_tokens": 1000, "max_cost_usd": 2.5,
        }
        assert put.json()["effective"] == put.json()["budget"]

        # spend lands in the view once a run reports usage
        _seed_spend(db, "t-bud", "t-bud@seed", total_tokens=700, cost=0.5)
        view = (await client.get("/api/threads/t-bud/budget")).json()
        assert view["spend"] == {"runs": 1, "total_tokens": 700, "cost_usd": 0.5}

        # invalid values are usage errors (zero or negative on either axis)
        assert (
            await client.put(
                "/api/threads/t-bud/budget", json={"max_total_tokens": -1}
            )
        ).status_code == 422
        assert (
            await client.put(
                "/api/threads/t-bud/budget", json={"max_cost_usd": 0}
            )
        ).status_code == 422

        cleared = await client.delete("/api/threads/t-bud/budget")
        assert cleared.status_code == 200 and cleared.json()["removed"] is True
        assert (await client.get("/api/threads/t-bud/budget")).json()["budget"] is None
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_global_default_budget_applies_and_thread_overrides(api):
    app, holder, db = api
    holder["model"] = StreamingFakeModel(turns=[streamed_turn(text="ok")])
    manager, client = await _client(app)
    try:
        made = await client.post("/api/threads", json={"thread_id": "t-global"})
        assert made.status_code == 201
        _seed_spend(db, "t-global", "t-global@seed", total_tokens=300, cost=None)

        # global default: threads without their own override inherit it
        put = await client.put("/api/settings", json={
            "budget": {"max_total_tokens": 250, "max_cost_usd": None},
        })
        assert put.status_code == 200
        view = (await client.get("/api/threads/t-global/budget")).json()
        assert view["budget"] is None
        assert view["effective"] == {"max_total_tokens": 250, "max_cost_usd": None}

        refused = await client.post(
            "/api/threads/t-global/runs", json={"task": "x"}
        )
        assert refused.status_code == 422

        # the thread override outranks the global default
        override = await client.put("/api/threads/t-global/budget", json={
            "max_total_tokens": 10_000, "max_cost_usd": None,
        })
        assert override.status_code == 200
        assert override.json()["effective"]["max_total_tokens"] == 10_000
        allowed = await client.post(
            "/api/threads/t-global/runs", json={"task": "x"}
        )
        assert allowed.status_code == 201

        settings_view = (await client.get("/api/settings")).json()
        assert settings_view["settings"]["budget"] == {
            "max_total_tokens": 250, "max_cost_usd": None,
        }
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_usage_endpoint_counts_failed_runs_and_costs(api):
    app, holder, db = api
    manager, client = await _client(app)
    try:
        store = EventStore(db)
        try:
            store.append(RunCompleted(
                run_id="r-done", thread_id="t-usage",
                message_count=1, duration_s=1.0, final_text="ok",
                usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                cost_usd=1.5, model="model-a",
            ))
            store.append(RunFailed(
                run_id="r-dead", thread_id="t-usage",
                error="RateLimitError: nope",
                usage={"input_tokens": 4, "output_tokens": 1, "total_tokens": 5},
                cost_usd=0.5, category="rate_limited", model="model-b",
            ))
        finally:
            store.close()

        body = (await client.get("/api/usage")).json()
        totals = body["totals"]
        assert totals["completed_runs"] == 1
        assert totals["failed_runs"] == 1  # failed spend counts (the fix)
        assert totals["input_tokens"] == 14
        assert totals["total_tokens"] == 20
        assert totals["cost_usd"] == pytest.approx(2.0)
        assert body["by_model"]["model-a"]["total_tokens"] == 15
        assert body["by_model"]["model-b"]["cost_usd"] == pytest.approx(0.5)
        assert body["by_thread"]["t-usage"]["runs"] == 2
        recent_by_id = {r["run_id"]: r for r in body["recent_runs"]}
        assert recent_by_id["r-dead"]["cost_usd"] == pytest.approx(0.5)
        assert recent_by_id["r-dead"]["model"] == "model-b"
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_queue_budget_block_keeps_row_pending_without_retry_storm(
    tmp_path: Path, caplog
):
    """A budget-refused dispatch leaves its row pending with a trace, and
    after two consecutive refusals the manager stops picking that row:
    further triggers start nothing, the row stays visible for cancel."""
    db = tmp_path / "mgr-budget.db"
    runner = RunRunner(db)
    store = TaskQueueStore(db)
    try:
        row = store.enqueue("t-blocked", "waiting task", kind="after_run")
        starts: list[str] = []

        async def refused_start(thread_id, task, permission_mode, model_profile):
            starts.append(task)
            raise ThreadBudgetExceededError(
                f"thread {thread_id!r} already spent 1000 tokens (budget 800)"
            )

        manager = RunQueueManager(runner, refused_start)
        with caplog.at_level(logging.INFO, logger="alkaid.server.queue"):
            for _ in range(4):
                await manager.dispatch("t-blocked")

        assert starts == ["waiting task", "waiting task"]  # capped at two
        current = store.get(row["item_id"])
        assert current is not None and current["status"] == "pending"
        blocked = [
            r
            for r in caplog.records
            if r.event.get("type") == "queue.dispatch_budget_blocked"
        ]
        assert len(blocked) == 2
        assert blocked[-1].event.get("item_id") == row["item_id"]
    finally:
        store.close()
        await runner.aclose()


async def test_budget_blocked_row_redispatches_after_budget_raise(
    tmp_path: Path, monkeypatch
):
    """The cap is per refusal streak: when the budget changes (the user
    raised it), the caps clear and the same row dispatches again."""
    db = tmp_path / "mgr-budget2.db"
    runner = RunRunner(db)
    store = TaskQueueStore(db)
    try:
        row = store.enqueue("t-heal", "heal task", kind="after_run")
        refusing = True

        async def start(thread_id, task, permission_mode, model_profile):
            if refusing:
                raise ThreadBudgetExceededError("over budget")
            return None

        manager = RunQueueManager(runner, start)
        await manager.dispatch("t-heal")
        await manager.dispatch("t-heal")
        assert store.get(row["item_id"])["status"] == "pending"

        refusing = False
        # without the reset, the capped row stays skipped
        await manager.dispatch("t-heal")
        assert store.get(row["item_id"])["status"] == "pending"

        # the budget edit is what re-arms the row; the kick it schedules
        # hops through worker threads for its queue writes now, so the
        # assertion gates on the durable row state instead of assuming
        # one scheduler slot settles the whole dispatch
        manager.budget_changed("t-heal")
        for _ in range(500):
            if store.get(row["item_id"])["status"] == "dispatched":
                break
            await asyncio.sleep(0.01)
        assert store.get(row["item_id"])["status"] == "dispatched"
    finally:
        store.close()
        await runner.aclose()


def _call(call_id: str, name: str, **args: object) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _usage_turn(usage: dict, message_id: str, tool_calls: list[dict] | None = None,
                text: str = "") -> list[AIMessageChunk]:
    """One streamed turn whose final chunk carries the usage block."""
    chunks = streamed_turn(text=text, tool_calls=tool_calls, message_id=message_id)
    return chunks[:-1] + [chunks[-1].model_copy(update={"usage_metadata": usage})]


async def _wait_terminal(client: httpx.AsyncClient, run_id: str) -> dict:
    for _ in range(500):
        detail = (await client.get(f"/api/runs/{run_id}")).json()
        if detail["run"]["status"] in ("completed", "failed", "cancelled"):
            if not detail.get("active"):
                return detail["run"]
        await asyncio.sleep(0.01)
    raise AssertionError("run never reached a terminal status")


async def _events(client: httpx.AsyncClient, thread_id: str) -> list[dict]:
    return (await client.get(f"/api/threads/{thread_id}/events")).json()["events"]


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


async def test_single_profile_run_is_priced_and_cost_gated(api):
    """A depth-one profile chain rides the fallback wrapper like any
    other: the profile's prices reach the run's cost reporting (a numeric
    cost_usd instead of a silent None), and a thread cost ceiling stops
    the run at the turn boundary."""
    app, holder, db = api
    holder["model"] = StreamingFakeModel(
        turns=[
            _usage_turn(
                {"input_tokens": 500_000, "output_tokens": 0, "total_tokens": 500_000},
                "m1",
                tool_calls=[_call("c1", "read_file", path="README.md")],
            ),
            _usage_turn(
                {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                "m2",
                text="priced and done",
            ),
        ]
    )
    manager, client = await _client(app)
    try:
        made = await client.post("/api/models", json={
            "label": "Solo", "model": "solo-model", "base_url": "https://s/v1",
            "input_price_per_million": 11.0, "output_price_per_million": 1.0,
        })
        assert made.status_code == 201
        solo_id = made.json()["model"]["id"]
        await client.post(f"/api/models/{solo_id}/activate")

        run = await client.post(
            "/api/threads/t-solo/runs", json={"task": "price me"}
        )
        assert run.status_code == 201
        run_id = run.json()["run_id"]
        row = await _wait_terminal(client, run_id)
        assert row["status"] == "completed"
        completed = [
            e for e in await _events(client, "t-solo") if e["type"] == "run.completed"
        ][0]
        # 0.5M input tokens at $11/M prices exactly - not None
        assert completed["cost_usd"] == pytest.approx(5.5)
        assert completed["final_text"] == "priced and done"

        # the same profile under a $5 cost ceiling soft-stops mid-run
        await client.post("/api/threads", json={"thread_id": "t-gate"})
        put = await client.put("/api/threads/t-gate/budget", json={
            "max_total_tokens": None, "max_cost_usd": 5.0,
        })
        assert put.status_code == 200
        holder["model"] = StreamingFakeModel(
            turns=[
                _usage_turn(
                    {"input_tokens": 500_000, "output_tokens": 0, "total_tokens": 500_000},
                    "g1",
                    tool_calls=[_call("c2", "read_file", path="README.md")],
                ),
                _usage_turn(
                    {"input_tokens": 10, "output_tokens": 0, "total_tokens": 10},
                    "g2",
                    text="never reached",
                ),
            ]
        )
        gated = await client.post(
            "/api/threads/t-gate/runs", json={"task": "costly"}
        )
        assert gated.status_code == 201
        gated_row = await _wait_terminal(client, gated.json()["run_id"])
        assert gated_row["status"] == "completed"  # a soft stop, not a crash
        gated_completed = [
            e for e in await _events(client, "t-gate") if e["type"] == "run.completed"
        ][0]
        assert "token/cost budget" in gated_completed["final_text"]
        assert "5.0 USD" in gated_completed["final_text"]
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


class _HangingModel(BaseChatModel):
    """Never finishes streaming, so its run stays live until cancelled."""

    model_name: str = "hang-model"

    @property
    def _llm_type(self) -> str:
        return "hanging-fake"

    def bind_tools(self, tools, **kwargs):  # no-op: the run must hang, not fail
        return self

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        await asyncio.sleep(30)
        yield ChatGenerationChunk(message=AIMessageChunk(content=""))

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # pragma: no cover - abstract
        raise NotImplementedError("the hanging model only streams")


async def test_cancelled_run_reports_its_model_in_event_and_usage(api):
    """The terminal run.cancelled event carries the run's model id, and
    the usage endpoint groups the cancelled run under that model instead
    of "(unknown)"."""
    app, holder, db = api
    holder["model"] = _HangingModel()
    manager, client = await _client(app)
    try:
        run = await client.post(
            "/api/threads/t-cancel/runs", json={"task": "hang around"}
        )
        assert run.status_code == 201
        run_id = run.json()["run_id"]
        for _ in range(500):
            detail = (await client.get(f"/api/runs/{run_id}")).json()
            if detail["active"]:
                break
            await asyncio.sleep(0.01)
        cancelled = await client.post(
            f"/api/runs/{run_id}/cancel", json={"reason": "enough"}
        )
        assert cancelled.status_code == 200
        row = await _wait_terminal(client, run_id)
        assert row["status"] == "cancelled"

        events = await _events(client, "t-cancel")
        terminal = [e for e in events if e["type"] == "run.cancelled"][0]
        assert terminal["model"] == "hang-model"

        usage = (await client.get("/api/usage")).json()
        assert usage["by_model"]["hang-model"]["runs"] == 1
        assert "(unknown)" not in usage["by_model"]
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_put_double_null_clears_the_override(api):
    """A PUT of two nulls clears the stored override row entirely: the
    view reports a null budget, and the effective ceiling falls back to
    the global default."""
    app, holder, db = api
    manager, client = await _client(app)
    try:
        made = await client.post("/api/threads", json={"thread_id": "t-clear"})
        assert made.status_code == 201
        put = await client.put("/api/threads/t-clear/budget", json={
            "max_total_tokens": 900, "max_cost_usd": None,
        })
        assert put.status_code == 200

        await client.put("/api/settings", json={
            "budget": {"max_total_tokens": 500, "max_cost_usd": None},
        })
        cleared = await client.put("/api/threads/t-clear/budget", json={
            "max_total_tokens": None, "max_cost_usd": None,
        })
        assert cleared.status_code == 200
        assert cleared.json()["budget"] is None
        assert cleared.json()["effective"] == {
            "max_total_tokens": 500, "max_cost_usd": None,
        }

        view = (await client.get("/api/threads/t-clear/budget")).json()
        assert view["budget"] is None
        assert view["effective"]["max_total_tokens"] == 500

        # the row is gone, not an all-null leftover
        budgets = ThreadBudgetStore(db)
        try:
            assert budgets.get("t-clear") is None
        finally:
            budgets.close()
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_delete_budget_rekicks_capped_queue_rows(api):
    """A row capped by budget refusals is exposed as blocked in the queue
    view, and clearing the override through DELETE re-kicks it: the row
    dispatches into a run instead of staying skipped."""
    app, holder, db = api
    manager, client = await _client(app)
    try:
        await client.post("/api/threads", json={"thread_id": "t-rekick"})
        _seed_spend(db, "t-rekick", "t-rekick@seed", total_tokens=1000, cost=None)
        put = await client.put("/api/threads/t-rekick/budget", json={
            "max_total_tokens": 800, "max_cost_usd": None,
        })
        assert put.status_code == 200

        enq = await client.post("/api/threads/t-rekick/queue", json={"task": "waiting"})
        assert enq.status_code == 201
        item_id = enq.json()["item"]["item_id"]
        queue_manager = app.state.queue
        # the enqueue's own kick already refused once; two direct trigger
        # passes take the refusal count to its cap either way
        await queue_manager.dispatch("t-rekick")
        await queue_manager.dispatch("t-rekick")
        assert queue_manager.is_budget_blocked(item_id) is True
        view = (await client.get("/api/threads/t-rekick/queue")).json()
        assert view["items"][0]["item_id"] == item_id
        assert view["items"][0]["blocked"] is True

        holder["model"] = StreamingFakeModel(
            turns=[streamed_turn(text="finally running")]
        )
        deleted = await client.delete("/api/threads/t-rekick/budget")
        assert deleted.status_code == 200
        dispatched = await _wait_event(client, "t-rekick", "queue.dispatched")
        assert dispatched["item_id"] == item_id
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_poll_sourced_budget_refusals_do_not_fill_the_cap(tmp_path: Path):
    """Poll-triggered dispatch attempts still try the start but never
    count toward the budget-refusal cap: only real triggers fill it, so
    UI polling cannot starve a row of its auto-dispatch chances."""
    db = tmp_path / "mgr-poll.db"
    runner = RunRunner(db)
    store = TaskQueueStore(db)
    try:
        row = store.enqueue("t-poll", "waiting task", kind="after_run")
        starts: list[str] = []

        async def refused_start(thread_id, task, permission_mode, model_profile):
            starts.append(task)
            raise ThreadBudgetExceededError("over budget")

        manager = RunQueueManager(runner, refused_start)
        for _ in range(3):
            await manager.dispatch("t-poll", source="poll")
        assert starts == ["waiting task"] * 3  # every poll still tried
        assert manager.is_budget_blocked(row["item_id"]) is False

        await manager.dispatch("t-poll")  # trigger refusal 1
        await manager.dispatch("t-poll")  # trigger refusal 2 -> capped
        assert len(starts) == 5
        assert manager.is_budget_blocked(row["item_id"]) is True

        await manager.dispatch("t-poll")  # capped rows are skipped
        assert len(starts) == 5
    finally:
        store.close()
        await runner.aclose()
