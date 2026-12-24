"""Server-level M9 surface: settings, usage aggregation, static serving."""

from __future__ import annotations

from pathlib import Path

from alkaid.agent.events import EventStore, RunCompleted
from alkaid.agent.runner import RunRunner
from alkaid.server.app import create_app
from tests.graph.test_server_api import _client


async def test_record_cancelled_heals_half_finished_bookkeeping(tmp_path: Path):
    """The locked-mid-write state: outcome recorded, row still running."""
    runner = RunRunner(str(tmp_path / "heal.db"))
    try:
        runner._store.create_run("r-heal", "t-heal", "x")  # noqa: SLF001 - test seam
        runner._set_outcome("r-heal", {"run_id": "r-heal", "thread_id": "t-heal"})  # noqa: SLF001
        runner._record_cancelled("r-heal", "t-heal", "cancelled")  # noqa: SLF001
        assert runner.run_row("r-heal")["status"] == "cancelled"
        events = runner._store.events_for_run("r-heal")  # noqa: SLF001
        assert any(e["type"] == "run.cancelled" for e in events)
    finally:
        runner._store.close()  # noqa: SLF001


async def test_settings_roundtrip_and_masking(tmp_path: Path):
    app = create_app(db_path=tmp_path / "settings.db", workspace=str(tmp_path))
    manager, client = await _client(app)
    try:
        initial = await client.get("/api/settings")
        assert initial.status_code == 200
        assert initial.json()["settings"]["permission_mode"] == "default"

        bad = await client.put("/api/settings", json={"permission_mode": "plan"})
        assert bad.status_code == 422

        updated = await client.put(
            "/api/settings",
            json={"permission_mode": "yolo", "api_key": "sk-test-1234"},
        )
        assert updated.status_code == 200
        assert updated.json()["updated"] == ["api_key", "permission_mode"]

        after = await client.get("/api/settings")
        body = after.json()["settings"]
        assert body["permission_mode"] == "yolo"
        assert body["api_key_set"] is True
        assert body["api_key_tail"] == "1234"
        assert "sk-test" not in after.text

        missing = await client.put("/api/settings", json={"workspace": str(tmp_path / "nope")})
        assert missing.status_code == 400

        empty = await client.put("/api/settings", json={})
        assert empty.status_code == 422
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_permission_mode_default_comes_from_settings(tmp_path: Path):
    app = create_app(db_path=tmp_path / "mode.db", workspace=str(tmp_path))
    manager, client = await _client(app)
    try:
        await client.put("/api/settings", json={"permission_mode": "accept-edits"})
        # The stored default shows up as the effective mode; runs started
        # without an explicit mode inherit it.
        body = (await client.get("/api/settings")).json()
        assert body["settings"]["permission_mode"] == "accept-edits"
        assert body["overridden"] == ["permission_mode"]
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_usage_endpoint_aggregates_completed_runs(tmp_path: Path):
    app = create_app(db_path=tmp_path / "usage.db", workspace=str(tmp_path))
    manager, client = await _client(app)
    try:
        db = str(tmp_path / "usage.db")
        store = EventStore(db)
        try:
            for i, tid in enumerate(("t-u1", "t-u2")):
                store.append(RunCompleted(
                    run_id=f"r{i}", thread_id=tid,
                    message_count=1, duration_s=1.0, final_text="x",
                    usage={"input_tokens": 10 * (i + 1), "output_tokens": 5, "total_tokens": 15 * (i + 1)},
                ))
        finally:
            store.close()
        body = (await client.get("/api/usage")).json()
        totals = body["totals"]
        assert totals["completed_runs"] == 2
        assert totals["input_tokens"] == 30
        assert totals["total_tokens"] == 45
        assert {r["run_id"] for r in body["recent_runs"]} == {"r0", "r1"}
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_static_frontend_mounted_when_dist_exists(tmp_path: Path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>alkaid ui</html>", encoding="utf-8")
    served = create_app(db_path=tmp_path / "static.db", static_dist=dist)
    manager, client = await _client(served)
    try:
        page = await client.get("/")
        assert page.status_code == 200
        assert "alkaid ui" in page.text
        health = await client.get("/api/health")
        assert health.json() == {"ok": True}
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_startup_reap_marks_orphans_cancelled(tmp_path: Path):
    db = tmp_path / "reap.db"
    app = create_app(db_path=db, workspace=str(tmp_path))
    # Seed two rows the way a dead process would leave them: one running,
    # one already terminal - plus one awaiting approval.
    store = EventStore(str(db))
    store.create_run("orphan-run", "t1", "x")
    store.create_run("done-run", "t1", "y")
    store.set_run_status("done-run", "completed")
    store.create_run("waiting-run", "t2", "z")
    store.set_run_status("waiting-run", "awaiting_approval")
    store.close()

    manager, client = await _client(app)  # lifespan reaps on entry
    try:
        for run_id, expected in (
            ("orphan-run", "cancelled"),
            ("waiting-run", "cancelled"),
            ("done-run", "completed"),
        ):
            detail = await client.get(f"/api/runs/{run_id}")
            assert detail.status_code == 200
            body = detail.json()
            assert body["run"]["status"] == expected
            assert body["active"] is False
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_run_detail_active_and_cancel_survives_recorder_failure(
    tmp_path: Path, monkeypatch
):
    import time as time_mod

    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class _SlowModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "slow"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            time_mod.sleep(1.0)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="done"))])

    app = create_app(db_path=tmp_path / "active.db", workspace=str(tmp_path))
    monkeypatch.setattr("alkaid.server.app.build_chat_model", lambda s=None: _SlowModel())
    manager, client = await _client(app)
    try:
        started = await client.post("/api/threads/t-live/runs", json={"task": "slow"})
        assert started.status_code == 201
        run_id = started.json()["run_id"]

        live = (await client.get(f"/api/runs/{run_id}")).json()
        assert live["run"]["status"] == "running"
        assert live["active"] is True

        # A failing fallback recorder (the lock scenario) must not fail
        # the cancel request itself.
        def boom(run_id, thread_id, reason):
            raise RuntimeError("database is locked")

        app.state.runner._record_cancelled = boom  # noqa: SLF001 - test seam
        cancelled = await client.post(f"/api/runs/{run_id}/cancel", json={})
        assert cancelled.status_code == 200
        assert cancelled.json() == {"cancelled": True}
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_no_static_mount_leaves_root_unclaimed(tmp_path: Path):
    app = create_app(db_path=tmp_path / "bare.db", workspace=str(tmp_path))
    manager, client = await _client(app)
    try:
        root = await client.get("/")
        assert root.status_code == 404
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_model_profiles_crud_activation_and_run_resolution(
    tmp_path: Path, monkeypatch
):
    app = create_app(db_path=tmp_path / "models.db", workspace=str(tmp_path))
    manager, client = await _client(app)
    try:
        made = await client.post("/api/models", json={
            "label": "DeepSeek V3", "model": "deepseek-chat",
            "base_url": "https://api.deepseek.com/v1", "api_key": "sk-ds-9876",
        })
        assert made.status_code == 201
        profile = made.json()["model"]
        assert profile["id"] == "deepseek-v3"
        assert profile["api_key_set"] is True and "api_key" not in profile

        bad = await client.post("/api/models", json={
            "label": "x", "model": "m", "base_url": "ftp://nope",
        })
        assert bad.status_code == 422

        clash = await client.post("/api/models", json={
            "label": "DeepSeek V3", "model": "deepseek-reasoner",
            "base_url": "https://api.deepseek.com/v1",
        })
        assert clash.status_code == 201
        assert clash.json()["model"]["id"] == "deepseek-v3-2"

        activated = await client.post("/api/models/deepseek-v3/activate")
        assert activated.json() == {"active": "deepseek-v3"}
        listed = (await client.get("/api/models")).json()
        assert listed["active"] == "deepseek-v3"
        assert {m["id"] for m in listed["models"]} >= {"deepseek-v3", "deepseek-v3-2"}

        # An unknown explicit profile on a run is a 404, not a silent fallback.
        missing = await client.post(
            "/api/threads/t-models/runs",
            json={"task": "hi", "model_profile": "ghost"},
        )
        assert missing.status_code == 404

        # The run-level resolution: activated profile wins over environment.
        from langchain_core.messages import AIMessage
        from tests.graph.fakes import FakeToolCallingModel

        captured = []

        def fake_build(settings=None):
            captured.append(settings)
            return FakeToolCallingModel(responses=[AIMessage(content="ok")])

        monkeypatch.setattr("alkaid.server.app.build_chat_model", fake_build)
        run = await client.post(
            "/api/threads/t-models/runs", json={"task": "hi"},
        )
        assert run.status_code == 201
        assert captured, "model was never built"
        assert captured[0].model == "deepseek-chat"
        assert captured[0].base_url == "https://api.deepseek.com/v1"
        assert captured[0].api_key == "sk-ds-9876"

        # Per-run explicit profile beats the activated one.
        captured.clear()
        run2 = await client.post(
            "/api/threads/t-models-2/runs",
            json={"task": "hi", "model_profile": "deepseek-v3-2"},
        )
        assert run2.status_code == 201
        assert captured[0].model == "deepseek-reasoner"

        # Deleting the active profile clears the activation.
        removed = await client.delete("/api/models/deepseek-v3")
        assert removed.status_code == 200
        assert (await client.get("/api/models")).json()["active"] is None
        unknown = await client.delete("/api/models/deepseek-v3")
        assert unknown.status_code == 404
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)
