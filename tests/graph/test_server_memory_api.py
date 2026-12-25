"""The memory management REST surface over a real scratch database.

Every test drives the HTTP boundary only: items are seeded through the
endpoints (or the store, when a row must exist that the endpoints would
refuse), and assertions read back through GET or the store directly.
"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any, ClassVar

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from alkaid.agent.memory import USER_NAMESPACE, project_namespace
from alkaid.agent.runner import RunRunner
from alkaid.runtime.storage import open_store
from alkaid.server.app import create_app


@pytest.fixture
def api(workspace: Path, tmp_path: Path):
    """A lifespan-running app bound to a scratch database."""
    db = tmp_path / "memory-api.db"
    app = create_app(db_path=db, workspace=str(workspace))
    return app, db, str(workspace)


async def _client(app):
    manager = app.router.lifespan_context(app)
    await manager.__aenter__()
    transport = httpx.ASGITransport(app=app)
    client = httpx.AsyncClient(transport=transport, base_url="http://testserver")
    return manager, client


async def test_memory_crud_roundtrip(api):
    app, db, _ = api
    manager, client = await _client(app)
    try:
        made = await client.post(
            "/api/memory", json={"scope": "user", "key": "lang", "content": "回复用中文"}
        )
        assert made.status_code == 201

        listed = (await client.get("/api/memory", params={"scope": "user"})).json()
        assert listed["count"] == 1
        first = listed["items"][0]
        assert first["key"] == "lang"
        assert first["content"] == "回复用中文"
        assert first["first_written"] is not None
        assert first["sensitive"] is None
        assert first["expired"] is False

        edited = await client.put(
            "/api/memory", json={"scope": "user", "key": "lang", "content": "replies in English"}
        )
        assert edited.status_code == 200
        after = (await client.get("/api/memory", params={"scope": "user"})).json()["items"][0]
        assert after["content"] == "replies in English"
        assert after["first_written"] == first["first_written"], "edit must keep first_written"

        removed = await client.delete(
            "/api/memory", params={"scope": "user", "key": "lang"}
        )
        assert removed.status_code == 200
        assert (await client.get("/api/memory", params={"scope": "user"})).json()["count"] == 0
        assert (
            await client.delete("/api/memory", params={"scope": "user", "key": "lang"})
        ).status_code == 404
        assert (
            await client.put(
                "/api/memory", json={"scope": "user", "key": "lang", "content": "x"}
            )
        ).status_code == 404
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_memory_purge_all_clears_both_tiers(api):
    app, db, workspace = api
    manager, client = await _client(app)
    try:
        for body in (
            {"scope": "user", "key": "u1", "content": "global fact"},
            {"scope": "project", "key": "p1", "content": "workspace fact", "workspace": workspace},
        ):
            assert (await client.post("/api/memory", json=body)).status_code == 201

        purged = await client.delete(
            "/api/memory/all", params={"scope": "both", "workspace": workspace}
        )
        assert purged.status_code == 200
        assert purged.json()["purged"] == 2
        assert (
            await client.get("/api/memory", params={"scope": "user"})
        ).json()["count"] == 0
        assert (
            await client.get(
                "/api/memory", params={"scope": "project", "workspace": workspace}
            )
        ).json()["count"] == 0

        async with open_store(db) as store:
            assert await store.aget(USER_NAMESPACE, "u1") is None
            assert await store.aget(project_namespace(workspace), "p1") is None
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_memory_writes_reject_sensitive_content(api):
    app, db, _ = api
    manager, client = await _client(app)
    try:
        refused = await client.post(
            "/api/memory",
            json={"scope": "user", "key": "creds", "content": "key is AKIAIOSFODNN7EXAMPLE"},
        )
        assert refused.status_code == 400
        assert "sensitive" in refused.json()["detail"]
        async with open_store(db) as store:
            assert await store.aget(USER_NAMESPACE, "creds") is None

        assert (
            await client.post(
                "/api/memory", json={"scope": "user", "key": "lang", "content": "回复用中文"}
            )
        ).status_code == 201
        edited = await client.put(
            "/api/memory",
            json={"scope": "user", "key": "lang", "content": "sk-abcdefghijklmnopqrstuvwxyz"},
        )
        assert edited.status_code == 400
        async with open_store(db) as store:
            stored = await store.aget(USER_NAMESPACE, "lang")
            assert stored is not None
            assert stored.value["content"] == "回复用中文", "a refusal must not touch the row"

        bad_key = await client.post(
            "/api/memory", json={"scope": "user", "key": "bad key!", "content": "fine"}
        )
        assert bad_key.status_code == 422
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_memory_list_flags_and_pagination(api):
    app, db, workspace = api
    manager, client = await _client(app)
    try:
        # A TTL makes the age of one row visible as the expired flag.
        assert (
            await client.put("/api/settings", json={"memory_ttl_days": 30})
        ).status_code == 200
        async with open_store(db) as store:
            await store.aput(USER_NAMESPACE, "leaked", {"content": "api_key: 0123456789abcdef"})
            await store.aput(USER_NAMESPACE, "aged", {"content": "an old but clean fact"})
            await store.aput(USER_NAMESPACE, "aged-copy", {"content": "an old but clean fact"})
        conn = sqlite3.connect(db)
        try:
            # Distinct old timestamps keep the newest-first listing order
            # deterministic between the two same-content rows.
            conn.execute(
                "UPDATE store SET updated_at = '2020-01-02 00:00:00' WHERE key = 'aged'"
            )
            conn.execute(
                "UPDATE store SET updated_at = '2020-01-01 00:00:00' WHERE key = 'aged-copy'"
            )
            conn.commit()
        finally:
            conn.close()

        listed = (await client.get("/api/memory", params={"scope": "user"})).json()
        by_key = {item["key"]: item for item in listed["items"]}
        assert by_key["leaked"]["sensitive"] == "credential_assignment"
        assert by_key["leaked"]["expired"] is False
        assert by_key["aged"]["sensitive"] is None
        assert by_key["aged"]["expired"] is True
        assert by_key["aged"]["duplicates"] == 1
        assert by_key["aged-copy"]["duplicates"] == 1

        # Offset pagination over the same newest-first ordering.
        page_one = (
            await client.get("/api/memory", params={"scope": "user", "limit": 2, "offset": 0})
        ).json()
        page_two = (
            await client.get("/api/memory", params={"scope": "user", "limit": 2, "offset": 2})
        ).json()
        assert page_one["count"] == 2
        assert [item["key"] for item in page_one["items"]] == ["leaked", "aged"]
        assert page_two["count"] == 1
        assert page_two["items"][0]["key"] == "aged-copy"

        assert (
            await client.get("/api/memory", params={"scope": "both"})
        ).status_code == 422
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_memory_ttl_settings_validation(api):
    app, db, _ = api
    manager, client = await _client(app)
    try:
        for bad in (0, -3, "soon"):
            refused = await client.put("/api/settings", json={"memory_ttl_days": bad})
            assert refused.status_code == 422, bad

        accepted = await client.put("/api/settings", json={"memory_ttl_days": 30})
        assert accepted.status_code == 200
        assert "memory_ttl_days" in accepted.json()["updated"]
        shown = (await client.get("/api/settings")).json()
        assert shown["settings"]["memory_ttl_days"] == 30
        assert "memory_ttl_days" in shown["overridden"]

        cleared = await client.put("/api/settings", json={"memory_ttl_days": None})
        assert cleared.status_code == 200
        assert (await client.get("/api/settings")).json()["settings"]["memory_ttl_days"] is None
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_memory_writes_reject_credential_shaped_keys(api):
    """The management surface screens the key with the same pattern as
    the content: a key rides the run-start snapshot into every system
    prompt, so a credential-shaped one is refused with 422."""
    app, db, _ = api
    manager, client = await _client(app)
    try:
        refused = await client.post(
            "/api/memory",
            json={"scope": "user", "key": "sk-abcdefgh1234", "content": "innocuous"},
        )
        assert refused.status_code == 422
        assert "sensitive" in refused.json()["detail"]
        async with open_store(db) as store:
            assert await store.aget(USER_NAMESPACE, "sk-abcdefgh1234") is None
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_project_scope_requires_an_explicit_workspace(tmp_path: Path):
    """A project-tier call without a workspace answers 422 - never a
    silent fallback to the app's default workspace, whose tier the
    caller cannot see. The 'clear both' shape is the sharpest case: it
    must not empty an invisible tier."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    other = tmp_path / "other-default"
    other.mkdir()
    (other / "marker.txt").write_text("x", encoding="utf-8")
    db = tmp_path / "fallback.db"
    app = create_app(db_path=db, workspace=str(other))
    manager, client = await _client(app)
    try:
        async with open_store(db) as store:
            await store.aput(project_namespace(str(other)), "hidden", {"content": "default-tier"})
        # every project-tier shape without a workspace refuses
        assert (
            await client.post(
                "/api/memory", json={"scope": "project", "key": "k", "content": "x"}
            )
        ).status_code == 422
        assert (
            await client.put(
                "/api/memory", json={"scope": "project", "key": "k", "content": "x"}
            )
        ).status_code == 422
        assert (
            await client.delete("/api/memory", params={"scope": "project", "key": "k"})
        ).status_code == 422
        assert (
            await client.get("/api/memory", params={"scope": "project"})
        ).status_code == 422
        assert (
            await client.delete("/api/memory/all", params={"scope": "project"})
        ).status_code == 422
        refused_both = await client.delete("/api/memory/all", params={"scope": "both"})
        assert refused_both.status_code == 422
        # the invisible default-workspace tier survived every refusal
        async with open_store(db) as store:
            assert await store.aget(project_namespace(str(other)), "hidden") is not None
        # with an explicit workspace the same calls work
        assert (
            await client.post(
                "/api/memory",
                json={"scope": "project", "key": "k", "content": "x", "workspace": str(workspace)},
            )
        ).status_code == 201
        listed = await client.get(
            "/api/memory", params={"scope": "project", "workspace": str(workspace)}
        )
        assert listed.status_code == 200
        assert listed.json()["count"] == 1
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


class _PromptCaptureModel(BaseChatModel):
    """Records every prompt it is given and answers plainly."""

    captured: ClassVar[list[list[AnyMessage]]] = []

    @property
    def _llm_type(self) -> str:
        return "prompt-capture"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_PromptCaptureModel":
        return self

    def _generate(
        self, messages: list[AnyMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        _PromptCaptureModel.captured.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])


async def _run_and_wait(client, thread_id: str) -> None:
    """Start one run on a fresh thread and wait for it to go terminal."""
    created = await client.post(
        f"/api/threads/{thread_id}/runs", json={"task": "hi", "permission_mode": "yolo"}
    )
    assert created.status_code == 201, created.text
    run_id = created.json()["run_id"]
    for _ in range(500):
        row = (await client.get(f"/api/runs/{run_id}")).json()["run"]
        if row["status"] in ("completed", "failed", "cancelled", "refused"):
            assert row["status"] == "completed", row
            return
        await asyncio.sleep(0.01)
    raise AssertionError("run never reached a terminal status")


async def test_memory_ttl_wiring_reaches_run_snapshots(api, monkeypatch):
    """The TTL rides runs on both wiring paths: the settings endpoint
    hot-pushes new values to the live runner, and a runner constructed
    later reads the stored value - and the run-start memory snapshot
    follows, hiding aged items only while a TTL is in force."""
    app, db, workspace = api
    monkeypatch.setattr(
        "alkaid.server.app.build_chat_model", lambda settings=None: _PromptCaptureModel()
    )
    manager, client = await _client(app)
    try:
        async with open_store(db) as store:
            await store.aput(USER_NAMESPACE, "fresh", {"content": "fresh fact"})
            await store.aput(USER_NAMESPACE, "aged", {"content": "aged fact"})
        conn = sqlite3.connect(db)
        try:
            conn.execute("UPDATE store SET updated_at = '2020-01-01 00:00:00' WHERE key = 'aged'")
            conn.commit()
        finally:
            conn.close()

        # hot push: the endpoint's value reaches the live runner at once
        assert (
            await client.put("/api/settings", json={"memory_ttl_days": 30})
        ).status_code == 200
        assert app.state.runner._memory_ttl_days == 30

        _PromptCaptureModel.captured.clear()
        await _run_and_wait(client, "ttl-thread-1")
        blocks = [str(m.content) for m in _PromptCaptureModel.captured[0]]
        assert any("fresh fact" in content for content in blocks)
        assert not any("aged fact" in content for content in blocks), "TTL must hide aged items"

        # construction-time read: a fresh runner over the same database
        # picks the stored TTL up without any settings call
        late_runner = RunRunner(db)
        try:
            assert late_runner._memory_ttl_days == 30
        finally:
            await late_runner.aclose()

        # an explicit null disables expiry again and the next run's
        # snapshot sees the aged item once more
        assert (
            await client.put("/api/settings", json={"memory_ttl_days": None})
        ).status_code == 200
        assert app.state.runner._memory_ttl_days is None
        _PromptCaptureModel.captured.clear()
        await _run_and_wait(client, "ttl-thread-2")
        blocks = [str(m.content) for m in _PromptCaptureModel.captured[0]]
        assert any("aged fact" in content for content in blocks)
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)
