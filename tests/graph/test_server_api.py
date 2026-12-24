"""The API server over the runner: runs, threads, SSE, approval, cancel.

The application is driven through its ASGI interface with the lifespan
running, a streaming fake model injected through the construction seam,
and a real temporary database - the same durability the curl smoke test
exercises, asserted at the HTTP boundary.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from alkaid.server.app import create_app
from fakes import StreamingFakeModel, streamed_turn


def _call(call_id: str, name: str, **args: object) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


@pytest.fixture
def api(workspace: Path, tmp_path: Path, monkeypatch):
    """A lifespan-running app + client bound to a scratch database."""
    db = tmp_path / "api.db"
    app = create_app(db_path=db, workspace=str(workspace))

    holder = {"model": None}

    def fake_build(settings=None):
        return holder["model"]

    monkeypatch.setattr("alkaid.server.app.build_chat_model", fake_build)

    class _Client:
        model = holder

    return app, holder


async def _client(app):
    manager = app.router.lifespan_context(app)
    await manager.__aenter__()
    transport = httpx.ASGITransport(app=app)
    client = httpx.AsyncClient(transport=transport, base_url="http://testserver")
    return manager, client


async def _wait_terminal(client: httpx.AsyncClient, thread_id: str, run_id: str):
    for _ in range(500):
        row = (await client.get(f"/api/runs/{run_id}")).json()["run"]
        if row["status"] in ("completed", "failed", "cancelled"):
            return row
        await asyncio.sleep(0.01)
    raise AssertionError("run never reached a terminal status")


async def test_health_threads_create_and_list(api):
    app, holder = api
    manager, client = await _client(app)
    try:
        assert (await client.get("/api/health")).json() == {"ok": True}

        made = await client.post("/api/threads", json={"title": "scratch"})
        assert made.status_code == 201
        thread_id = made.json()["thread_id"]

        listed = (await client.get("/api/threads")).json()["threads"]
        assert any(t["thread_id"] == thread_id for t in listed)
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_blank_project_creates_folder_and_registers_its_first_thread(api, tmp_path: Path):
    app, holder = api
    manager, client = await _client(app)
    try:
        made = await client.post(
            "/api/projects",
            json={"name": "new-project", "parent_path": str(tmp_path)},
        )
        assert made.status_code == 201
        workspace = Path(made.json()["workspace"])
        assert workspace == tmp_path / "new-project"
        assert workspace.is_dir()

        thread = await client.post(
            "/api/threads",
            json={"workspace": str(workspace), "title": "新会话"},
        )
        assert thread.status_code == 201
        assert thread.json()["workspace"] == str(workspace)

        duplicate = await client.post(
            "/api/projects",
            json={"name": "new-project", "parent_path": str(tmp_path)},
        )
        assert duplicate.status_code == 409

        bad_name = await client.post(
            "/api/projects",
            json={"name": "../escape", "parent_path": str(tmp_path)},
        )
        assert bad_name.status_code == 422

        missing_parent = await client.post(
            "/api/projects",
            json={"name": "other", "parent_path": str(tmp_path / "missing")},
        )
        assert missing_parent.status_code == 400

        missing_workspace = await client.post(
            "/api/threads",
            json={"workspace": str(tmp_path / "missing")},
        )
        assert missing_workspace.status_code == 400
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_native_folder_picker_returns_selection_or_cancellation(api, monkeypatch):
    app, holder = api
    manager, client = await _client(app)
    try:
        monkeypatch.setattr("alkaid.server.app.pick_native_folder", lambda initial: initial)
        selected = await client.post(
            "/api/system/pick-folder", json={"initial_path": "E:/selected"}
        )
        assert selected.status_code == 200
        assert selected.json() == {"workspace": "E:/selected"}

        monkeypatch.setattr("alkaid.server.app.pick_native_folder", lambda initial: None)
        cancelled = await client.post("/api/system/pick-folder", json={})
        assert cancelled.status_code == 200
        assert cancelled.json() == {"workspace": None}
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_delete_project_removes_threads_but_preserves_files(api, tmp_path: Path):
    app, holder = api
    own = tmp_path / "project-to-remove"
    own.mkdir()
    marker = own / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    manager, client = await _client(app)
    try:
        for title in ("one", "two"):
            made = await client.post(
                "/api/threads", json={"workspace": str(own), "title": title}
            )
            assert made.status_code == 201

        removed = await client.delete("/api/projects", params={"workspace": str(own)})
        assert removed.status_code == 200
        assert removed.json()["removed"] == 2
        assert marker.read_text(encoding="utf-8") == "keep"
        listed = (await client.get("/api/threads")).json()["threads"]
        assert all(thread["workspace"] != str(own) for thread in listed)
        assert (await client.delete("/api/projects", params={"workspace": str(own)})).status_code == 404
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_run_lifecycle_with_events_and_concurrency_guard(api):
    app, holder = api
    holder["model"] = StreamingFakeModel(
        turns=[
            streamed_turn(
                thinking="plan",
                tool_calls=[_call("c1", "write_file", path="note.txt", content="hi\n")],
            ),
            streamed_turn(text="done"),
        ]
    )
    manager, client = await _client(app)
    try:
        started = await client.post(
            "/api/threads/t-api/runs",
            json={"task": "write it", "permission_mode": "accept-edits"},
        )
        assert started.status_code == 201
        run_id = started.json()["run_id"]

        clash = await client.post(
            "/api/threads/t-api/runs", json={"task": "too soon"}
        )
        assert clash.status_code == 409

        row = await _wait_terminal(client, "t-api", run_id)
        assert row["status"] == "completed"

        history = (
            await client.get("/api/threads/t-api/events", params={"after": 0})
        ).json()
        types = [e["type"] for e in history["events"]]
        assert types[0] == "run.started" and types[-1] == "run.completed"
        assert "message.delta" in types and "tool.output" in types
        assert "file.changed" in types
        assert history["next_cursor"] == history["events"][-1]["seq"]

        # reconnect returns only the tail
        tail = (
            await client.get(
                "/api/threads/t-api/events", params={"after": history["next_cursor"] - 1}
            )
        ).json()
        assert len(tail["events"]) == 1
        assert tail["events"][0]["type"] == "run.completed"
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_approval_round_trip_over_http(api, workspace: Path):
    app, holder = api
    holder["model"] = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[_call("c9", "write_file", path="ok.txt", content="ok\n")]
            ),
            streamed_turn(text="written"),
        ]
    )
    manager, client = await _client(app)
    try:
        run_id = (
            await client.post(
                "/api/threads/t-approve/runs",
                json={"task": "needs approval", "permission_mode": "default"},
            )
        ).json()["run_id"]

        asked = None
        for _ in range(500):
            events = (
                await client.get("/api/threads/t-approve/events")
            ).json()["events"]
            asked = [e for e in events if e["type"] == "approval.required"]
            if asked:
                break
            await asyncio.sleep(0.01)
        assert asked, "the approval ask must surface as an event"
        assert asked[0]["calls"][0]["tool_call_id"] == "c9"
        assert not (workspace / "ok.txt").exists()

        answered = await client.post(
            f"/api/runs/{run_id}/approval",
            json={"decisions": [{"tool_call_id": "c9", "decision": "allow"}]},
        )
        assert answered.status_code == 200

        row = await _wait_terminal(client, "t-approve", run_id)
        assert row["status"] == "completed"
        assert (workspace / "ok.txt").read_text(encoding="utf-8") == "ok\n"

        stale = await client.post(
            f"/api/runs/{run_id}/approval", json={"decisions": []}
        )
        assert stale.status_code == 409
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_sse_stream_delivers_events_in_order(api):
    app, holder = api
    holder["model"] = StreamingFakeModel(turns=[streamed_turn(text="quick")])
    manager, client = await _client(app)
    try:
        run_id = (
            await client.post(
                "/api/threads/t-sse/runs",
                json={"task": "sse", "permission_mode": "yolo"},
            )
        ).json()["run_id"]
        await _wait_terminal(client, "t-sse", run_id)

        events: list[dict] = []
        async with client.stream("GET", f"/api/runs/{run_id}/events") as response:
            assert response.status_code == 200
            assert "text/event-stream" in response.headers["content-type"]
            name, data = None, None
            async for line in response.aiter_lines():
                if line.startswith("event:"):
                    name = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    data = line.split(":", 1)[1].strip()
                elif not line and name is not None:
                    events.append({"type": name, "payload": json.loads(data)})
                    name, data = None, None
                    if len(events) >= 3:
                        break
        assert events[0]["type"] == "run.started"
        seqs = [e["payload"]["seq"] for e in events]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_cancel_of_waiting_run_and_unknown_run_404(api, workspace: Path):
    app, holder = api
    holder["model"] = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[_call("cx", "write_file", path="x.txt", content="x\n")]
            )
        ]
    )
    manager, client = await _client(app)
    try:
        assert (await client.get("/api/runs/nope")).status_code == 404
        assert (await client.get("/api/runs/nope/events")).status_code == 404

        run_id = (
            await client.post(
                "/api/threads/t-cancel/runs",
                json={"task": "will wait", "permission_mode": "default"},
            )
        ).json()["run_id"]
        for _ in range(500):
            events = (
                await client.get("/api/threads/t-cancel/events")
            ).json()["events"]
            if any(e["type"] == "approval.required" for e in events):
                break
            await asyncio.sleep(0.01)

        cancelled = await client.post(
            f"/api/runs/{run_id}/cancel", json={"reason": "changed my mind"}
        )
        assert cancelled.status_code == 200
        row = await _wait_terminal(client, "t-cancel", run_id)
        assert row["status"] == "cancelled"
        events = (
            await client.get("/api/threads/t-cancel/events")
        ).json()["events"]
        assert events[-1]["type"] == "run.cancelled"
        assert not (workspace / "x.txt").exists()

        again = await client.post(f"/api/runs/{run_id}/cancel", json={})
        assert again.status_code == 409
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_delete_guards_active_runs_and_unknown_threads(api):
    app, holder = api
    holder["model"] = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[_call("cd", "write_file", path="d.txt", content="d\n")]
            )
        ]
    )
    manager, client = await _client(app)
    try:
        assert (await client.delete("/api/threads/nope")).status_code == 404

        await client.post(
            "/api/threads/t-del/runs",
            json={"task": "will wait", "permission_mode": "default"},
        )
        clash = await client.delete("/api/threads/t-del")
        assert clash.status_code == 409
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_invalid_inputs_are_rejected(api):
    app, holder = api
    manager, client = await _client(app)
    try:
        bad_mode = await client.post(
            "/api/threads/t-x/runs",
            json={"task": "hi", "permission_mode": "yolo-please"},
        )
        assert bad_mode.status_code == 422

        bad_thread = await client.post(
            "/api/threads", json={"thread_id": "has/slash"}
        )
        assert bad_thread.status_code == 422
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_thread_runs_inside_its_registered_workspace(api, tmp_path: Path):
    app, holder = api
    own = tmp_path / "own-ws"
    own.mkdir()
    (own / "README.md").write_bytes(b"own\n")
    holder["model"] = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[_call("cw", "write_file", path="w.txt", content="w\n")]
            ),
            streamed_turn(text="done"),
        ]
    )
    manager, client = await _client(app)
    try:
        made = await client.post(
            "/api/threads", json={"workspace": str(own), "title": "own"}
        )
        assert made.status_code == 201
        tid = made.json()["thread_id"]
        run_id = (
            await client.post(
                f"/api/threads/{tid}/runs",
                json={"task": "write here", "permission_mode": "accept-edits"},
            )
        ).json()["run_id"]
        await _wait_terminal(client, tid, run_id)
        assert (own / "w.txt").exists()
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)
