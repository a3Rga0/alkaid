"""The API server over the runner: runs, threads, SSE, approval, cancel.

The application is driven through its ASGI interface with the lifespan
running, a streaming fake model injected through the construction seam,
and a real temporary database - the same durability the curl smoke test
exercises, asserted at the HTTP boundary.
"""

from __future__ import annotations

import asyncio
import json
import os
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
    row = None
    for _ in range(500):
        row = (await client.get(f"/api/runs/{run_id}")).json()["run"]
        if row["status"] in ("completed", "failed", "cancelled"):
            break
        await asyncio.sleep(0.01)
    else:
        raise AssertionError("run never reached a terminal status")
    # The row turns terminal while the driving task is still in its
    # teardown; guards keyed on live runs (delete, restore) must wait for
    # that to finish before they can pass.
    for _ in range(500):
        if not (await client.get(f"/api/runs/{run_id}")).json().get("active"):
            return row
        await asyncio.sleep(0.01)
    raise AssertionError("run never finished tearing down")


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


@pytest.mark.skipif(os.name != "nt", reason="terminal tasks target PowerShell")
async def test_task_endpoints_output_cursor_and_stop(api, workspace: Path):
    """The task REST surface: list, incremental output reads with cursors,
    human stops, and honest 404/409/422 refusals."""
    app, holder = api
    manager, client = await _client(app)
    try:
        runner = app.state.runner
        record = await runner.terminals.start(
            workspace,
            "Write-Output 'hello task'; Start-Sleep -Seconds 30",
            name="demo",
        )
        task_id = record.task_id

        listed = (await client.get("/api/threads/t-tasks/tasks")).json()["tasks"]
        match = [t for t in listed if t["task_id"] == task_id]
        assert match and match[0]["status"] == "running"
        assert match[0]["name"] == "demo"

        first = None
        for _ in range(300):
            first = (
                await client.get(f"/api/threads/t-tasks/tasks/{task_id}/output")
            ).json()
            if "hello task" in first["output"]:
                break
            await asyncio.sleep(0.05)
        assert first is not None and "hello task" in first["output"]
        assert first["status"] == "running" and first["next_cursor"] > 0
        again = (
            await client.get(
                f"/api/threads/t-tasks/tasks/{task_id}/output",
                params={"after": first["next_cursor"]},
            )
        ).json()
        assert again["output"] == ""  # the increment past the cursor is empty
        assert again["next_cursor"] == first["next_cursor"]

        assert (await client.get("/api/threads/t-tasks/tasks/nope/output")).status_code == 404
        bad_stream = await client.get(
            f"/api/threads/t-tasks/tasks/{task_id}/output", params={"stream": "stdin"}
        )
        assert bad_stream.status_code == 422
        assert (await client.post("/api/threads/t-tasks/tasks/nope/stop")).status_code == 404

        stopped = await client.post(f"/api/threads/t-tasks/tasks/{task_id}/stop")
        assert stopped.status_code == 200
        assert stopped.json()["status"] == "stopped"
        listed = (await client.get("/api/threads/t-tasks/tasks")).json()["tasks"]
        row = next(t for t in listed if t["task_id"] == task_id)
        assert row["status"] == "stopped"
        again_stop = await client.post(f"/api/threads/t-tasks/tasks/{task_id}/stop")
        assert again_stop.status_code == 409
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


@pytest.mark.skipif(os.name != "nt", reason="terminal tasks target PowerShell")
async def test_task_workspace_scoping_and_project_removal_guard(
    api, workspace: Path, tmp_path: Path
):
    """Tasks are workspace-scoped at the boundary, a live task blocks
    project removal, and a removed project leaves no task rows behind."""
    app, holder = api
    manager, client = await _client(app)
    try:
        runner = app.state.runner
        record = await runner.terminals.start(workspace, "Start-Sleep -Seconds 30")

        proj = tmp_path / "task-proj"
        proj.mkdir()
        made = await client.post("/api/threads", json={"workspace": str(proj), "title": "p"})
        assert made.status_code == 201
        tid = made.json()["thread_id"]

        # the default-workspace task is invisible through the project thread
        assert (
            await client.get(f"/api/threads/{tid}/tasks/{record.task_id}/output")
        ).status_code == 404
        assert (
            await client.post(f"/api/threads/{tid}/tasks/{record.task_id}/stop")
        ).status_code == 404
        assert (await client.get(f"/api/threads/{tid}/tasks")).json()["tasks"] == []

        blocker = await runner.terminals.start(proj, "Start-Sleep -Seconds 30", name="blocker")
        clash = await client.delete("/api/projects", params={"workspace": str(proj)})
        assert clash.status_code == 409

        stopped = await client.post(f"/api/threads/{tid}/tasks/{blocker.task_id}/stop")
        assert stopped.status_code == 200
        removed = await client.delete("/api/projects", params={"workspace": str(proj)})
        assert removed.status_code == 200
        assert removed.json()["tasks_cleared"] == 1

        # a fresh thread in the same workspace starts with no task history
        recheck = await client.post("/api/threads", json={"workspace": str(proj), "title": "re"})
        assert recheck.status_code == 201
        after = (
            await client.get(f"/api/threads/{recheck.json()['thread_id']}/tasks")
        ).json()["tasks"]
        assert after == []
        # while the default workspace's task survived untouched
        kept = (await client.get("/api/threads/t-tasks/tasks")).json()["tasks"]
        assert any(t["task_id"] == record.task_id for t in kept)
        await runner.terminals.stop(record.task_id)
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def _run_to_completion(client, holder, thread_id: str, model) -> str:
    """Post one run under the given model and wait it out; returns run_id."""
    holder["model"] = model
    run_id = (
        await client.post(
            f"/api/threads/{thread_id}/runs",
            json={"task": "snapshot seed", "permission_mode": "yolo"},
        )
    ).json()["run_id"]
    row = await _wait_terminal(client, thread_id, run_id)
    assert row["status"] == "completed"
    return run_id


async def test_snapshot_endpoints_guards_and_cascade(api, workspace: Path, tmp_path: Path):
    """The snapshot REST surface: listing after a run, honest 404/409/400
    refusals for every guard, and the thread-removal cascade."""
    app, holder = api
    manager, client = await _client(app)
    try:
        tid = "t-snap"
        run_id = await _run_to_completion(
            client,
            holder,
            tid,
            StreamingFakeModel(turns=[streamed_turn(text="done", message_id="m-seed")]),
        )

        listed = (await client.get(f"/api/threads/{tid}/snapshots")).json()["snapshots"]
        assert len(listed) == 1
        snap = listed[0]
        assert snap["snapshot_id"] == f"snap-{run_id}"
        assert snap["run_id"] == run_id
        assert snap["restorable"] is True
        assert snap["file_count"] >= 1

        snapshot_id = snap["snapshot_id"]

        # unknown snapshot
        assert (
            await client.post(f"/api/threads/{tid}/snapshots/nope/restore", json={})
        ).status_code == 404

        # a snapshot of another workspace cannot be restored through this thread
        other_ws = tmp_path / "other-ws"
        other_ws.mkdir()
        (other_ws / "README.md").write_bytes(b"other\n")
        other_tid = "t-other-ws"
        made = await client.post(
            "/api/threads", json={"thread_id": other_tid, "workspace": str(other_ws)}
        )
        assert made.status_code == 201
        await _run_to_completion(
            client,
            holder,
            other_tid,
            StreamingFakeModel(turns=[streamed_turn(text="done", message_id="m-other")]),
        )
        assert (
            await client.get(f"/api/threads/{other_tid}/snapshots")
        ).json()["snapshots"] != []
        cross = await client.post(
            f"/api/threads/{other_tid}/snapshots/{snapshot_id}/restore", json={}
        )
        assert cross.status_code == 409

        # an active run anywhere in the workspace refuses the rollback
        holder["model"] = StreamingFakeModel(
            turns=[
                streamed_turn(
                    tool_calls=[_call("cs", "write_file", path="s.txt", content="s\n")],
                    message_id="m-wait",
                )
            ]
        )
        # Use a new, lazily registered thread. The runner already owns its
        # live run before the driver's first step creates a registry row, and
        # the restore guard must still find it through the default workspace.
        lazy_tid = "t-snap-lazy"
        waiting = (
            await client.post(
                f"/api/threads/{lazy_tid}/runs",
                json={"task": "will wait", "permission_mode": "default"},
            )
        ).json()["run_id"]
        for _ in range(500):
            events = (await client.get(f"/api/threads/{lazy_tid}/events")).json()["events"]
            if any(e["type"] == "approval.required" for e in events):
                break
            await asyncio.sleep(0.01)
        busy = await client.post(f"/api/threads/{tid}/snapshots/{snapshot_id}/restore", json={})
        assert busy.status_code == 409
        assert (await client.post(f"/api/runs/{waiting}/cancel", json={})).status_code == 200
        await _wait_terminal(client, tid, waiting)

        # a path escaping the workspace cage is a 400, disk untouched
        escape = await client.post(
            f"/api/threads/{tid}/snapshots/{snapshot_id}/restore",
            json={"paths": ["../outside.txt"]},
        )
        assert escape.status_code == 400
        assert not (workspace.parent / "outside.txt").exists()

        # deleting the thread drops its snapshots with it
        assert (await client.delete(f"/api/threads/{tid}")).status_code == 200
        assert (await client.get(f"/api/threads/{tid}/snapshots")).json()["snapshots"] == []
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_snapshot_restore_round_trip_over_http(tmp_path: Path, monkeypatch):
    """A real rollback over REST: the run's edits land, the snapshot
    restores the pre-run tree (deleting what the run created), and the
    automatic pre-restore snapshot undoes the undo."""
    ws = tmp_path / "clean-ws"
    ws.mkdir()
    (ws / "README.md").write_bytes(b"clean readme\n")
    db = tmp_path / "clean.db"  # outside the workspace, like production
    app = create_app(db_path=db, workspace=str(ws))

    holder = {"model": None}
    monkeypatch.setattr(
        "alkaid.server.app.build_chat_model", lambda settings=None: holder["model"]
    )
    manager, client = await _client(app)
    try:
        tid = "t-clean"
        holder["model"] = StreamingFakeModel(
            turns=[
                streamed_turn(
                    tool_calls=[_call("c1", "write_file", path="note.txt", content="line\n")],
                    message_id="m-write",
                ),
                streamed_turn(text="Done.", message_id="m-final"),
            ]
        )
        run_id = (
            await client.post(
                f"/api/threads/{tid}/runs",
                json={"task": "write the note", "permission_mode": "accept-edits"},
            )
        ).json()["run_id"]
        await _wait_terminal(client, tid, run_id)
        assert (ws / "note.txt").read_text(encoding="utf-8") == "line\n"

        restored = await client.post(
            f"/api/threads/{tid}/snapshots/snap-{run_id}/restore", json={}
        )
        assert restored.status_code == 200
        body = restored.json()
        assert body["restore_id"]
        assert body["pre_restore_snapshot_id"]
        assert body["restored_files"] >= 1
        assert not (ws / "note.txt").exists()
        assert (ws / "README.md").read_bytes() == b"clean readme\n"

        undone = await client.post(
            f"/api/threads/{tid}/snapshots/{body['pre_restore_snapshot_id']}/restore",
            json={},
        )
        assert undone.status_code == 200
        assert (ws / "note.txt").read_text(encoding="utf-8") == "line\n"
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_restore_serializes_against_a_racing_start_run(api, monkeypatch):
    """The restore's guard-to-write window is closed per workspace: a
    start_run racing into the window blocks on the workspace lock until
    the restore finishes, instead of interleaving its own capture with
    the restore's rewrites and deletions."""
    import threading

    from alkaid.runtime.snapshots import SnapshotStore

    app, holder = api
    manager, client = await _client(app)
    try:
        tid = "t-race"
        run_id = await _run_to_completion(
            client,
            holder,
            tid,
            StreamingFakeModel(turns=[streamed_turn(text="seed", message_id="m-seed")]),
        )
        snapshot_id = f"snap-{run_id}"

        restore_started = threading.Event()
        release_restore = threading.Event()
        original_restore = SnapshotStore.restore

        def gated_restore(self, *args, **kwargs):
            restore_started.set()
            assert release_restore.wait(timeout=5.0)
            return original_restore(self, *args, **kwargs)

        monkeypatch.setattr(SnapshotStore, "restore", gated_restore)

        restore_task = asyncio.create_task(
            client.post(f"/api/threads/{tid}/snapshots/{snapshot_id}/restore", json={})
        )
        for _ in range(500):
            if restore_started.is_set():
                break
            await asyncio.sleep(0.01)
        assert restore_started.is_set()

        holder["model"] = StreamingFakeModel(turns=[streamed_turn(text="raced")])
        start_task = asyncio.create_task(
            client.post(
                f"/api/threads/{tid}/runs",
                json={"task": "race the restore", "permission_mode": "yolo"},
            )
        )
        await asyncio.sleep(0.15)
        # The run's registration is parked on the workspace lock, which
        # the restore holds across its whole write phase.
        assert not start_task.done()

        release_restore.set()
        restored = await restore_task
        made = await start_task
        assert restored.status_code == 200
        assert made.status_code == 201
        await _wait_terminal(client, tid, made.json()["run_id"])
    finally:
        release_restore.set()
        await client.aclose()
        await manager.__aexit__(None, None, None)


@pytest.mark.skipif(os.name != "nt", reason="terminal tasks target PowerShell")
async def test_snapshot_restore_blocked_by_live_background_task(api, workspace: Path):
    """A running background task of the workspace holds the same files the
    restore would rewrite: refused until the task stops, then allowed."""
    app, holder = api
    manager, client = await _client(app)
    try:
        runner = app.state.runner
        tid = "t-snap-task"
        run_id = await _run_to_completion(
            client,
            holder,
            tid,
            StreamingFakeModel(turns=[streamed_turn(text="done", message_id="m-task")]),
        )
        snapshot_id = f"snap-{run_id}"

        record = await runner.terminals.start(
            workspace,
            "Write-Output 'holding'; Start-Sleep -Seconds 30",
            name="restore blocker",
            started_by_run=run_id,
            started_by_thread=tid,
        )
        busy = await client.post(f"/api/threads/{tid}/snapshots/{snapshot_id}/restore", json={})
        assert busy.status_code == 409

        stopped = await client.post(f"/api/threads/{tid}/tasks/{record.task_id}/stop")
        assert stopped.status_code == 200
        freed = await client.post(f"/api/threads/{tid}/snapshots/{snapshot_id}/restore", json={})
        assert freed.status_code == 200
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_permissions_crud_endpoints(api, tmp_path: Path, monkeypatch):
    """The permissions management surface: read the document, create and
    delete rules, delete remembered entries - with 409/422/404/500 each
    guarding their own mistake, and a broken file never silently reset."""
    app, holder = api
    file = tmp_path / "perm-crud.json"
    monkeypatch.setattr("alkaid.permissions.policy.PERMISSIONS_FILE", file)
    manager, client = await _client(app)
    try:
        listed = await client.get("/api/permissions")
        assert listed.status_code == 200
        body = listed.json()
        assert body["version"] == 2
        assert body["file"] == str(file)
        assert body["allow"] == [] and body["rules"] == []
        assert "id_rsa*" in body["sensitive"]["deny"]
        assert ".env" in body["sensitive"]["ask"]

        created = await client.post(
            "/api/permissions/rules",
            json={"effect": "allow", "tool": "run_command", "command_prefix": "pytest"},
        )
        assert created.status_code == 201
        assert created.json()["rule"]["id"] == "allow-pytest"

        clash = await client.post(
            "/api/permissions/rules",
            json={"id": "allow-pytest", "effect": "deny", "path_glob": "a"},
        )
        assert clash.status_code == 409

        no_dimension = await client.post(
            "/api/permissions/rules", json={"effect": "allow", "tool": "*"}
        )
        assert no_dimension.status_code == 422

        bad_effect = await client.post(
            "/api/permissions/rules", json={"effect": "maybe", "path_glob": "a"}
        )
        assert bad_effect.status_code == 422

        listed = (await client.get("/api/permissions")).json()
        assert [rule["id"] for rule in listed["rules"]] == ["allow-pytest"]
        assert listed["rules"][0]["command_prefix"] == "pytest"

        removed = await client.delete("/api/permissions/rules/allow-pytest")
        assert removed.status_code == 200
        assert removed.json() == {"removed": "allow-pytest"}
        assert (await client.delete("/api/permissions/rules/allow-pytest")).status_code == 404
        assert (await client.get("/api/permissions")).json()["rules"] == []

        # remembered entries: deleted by their natural key, and the next
        # policy built from the file loses the allowance with them
        file.write_text(
            json.dumps(
                {"version": 2, "allow": [{"tool": "write_file", "path": "src/a.py", "command": None}]}
            ),
            encoding="utf-8",
        )
        from alkaid.permissions.policy import PermissionPolicy

        assert (
            PermissionPolicy.from_file("default").decide(
                "write_file", {"path": "src/a.py", "content": "x"}
            ).decision
            == "allow"
        )
        gone = await client.delete(
            "/api/permissions/allow", params={"tool": "write_file", "path": "src/a.py"}
        )
        assert gone.status_code == 200
        assert gone.json() == {"removed": True}
        assert (
            PermissionPolicy.from_file("default").decide(
                "write_file", {"path": "src/a.py", "content": "x"}
            ).decision
            == "ask"
        )
        assert (await client.get("/api/permissions")).json()["allow"] == []
        assert (
            await client.delete(
                "/api/permissions/allow", params={"tool": "write_file", "path": "src/a.py"}
            )
        ).status_code == 404
        assert (
            await client.delete("/api/permissions/allow", params={"path": "x"})
        ).status_code == 422

        # a corrupted file is reported, never silently replaced
        file.write_text("{not json", encoding="utf-8")
        assert (await client.get("/api/permissions")).status_code == 500
        assert (
            await client.post(
                "/api/permissions/rules", json={"effect": "allow", "path_glob": "a"}
            )
        ).status_code == 500
        assert file.read_text(encoding="utf-8") == "{not json"
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_remembered_domain_entry_deletable_through_api(api, tmp_path, monkeypatch):
    """A remembered web_fetch host round-trips the management API: the
    remember path persists the domain axis, the listing shows it, and
    the delete endpoint carries the domain query parameter - without it
    the entry can never be matched, which is what the four-part natural
    key demands."""
    app, holder = api
    file = tmp_path / "perm-domain.json"
    monkeypatch.setattr("alkaid.permissions.policy.PERMISSIONS_FILE", file)
    manager, client = await _client(app)
    try:
        from alkaid.permissions.policy import PermissionPolicy, remember_entry_for

        # The production remember path: an always-allow on a web_fetch
        # call pins the exact host.
        PermissionPolicy(mode="default", source_path=file).remember(
            remember_entry_for("web_fetch", {"url": "https://example.com/page"})
        )
        listed = (await client.get("/api/permissions")).json()["allow"]
        assert listed == [
            {"tool": "web_fetch", "path": None, "command": None, "domain": "example.com"}
        ]

        # Without the domain axis the key matches nothing.
        bare = await client.delete("/api/permissions/allow", params={"tool": "web_fetch"})
        assert bare.status_code == 404
        assert (await client.get("/api/permissions")).json()["allow"] == listed

        gone = await client.delete(
            "/api/permissions/allow",
            params={"tool": "web_fetch", "domain": "example.com"},
        )
        assert gone.status_code == 200
        assert gone.json() == {"removed": True}
        assert (await client.get("/api/permissions")).json()["allow"] == []
        again = await client.delete(
            "/api/permissions/allow",
            params={"tool": "web_fetch", "domain": "example.com"},
        )
        assert again.status_code == 404
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_allow_rule_skips_approval_next_run(api, workspace: Path, tmp_path: Path, monkeypatch):
    """A user allow rule lands in the real approval pipeline: the run
    proposing the covered command never asks - zero approval.required
    events, the command executes, the run completes."""
    app, holder = api
    file = tmp_path / "perm-rule-run.json"
    monkeypatch.setattr("alkaid.permissions.policy.PERMISSIONS_FILE", file)
    from alkaid.permissions.policy import RuleEntry, append_rule

    append_rule(RuleEntry(id="tests", effect="allow", tool="run_command", command_prefix="pytest"))
    holder["model"] = StreamingFakeModel(
        turns=[
            streamed_turn(tool_calls=[_call("c1", "run_command", command="pytest -q")]),
            streamed_turn(text="done"),
        ]
    )
    manager, client = await _client(app)
    try:
        run_id = (
            await client.post(
                "/api/threads/t-perm-rule/runs",
                json={"task": "run the tests", "permission_mode": "default"},
            )
        ).json()["run_id"]
        row = await _wait_terminal(client, "t-perm-rule", run_id)
        assert row["status"] == "completed"

        events = (await client.get("/api/threads/t-perm-rule/events")).json()["events"]
        assert [e for e in events if e["type"] == "approval.required"] == []
        assert any(e["type"] == "tool.output" for e in events)
        # and the rule file survived the run untouched
        on_disk = json.loads(file.read_text(encoding="utf-8"))
        assert [rule["id"] for rule in on_disk["rules"]] == ["tests"]
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)
