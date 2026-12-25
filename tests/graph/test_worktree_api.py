"""The worktree REST surface over the runner: isolation, guards, merges.

Every scenario drives the application through its ASGI interface the way
test_server_api does - lifespan running, a streaming fake model injected
through the construction seam, a real temporary database - plus one
throwaway git repository per test as the base workspace, so create,
guard, merge, and cascade behavior is asserted at the HTTP boundary
against real git state.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.messages import BaseMessage

from alkaid.runtime.storage import ThreadRegistry
from alkaid.runtime.worktree import WorktreeManager
from alkaid.server.app import create_app
from fakes import StreamingFakeModel, streamed_turn

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="git executable not on PATH"
)

_PINNED_CONFIG = (
    "-c", "user.email=w@w",
    "-c", "user.name=w",
    "-c", "commit.gpgsign=false",
    "-c", "core.autocrlf=false",
)


def _git(repo: Path, *argv: str) -> None:
    """Run one git command that must succeed."""
    cp = subprocess.run(
        ["git", *_PINNED_CONFIG, *argv],
        cwd=str(repo), capture_output=True, timeout=60,
    )
    assert cp.returncode == 0, cp.stderr.decode("utf-8", "replace")


def _git_out(repo: Path, *argv: str) -> str:
    """Run one git command and return its stdout."""
    cp = subprocess.run(
        ["git", *_PINNED_CONFIG, *argv],
        cwd=str(repo), capture_output=True, timeout=60,
    )
    assert cp.returncode == 0, cp.stderr.decode("utf-8", "replace")
    return cp.stdout.decode("utf-8", errors="replace")


class SystemCaptureModel(StreamingFakeModel):
    """Records the system message contents every model call is prompted
    with, so a test can assert what the memory snapshot injected."""

    captured: list[str] = []

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ):
        self.captured.extend(
            str(message.content) for message in messages if message.type == "system"
        )
        return super()._stream(messages, stop, run_manager, **kwargs)

    def system_text(self) -> str:
        return "\n".join(self.captured)


def _call(call_id: str, name: str, **args: object) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    """One committed repository pinned against the machine's global git
    config (identity, signing, line endings), so byte-level assertions
    hold on any host and the worktree auto-commit can run."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "core.autocrlf", "false")
    _git(repo, "config", "user.email", "w@w")
    _git(repo, "config", "user.name", "w")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "app.py").write_bytes(b"def add(a, b):\n    return a + b\n")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


@pytest.fixture
def api(git_repo: Path, tmp_path: Path, monkeypatch):
    """A lifespan-running app bound to the git repository workspace; the
    database sits beside the repository (never inside it - the merge
    guards refuse a dirty main tree)."""
    db = tmp_path / "worktree-api.db"
    app = create_app(db_path=db, workspace=str(git_repo))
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


async def _wait_terminal(client: httpx.AsyncClient, thread_id: str, run_id: str):
    """Poll one run to a terminal row, then to a fully torn-down one."""
    row = None
    for _ in range(500):
        row = (await client.get(f"/api/runs/{run_id}")).json()["run"]
        if row["status"] in ("completed", "failed", "cancelled", "refused"):
            break
        await asyncio.sleep(0.01)
    else:
        raise AssertionError("run never reached a terminal status")
    for _ in range(500):
        if not (await client.get(f"/api/runs/{run_id}")).json().get("active"):
            return row
        await asyncio.sleep(0.01)
    raise AssertionError("run never finished tearing down")


async def _register(client: httpx.AsyncClient, thread_id: str, workspace: Path):
    made = await client.post(
        "/api/threads",
        json={"thread_id": thread_id, "workspace": str(workspace), "title": thread_id},
    )
    assert made.status_code == 201


async def _create_worktree(client: httpx.AsyncClient, thread_id: str) -> dict:
    created = await client.post(f"/api/threads/{thread_id}/worktree")
    assert created.status_code == 201, created.text
    return created.json()


async def test_isolated_run_and_merge_round_trip(api, git_repo: Path):
    """One thread's isolation story end to end: the worktree exists
    outside the base, a run writes inside it while the registry, the
    project memory, and the base tree stay keyed to the base workspace,
    the status view discloses the dirty file, and the merge auto-commits
    the dirty worktree and lands the file in the base."""
    app, holder, db = api
    holder["model"] = SystemCaptureModel(
        turns=[
            streamed_turn(
                tool_calls=[
                    _call("c1", "write_file", path="note.txt", content="isolated\n")
                ],
                message_id="m1",
            ),
            streamed_turn(text="done", message_id="m2"),
        ]
    )
    manager, client = await _client(app)
    try:
        seeded = await client.post(
            "/api/memory",
            json={
                "scope": "project",
                "workspace": str(git_repo),
                "key": "pref",
                "content": "PREFER-PLAIN-ASSERTIONS",
            },
        )
        assert seeded.status_code == 201
        await _register(client, "t-iso", git_repo)

        binding = await _create_worktree(client, "t-iso")
        worktree = Path(binding["worktree_path"])
        assert worktree.is_dir()
        assert (worktree / "app.py").read_bytes() == (git_repo / "app.py").read_bytes()
        assert worktree.parent.parent == git_repo.resolve().parent

        # the listing marks the isolated thread for the sidebar badge
        listed = (await client.get("/api/threads")).json()["threads"]
        row = next(t for t in listed if t["thread_id"] == "t-iso")
        assert row["worktree_status"] == "active"
        assert row["worktree_branch"] == binding["branch"]

        run = await client.post(
            "/api/threads/t-iso/runs",
            json={"task": "write the note", "permission_mode": "accept-edits"},
        )
        assert run.status_code == 201
        result = await _wait_terminal(client, "t-iso", run.json()["run_id"])
        assert result["status"] == "completed"

        # isolation: the write landed in the worktree, never in the base
        assert (worktree / "note.txt").read_text(encoding="utf-8") == "isolated\n"
        assert not (git_repo / "note.txt").exists()
        assert _git_out(git_repo, "status", "--porcelain").strip() == ""

        # the registry stayed keyed to the base workspace
        registry = ThreadRegistry(db)
        try:
            assert Path(registry.workspace_for("t-iso")).resolve() == git_repo.resolve()
        finally:
            registry.close()

        # the project memory keyed to the base reached the isolated run
        assert "PREFER-PLAIN-ASSERTIONS" in holder["model"].system_text()

        # the status view discloses the dirty file and the empty preview
        state = (await client.get("/api/threads/t-iso/worktree")).json()["worktree"]
        assert state is not None
        assert state["branch"] == binding["branch"]
        assert state["base_branch"] == "main"
        assert state["dirty_files"] == ["note.txt"]
        assert state["commits_ahead"] == 0
        assert isinstance(state["preview_diff"], str)

        # the merge auto-commits the dirty worktree and lands the change
        merged = await client.post("/api/threads/t-iso/worktree/merge")
        assert merged.status_code == 200, merged.text
        body = merged.json()
        assert body["merged"] is True
        assert body["auto_committed_files"] == ["note.txt"]
        assert body["changed_files"] == ["note.txt"]
        assert (git_repo / "note.txt").read_text(encoding="utf-8") == "isolated\n"
        assert _git_out(git_repo, "status", "--porcelain").strip() == ""

        # the binding is terminal: the thread runs shared again
        after = (await client.get("/api/threads/t-iso/worktree")).json()
        assert after["worktree"] is None
        listed = (await client.get("/api/threads")).json()["threads"]
        row = next(t for t in listed if t["thread_id"] == "t-iso")
        assert row["worktree_status"] is None
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_worktree_actions_refused_while_run_active(api, git_repo: Path):
    """The composition guards: an active run refuses creation, merge, and
    discard with RUN_ACTIVE; a second live binding refuses with
    ALREADY_EXISTS; once the run ends the discard goes through."""
    app, holder, _db = api
    holder["model"] = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[_call("cx", "write_file", path="x.txt", content="x\n")],
                message_id="m1",
            )
        ]
    )
    manager, client = await _client(app)
    try:
        await _register(client, "t-busy", git_repo)
        binding = await _create_worktree(client, "t-busy")

        # an idle thread with a live binding refuses a second binding
        again = await client.post("/api/threads/t-busy/worktree")
        assert again.status_code == 409
        assert again.json()["detail"]["code"] == "ALREADY_EXISTS"

        run = await client.post(
            "/api/threads/t-busy/runs",
            json={"task": "will wait", "permission_mode": "default"},
        )
        assert run.status_code == 201
        run_id = run.json()["run_id"]
        for _ in range(500):
            events = (await client.get("/api/threads/t-busy/events")).json()["events"]
            if any(e["type"] == "approval.required" for e in events):
                break
            await asyncio.sleep(0.01)

        # the live run outranks every other creation refusal
        active = await client.post("/api/threads/t-busy/worktree")
        assert active.status_code == 409
        assert active.json()["detail"]["code"] == "RUN_ACTIVE"

        clash = await client.post("/api/threads/t-busy/worktree/merge", json={})
        assert clash.status_code == 409
        assert clash.json()["detail"]["code"] == "RUN_ACTIVE"

        discard = await client.delete("/api/threads/t-busy/worktree")
        assert discard.status_code == 409
        assert discard.json()["detail"]["code"] == "RUN_ACTIVE"

        assert (await client.post(f"/api/runs/{run_id}/cancel", json={})).status_code == 200
        await _wait_terminal(client, "t-busy", run_id)

        discarded = await client.delete("/api/threads/t-busy/worktree")
        assert discarded.status_code == 200
        assert discarded.json()["discarded"] is True
        assert not Path(binding["worktree_path"]).exists()
        assert _git_out(git_repo, "branch", "--list", binding["branch"]).strip() == ""
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_missing_worktree_directory_fails_closed(api, git_repo: Path):
    """A directory deleted by hand surfaces WORKTREE_MISSING on the status
    view and fails the run start closed - the thread never silently falls
    back to the shared workspace, and the base tree gains nothing."""
    app, holder, _db = api
    holder["model"] = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[_call("cm", "write_file", path="leak.txt", content="l\n")],
                message_id="m1",
            ),
            streamed_turn(text="done", message_id="m2"),
        ]
    )
    manager, client = await _client(app)
    try:
        await _register(client, "t-missing", git_repo)
        binding = await _create_worktree(client, "t-missing")
        shutil.rmtree(binding["worktree_path"])

        state = await client.get("/api/threads/t-missing/worktree")
        assert state.status_code == 409
        assert state.json()["detail"]["code"] == "WORKTREE_MISSING"

        refused = await client.post(
            "/api/threads/t-missing/runs",
            json={"task": "anything", "permission_mode": "accept-edits"},
        )
        assert refused.status_code == 409
        assert refused.json()["detail"]["code"] == "WORKTREE_MISSING"

        assert not (git_repo / "leak.txt").exists()
        assert _git_out(git_repo, "status", "--porcelain").strip() == ""
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_merge_conflict_then_clean_over_http(api, git_repo: Path):
    """A real conflict answers 409 with the conflicted paths while the
    base keeps its bytes; once the base is repaired back to the fork
    point the merge lands and the contents are equal."""
    app, holder, _db = api
    manager, client = await _client(app)
    try:
        await _register(client, "t-conflict", git_repo)
        binding = await _create_worktree(client, "t-conflict")
        worktree = Path(binding["worktree_path"])

        (worktree / "app.py").write_bytes(b"def add(a, b):\n    return a * b\n")
        _git(worktree, "add", "-A")
        _git(worktree, "commit", "-q", "-m", "branch changes semantics")
        (git_repo / "app.py").write_bytes(b"def add(a, b):\n    return a - b\n")
        _git(git_repo, "add", "-A")
        _git(git_repo, "commit", "-q", "-m", "main moves the same lines")

        clash = await client.post("/api/threads/t-conflict/worktree/merge")
        assert clash.status_code == 409
        detail = clash.json()["detail"]
        assert detail["code"] == "CONFLICT"
        assert "app.py" in detail["conflicted"]
        assert (git_repo / "app.py").read_bytes() == b"def add(a, b):\n    return a - b\n"
        assert _git_out(git_repo, "status", "--porcelain").strip() == ""

        # repair the base back to the fork point: the merge is now clean
        _git(git_repo, "reset", "-q", "--hard", binding["base_commit"])
        merged = await client.post(
            "/api/threads/t-conflict/worktree/merge",
            json={"message": "land the isolated work"},
        )
        assert merged.status_code == 200, merged.text
        body = merged.json()
        assert body["merged"] is True
        assert "app.py" in body["changed_files"]
        assert (git_repo / "app.py").read_bytes() == (
            worktree / "app.py"
        ).read_bytes()
        assert _git_out(
            git_repo, "log", "-1", "--format=%s"
        ).strip() == "land the isolated work"
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_remove_thread_discards_worktree_and_row(api, git_repo: Path):
    """Deleting a thread cascades to its isolation: the directory and the
    branch go, and the binding row leaves with them."""
    app, holder, _db = api
    manager, client = await _client(app)
    try:
        await _register(client, "t-del", git_repo)
        binding = await _create_worktree(client, "t-del")

        removed = await client.delete("/api/threads/t-del")
        assert removed.status_code == 200

        assert not Path(binding["worktree_path"]).exists()
        assert _git_out(git_repo, "branch", "--list", binding["branch"]).strip() == ""
        state = await client.get("/api/threads/t-del/worktree")
        assert state.status_code == 404  # the thread itself is gone
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_worktree_creation_limit(api, git_repo: Path):
    """The ninth concurrent active worktree across all threads of the
    installation is refused with WORKTREE_LIMIT."""
    app, holder, _db = api
    manager, client = await _client(app)
    try:
        for index in range(8):
            await _register(client, f"t-limit-{index}", git_repo)
            await _create_worktree(client, f"t-limit-{index}")
        await _register(client, "t-limit-8", git_repo)
        ninth = await client.post("/api/threads/t-limit-8/worktree")
        assert ninth.status_code == 409
        assert ninth.json()["detail"]["code"] == "WORKTREE_LIMIT"
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_run_after_discard_returns_to_shared_workspace(api, git_repo: Path):
    """A thread whose binding reached a terminal status (and a thread
    that never had one) runs in the shared workspace exactly as before:
    the override injection only fires on an active row."""
    app, holder, _db = api
    holder["model"] = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[
                    _call("cs", "write_file", path="shared.txt", content="s\n")
                ],
                message_id="m1",
            ),
            streamed_turn(text="done", message_id="m2"),
        ]
    )
    manager, client = await _client(app)
    try:
        await _register(client, "t-shared", git_repo)
        binding = await _create_worktree(client, "t-shared")
        discarded = await client.delete("/api/threads/t-shared/worktree")
        assert discarded.status_code == 200

        run = await client.post(
            "/api/threads/t-shared/runs",
            json={"task": "write shared", "permission_mode": "accept-edits"},
        )
        assert run.status_code == 201
        row = await _wait_terminal(client, "t-shared", run.json()["run_id"])
        assert row["status"] == "completed"
        assert (git_repo / "shared.txt").read_text(encoding="utf-8") == "s\n"
        assert not Path(binding["worktree_path"]).exists()
        assert _git_out(git_repo, "status", "--porcelain").strip() != ""
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_startup_sweep_heals_missing_worktree_directories(api, git_repo: Path):
    """A binding whose directory vanished while the server was down
    heals to discarded at startup: the thread is shared again instead of
    every future run start failing on a ghost isolation."""
    app, holder, _db = api
    holder["model"] = StreamingFakeModel(turns=[streamed_turn(text="ok")])
    manager, client = await _client(app)
    try:
        await _register(client, "t-sweep", git_repo)
        binding = await _create_worktree(client, "t-sweep")
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)

    shutil.rmtree(binding["worktree_path"])
    restarted = app.router.lifespan_context(app)
    await restarted.__aenter__()
    transport = httpx.ASGITransport(app=app)
    client2 = httpx.AsyncClient(transport=transport, base_url="http://testserver")
    try:
        healed = (await client2.get("/api/threads/t-sweep/worktree")).json()
        assert healed["worktree"] is None

        run = await client2.post(
            "/api/threads/t-sweep/runs",
            json={"task": "shared again", "permission_mode": "yolo"},
        )
        assert run.status_code == 201
        row = await _wait_terminal(client2, "t-sweep", run.json()["run_id"])
        assert row["status"] == "completed"
    finally:
        await client2.aclose()
        await restarted.__aexit__(None, None, None)


async def test_startup_sweep_prunes_stale_worktree_entries(api, git_repo: Path):
    """A directory deleted by hand leaves git's administrative entry
    behind; the startup sweep not only heals the binding row but prunes
    the repository's worktree listing so no ghost entry survives the
    restart."""
    app, holder, _db = api
    holder["model"] = StreamingFakeModel(turns=[streamed_turn(text="ok")])
    manager, client = await _client(app)
    try:
        await _register(client, "t-ghost", git_repo)
        binding = await _create_worktree(client, "t-ghost")
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)

    shutil.rmtree(binding["worktree_path"])
    listing = _git_out(git_repo, "worktree", "list", "--porcelain")
    assert Path(binding["worktree_path"]).as_posix() in listing

    restarted = app.router.lifespan_context(app)
    await restarted.__aenter__()
    transport = httpx.ASGITransport(app=app)
    client2 = httpx.AsyncClient(transport=transport, base_url="http://testserver")
    try:
        healed = (await client2.get("/api/threads/t-ghost/worktree")).json()
        assert healed["worktree"] is None
        listing = _git_out(git_repo, "worktree", "list", "--porcelain")
        assert Path(binding["worktree_path"]).as_posix() not in listing
    finally:
        await client2.aclose()
        await restarted.__aexit__(None, None, None)


async def test_subdirectory_workspace_registration_refused(api, git_repo: Path):
    """A thread registered in a repository SUBDIRECTORY is refused with
    NESTED_GIT_REPO naming the toplevel (a worktree of a subdirectory
    would check out the whole repository and drop it beside the shared
    tree); a top-level registration of the same repository creates its
    worktree outside the main tree, whose porcelain stays clean."""
    app, holder, _db = api
    manager, client = await _client(app)
    try:
        sub = git_repo / "pkg"
        sub.mkdir()
        (sub / "mod.py").write_bytes(b"x = 1\n")
        _git(git_repo, "add", "pkg")
        _git(git_repo, "commit", "-q", "-m", "add a package directory")
        await _register(client, "t-nested", sub)

        refused = await client.post("/api/threads/t-nested/worktree")
        assert refused.status_code == 409
        detail = refused.json()["detail"]
        assert detail["code"] == "NESTED_GIT_REPO"
        assert detail["toplevel"] == str(git_repo.resolve())
        # nothing was created anywhere
        assert not (git_repo.parent / ".alkaid-worktrees").exists()
        assert _git_out(git_repo, "branch", "--list", "alkaid/*").strip() == ""
        assert _git_out(git_repo, "status", "--porcelain").strip() == ""

        # the same repository registered at its root isolates cleanly
        await _register(client, "t-top", git_repo)
        binding = await _create_worktree(client, "t-top")
        assert Path(binding["worktree_path"]).parent.parent == (
            git_repo.resolve().parent
        )
        assert not (git_repo / ".alkaid-worktrees").exists()
        assert _git_out(git_repo, "status", "--porcelain").strip() == ""
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


@pytest.mark.skipif(os.name != "nt", reason="terminal tasks target PowerShell")
async def test_worktree_run_tasks_stay_reachable_from_base_thread(
    api, git_repo: Path
):
    """A task started inside an isolated run runs with the worktree as
    its working directory but is RECORDED under the base workspace: the
    base thread's task endpoints list it and stop it, and removing the
    project clears the row - no ghost task a panel can neither see nor
    stop."""
    app, holder, _db = api
    holder["model"] = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[
                    _call(
                        "c1",
                        "task_start",
                        command=(
                            "Set-Content -Path marker.txt -Value 'wt'; "
                            "Start-Sleep -Seconds 30"
                        ),
                    )
                ],
                message_id="m1",
            ),
            streamed_turn(text="done", message_id="m2"),
        ]
    )
    manager, client = await _client(app)
    try:
        await _register(client, "t-task", git_repo)
        binding = await _create_worktree(client, "t-task")
        worktree = Path(binding["worktree_path"])

        run = await client.post(
            "/api/threads/t-task/runs",
            json={"task": "start a dev server", "permission_mode": "yolo"},
        )
        assert run.status_code == 201
        row = await _wait_terminal(client, "t-task", run.json()["run_id"])
        assert row["status"] == "completed"

        # the process ran rooted in the worktree (the child takes a
        # moment to land its first write, so poll), and the row keys to
        # the base workspace the base thread's endpoint lists under
        for _ in range(500):
            if (worktree / "marker.txt").exists():
                break
            await asyncio.sleep(0.02)
        assert (worktree / "marker.txt").exists()
        assert not (git_repo / "marker.txt").exists()
        tasks = (await client.get("/api/threads/t-task/tasks")).json()["tasks"]
        running = [
            task
            for task in tasks
            if task["command"].startswith("Set-Content -Path marker.txt")
        ]
        assert len(running) == 1
        assert running[0]["status"] == "running"

        stopped = await client.post(
            f"/api/threads/t-task/tasks/{running[0]['task_id']}/stop"
        )
        assert stopped.status_code == 200
        assert stopped.json()["status"] == "stopped"

        # project removal sweeps the row away with everything else
        removed = await client.delete(
            "/api/projects", params={"workspace": str(git_repo)}
        )
        assert removed.status_code == 200, removed.text
        assert app.state.runner.terminals.list_tasks(str(git_repo)) == []
        assert not worktree.exists()
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_run_start_waits_out_inflight_discard(
    api, git_repo: Path, monkeypatch
):
    """A run start racing an in-flight discard resolves fail-closed: it
    waits on the base workspace lock the discard holds, then registers
    against the now-terminal binding as a shared run - never into the
    directory being deleted."""
    app, holder, _db = api
    holder["model"] = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[
                    _call("cw", "write_file", path="shared.txt", content="s\n")
                ],
                message_id="m1",
            ),
            streamed_turn(text="done", message_id="m2"),
        ]
    )
    entered = threading.Event()
    real_discard = WorktreeManager.discard

    def slow_discard(self, base, *, worktree_path, branch):
        entered.set()
        time.sleep(0.4)
        real_discard(self, base, worktree_path=worktree_path, branch=branch)

    monkeypatch.setattr(WorktreeManager, "discard", slow_discard)
    manager, client = await _client(app)
    try:
        await _register(client, "t-race", git_repo)
        binding = await _create_worktree(client, "t-race")

        discard_task = asyncio.create_task(
            client.delete("/api/threads/t-race/worktree")
        )
        # the discard worker now sits inside both locks; only then does
        # the run start arrive
        assert await asyncio.to_thread(entered.wait, 5.0)
        run = await client.post(
            "/api/threads/t-race/runs",
            json={"task": "shared work", "permission_mode": "accept-edits"},
        )
        assert run.status_code == 201
        discarded = await discard_task
        assert discarded.status_code == 200

        row = await _wait_terminal(client, "t-race", run.json()["run_id"])
        assert row["status"] == "completed"
        # it ran shared: the write landed in the base, not a worktree
        assert (git_repo / "shared.txt").read_text(encoding="utf-8") == "s\n"
        assert not Path(binding["worktree_path"]).exists()
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_merge_refused_while_sibling_shared_run_writes_base(
    api, git_repo: Path
):
    """A merge of one thread's worktree is refused while a DIFFERENT
    thread of the same workspace runs shared in the main tree (their
    writes would race the merge's); once that run ends, the merge
    lands."""
    app, holder, _db = api
    holder["model"] = StreamingFakeModel(
        turns=[
            streamed_turn(
                tool_calls=[_call("cb", "write_file", path="b.txt", content="b\n")],
                message_id="m1",
            )
        ]
    )
    manager, client = await _client(app)
    try:
        await _register(client, "t-iso", git_repo)
        binding = await _create_worktree(client, "t-iso")
        worktree = Path(binding["worktree_path"])
        (worktree / "feature.txt").write_bytes(b"isolated feature\n")
        _git(worktree, "add", "-A")
        _git(worktree, "commit", "-q", "-m", "feature work")

        await _register(client, "t-shared", git_repo)
        run = await client.post(
            "/api/threads/t-shared/runs",
            json={"task": "base work", "permission_mode": "default"},
        )
        assert run.status_code == 201
        run_id = run.json()["run_id"]
        for _ in range(500):
            events = (await client.get("/api/threads/t-shared/events")).json()[
                "events"
            ]
            if any(e["type"] == "approval.required" for e in events):
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("the shared run never parked on its approval")

        clash = await client.post("/api/threads/t-iso/worktree/merge")
        assert clash.status_code == 409
        assert clash.json()["detail"]["code"] == "RUN_ACTIVE"
        assert (git_repo / "feature.txt").exists() is False

        assert (
            await client.post(f"/api/runs/{run_id}/cancel", json={})
        ).status_code == 200
        await _wait_terminal(client, "t-shared", run_id)

        merged = await client.post("/api/threads/t-iso/worktree/merge")
        assert merged.status_code == 200, merged.text
        assert (git_repo / "feature.txt").read_bytes() == b"isolated feature\n"
        assert _git_out(git_repo, "status", "--porcelain").strip() == ""
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_concurrent_create_serializes_to_one_binding(
    api, git_repo: Path, monkeypatch
):
    """Two simultaneous create requests yield exactly one worktree and
    one binding row: the second waits for the lock and re-checks, then
    answers ALREADY_EXISTS instead of overwriting the first binding and
    orphaning its directory."""
    app, holder, _db = api
    real_create = WorktreeManager.create

    def slow_create(self, base, *, parent_dir=None, slug=None):
        time.sleep(0.3)
        return real_create(self, base, parent_dir=parent_dir, slug=slug)

    monkeypatch.setattr(WorktreeManager, "create", slow_create)
    manager, client = await _client(app)
    try:
        await _register(client, "t-dbl", git_repo)
        first, second = await asyncio.gather(
            client.post("/api/threads/t-dbl/worktree"),
            client.post("/api/threads/t-dbl/worktree"),
        )
        statuses = sorted([first.status_code, second.status_code])
        assert statuses == [201, 409]
        loser = second if second.status_code == 409 else first
        assert loser.json()["detail"]["code"] == "ALREADY_EXISTS"
        winner = first if first.status_code == 201 else second
        binding = winner.json()

        # one directory, one row, nothing orphaned
        parent = Path(binding["worktree_path"]).parent
        assert [entry.name for entry in parent.iterdir()] == [
            Path(binding["worktree_path"]).name
        ]
        listed = (await client.get("/api/threads")).json()["threads"]
        row = next(t for t in listed if t["thread_id"] == "t-dbl")
        assert row["worktree_status"] == "active"
        assert row["worktree_branch"] == binding["branch"]
        assert _git_out(git_repo, "status", "--porcelain").strip() == ""
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)
