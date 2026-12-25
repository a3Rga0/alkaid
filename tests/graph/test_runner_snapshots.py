"""The run-boundary snapshot hook: one capture per run, one event each.

The durable runner takes its snapshot after the workspace guard and
before the first model call, so run 1's snapshot is the initial tree and
run 2's is the tree run 1 left behind. A capture that fails must never
fail the run - the snapshot is insurance, not a precondition.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from alkaid.agent.runner import RunRunner
from alkaid.permissions.policy import PermissionPolicy
from alkaid.runtime.snapshots import SnapshotStore
from fakes import StreamingFakeModel, streamed_turn


def _call(call_id: str, name: str, **args: object) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _workspace_with_readme(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "README.md").write_bytes(b"initial readme\n")
    return ws


def _manifest(store: SnapshotStore, snapshot_id: str) -> dict[str, bytes]:
    rows = store.conn.execute(
        "SELECT rel_path, sha256 FROM snapshot_files WHERE snapshot_id=?",
        (snapshot_id,),
    ).fetchall()
    return {str(rel): store._blob_path(digest).read_bytes() for rel, digest in rows}


async def test_each_run_snapshots_the_tree_as_it_found_it(tmp_path: Path):
    """Run 1's snapshot equals the initial tree; run 2's equals the tree
    run 1 produced; both surface as snapshot.created events whose ids
    follow the snap-<run_id> rule, inside a strictly increasing seq."""
    ws = _workspace_with_readme(tmp_path)
    db = tmp_path / "snap.db"
    runner = RunRunner(db)
    try:
        writer = StreamingFakeModel(
            turns=[
                streamed_turn(
                    tool_calls=[
                        _call("c1", "write_file", path="note.txt", content="line\n")
                    ]
                ),
                streamed_turn(text="Done."),
            ]
        )
        first = await runner.start_run(
            "write the note",
            model=writer,
            policy=PermissionPolicy(mode="accept-edits"),
            workspace=str(ws),
            thread_id="t-snap",
        )
        outcome = await runner.wait(first.run_id)
        assert "exception" not in outcome

        second = await runner.start_run(
            "just talk",
            model=StreamingFakeModel(turns=[streamed_turn(text="second done")]),
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(ws),
            thread_id="t-snap",
        )
        await runner.wait(second.run_id)

        store = SnapshotStore(db)
        try:
            snap_one = store.get(f"snap-{first.run_id}")
            snap_two = store.get(f"snap-{second.run_id}")
            assert snap_one is not None and snap_one["status"] == "ok"
            assert snap_two is not None and snap_two["status"] == "ok"
            assert _manifest(store, snap_one["snapshot_id"]) == {
                "README.md": b"initial readme\n"
            }
            assert _manifest(store, snap_two["snapshot_id"]) == {
                "README.md": b"initial readme\n",
                "note.txt": b"line\n",
            }
        finally:
            store.close()

        events = runner.replay_thread("t-snap")
        seqs = [e["seq"] for e in events]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
        snaps = [e for e in events if e["type"] == "snapshot.created"]
        assert [e["snapshot_id"] for e in snaps] == [
            f"snap-{first.run_id}",
            f"snap-{second.run_id}",
        ]
        assert all(e["run_id"] in (first.run_id, second.run_id) for e in snaps)
        # The snapshot is taken at the run boundary: after its run.started,
        # before anything the model did.
        types = [e["type"] for e in events if e["type"] != "message.delta"]
        assert types.index("snapshot.created") == 1
        assert "tool.proposed" in types and types.index("snapshot.created") < types.index(
            "tool.proposed"
        )
    finally:
        await runner.aclose()


async def test_capture_failure_never_fails_the_run(tmp_path: Path, monkeypatch):
    """A broken capture is logged and skipped: no event, no failure, the
    run itself completes and its file edits land all the same."""
    from alkaid.agent import runner as runner_module

    class _BrokenStore(SnapshotStore):
        def capture(self, *args, **kwargs):  # noqa: ARG002 - it must explode
            raise RuntimeError("snapshot backend on fire")

    monkeypatch.setattr(runner_module, "SnapshotStore", _BrokenStore)

    ws = _workspace_with_readme(tmp_path)
    db = tmp_path / "snap.db"
    runner = RunRunner(db)
    try:
        model = StreamingFakeModel(
            turns=[
                streamed_turn(
                    tool_calls=[
                        _call("c1", "write_file", path="note.txt", content="line\n")
                    ]
                ),
                streamed_turn(text="Done."),
            ]
        )
        handle = await runner.start_run(
            "write anyway",
            model=model,
            policy=PermissionPolicy(mode="accept-edits"),
            workspace=str(ws),
            thread_id="t-broken",
        )
        outcome = await runner.wait(handle.run_id)
        assert "exception" not in outcome
        assert (ws / "note.txt").read_text(encoding="utf-8") == "line\n"
        assert runner.run_row(handle.run_id)["status"] == "completed"
        assert not [
            e for e in runner.replay_thread("t-broken") if e["type"] == "snapshot.created"
        ]
    finally:
        await runner.aclose()


async def test_memory_mode_takes_no_snapshots(tmp_path: Path):
    """A runner without a database degrades like everywhere else: the run
    completes, but no snapshot event ever appears."""
    ws = _workspace_with_readme(tmp_path)
    runner = RunRunner(None)
    try:
        handle = await runner.start_run(
            "just talk",
            model=StreamingFakeModel(turns=[streamed_turn(text="done")]),
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(ws),
            thread_id="t-memory",
        )
        await runner.wait(handle.run_id)
        assert not [
            e for e in runner.replay_thread("t-memory") if e["type"] == "snapshot.created"
        ]
    finally:
        await runner.aclose()


async def test_cancel_during_capture_does_not_break_the_worker_store(
    tmp_path: Path, monkeypatch
):
    """Cancelling a run while its boundary capture is in flight must not
    close the capture's connection from the loop thread: the worker owns
    its store, so the capture lands whole instead of dying of a
    ProgrammingError nobody ever sees."""
    from alkaid.agent import runner as runner_module

    worker_errors: list[BaseException] = []

    class _SlowStore(SnapshotStore):
        def capture(self, *args, **kwargs):
            try:
                time.sleep(0.25)
                return super().capture(*args, **kwargs)
            except BaseException as exc:  # record what the worker really saw
                worker_errors.append(exc)
                raise

    monkeypatch.setattr(runner_module, "SnapshotStore", _SlowStore)

    ws = _workspace_with_readme(tmp_path)
    db = tmp_path / "snap.db"
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "slow capture",
            model=StreamingFakeModel(turns=[streamed_turn(text="done")]),
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(ws),
            thread_id="t-slow",
        )
        await asyncio.sleep(0.05)
        assert await runner.cancel(handle.run_id, "mid-capture cancel")

        # The worker thread outlives the cancelled await; wait for its
        # capture to commit before judging what it saw.
        store = SnapshotStore(db)
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if store.get(f"snap-{handle.run_id}") is not None:
                    break
                await asyncio.sleep(0.02)
            assert store.get(f"snap-{handle.run_id}") is not None
        finally:
            store.close()
        assert worker_errors == []
        assert runner.run_row(handle.run_id)["status"] == "cancelled"
    finally:
        await runner.aclose()
