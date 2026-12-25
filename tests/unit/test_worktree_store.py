"""Unit tests for the thread worktree binding store.

Covers the row lifecycle the mechanism layer hands to the server
surface: creation, the active -> merged/discarded transitions, terminal
immutability, and the rebuild-after-discard overwrite.
"""

from __future__ import annotations

from pathlib import Path

from alkaid.runtime.storage import WorktreeStore


def _binding(thread_id: str, *, branch: str, path: str) -> dict:
    """One binding's fields, varying branch and path per call."""
    return {
        "base_workspace": r"E:\demo\proj",
        "worktree_path": path,
        "branch": branch,
        "base_ref": "main",
        "base_commit": "0" * 40,
    }


def test_roundtrip_and_active_default(tmp_path: Path):
    store = WorktreeStore(tmp_path / "wt.db")
    try:
        row = store.upsert("t1", **_binding("t1", branch="alkaid/aa", path=r"E:\wt\1"))
        assert row["status"] == "active"
        assert row["branch"] == "alkaid/aa"
        assert row["base_workspace"] == r"E:\demo\proj"
        assert row["created_at"] > 0 and row["updated_at"] >= row["created_at"]
        again = store.get("t1")
        assert again is not None and again == row
        assert store.get("unknown") is None
    finally:
        store.close()


def test_status_transitions_active_to_merged_and_discarded(tmp_path: Path):
    store = WorktreeStore(tmp_path / "wt.db")
    try:
        store.upsert("t1", **_binding("t1", branch="alkaid/aa", path=r"E:\wt\1"))
        merged = store.set_status("t1", "merged")
        assert merged is not None and merged["status"] == "merged"
        # terminal rows never move again
        assert store.set_status("t1", "discarded") is None
        assert store.get("t1")["status"] == "merged"
        # and only the two terminal targets are accepted
        try:
            store.set_status("t1", "active")
            raise AssertionError("set_status must refuse a non-terminal status")
        except ValueError:
            pass
    finally:
        store.close()


def test_rebuild_after_discard_overwrites_the_row(tmp_path: Path):
    store = WorktreeStore(tmp_path / "wt.db")
    try:
        first = store.upsert(
            "t1", **_binding("t1", branch="alkaid/aa", path=r"E:\wt\1")
        )
        store.set_status("t1", "discarded")
        second = store.upsert(
            "t1", **_binding("t1", branch="alkaid/bb", path=r"E:\wt\2")
        )
        assert second["status"] == "active"
        assert second["branch"] == "alkaid/bb"
        assert second["worktree_path"] == r"E:\wt\2"
        # a fresh worktree is a fresh record: timestamps start over
        assert second["created_at"] >= first["created_at"]
        assert store.get("t1") == second
    finally:
        store.close()


def test_active_count_and_removals(tmp_path: Path):
    store = WorktreeStore(tmp_path / "wt.db")
    try:
        for tid, path in (("t1", r"E:\wt\1"), ("t2", r"E:\wt\2"), ("t3", r"E:\wt\3")):
            store.upsert(tid, **_binding(tid, branch=f"alkaid/{tid}", path=path))
        assert store.active_count() == 3
        store.set_status("t2", "merged")
        assert store.active_count() == 2

        assert store.remove("t3") is True
        assert store.remove("t3") is False
        assert store.get("t3") is None

        removed = store.remove_for_workspace(r"E:\demo\proj")
        assert removed == 2  # t1 (active) and t2 (merged) both go
        assert store.get("t1") is None and store.get("t2") is None
    finally:
        store.close()
