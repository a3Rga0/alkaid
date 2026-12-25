"""The snapshot store: capture, dedup, restore, retention, refusal.

The store is exercised directly over a scratch workspace whose database
(and therefore blob directory) lives OUTSIDE the workspace - the
placement the server guarantees in production, so a snapshot never
captures its own storage.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from alkaid.runtime.snapshots import (
    REASON_PRE_RESTORE,
    STATUS_TRUNCATED,
    SnapshotError,
    SnapshotStore,
)


def _blob_files(db: Path) -> list[Path]:
    """Every blob file currently on disk under the store's blob directory."""
    blobs = db.parent / "alkaid_snapshots" / "blobs"
    if not blobs.is_dir():
        return []
    return sorted(p for shard in sorted(blobs.iterdir()) for p in sorted(shard.iterdir()))


def _rel_paths(store: SnapshotStore, snapshot_id: str) -> set[str]:
    rows = store.conn.execute(
        "SELECT rel_path FROM snapshot_files WHERE snapshot_id=?", (snapshot_id,)
    ).fetchall()
    return {str(row[0]) for row in rows}


@pytest.fixture
def db(tmp_path: Path) -> Path:
    db_dir = tmp_path / "dbs"
    db_dir.mkdir()
    return db_dir / "snap.db"


@pytest.fixture
def store(db: Path) -> SnapshotStore:
    return SnapshotStore(db)


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "src").mkdir()
    (ws / "src" / "a.py").write_bytes(b"print('a')\n")
    (ws / "README.md").write_bytes(b"readme\n")
    return ws


def test_manifest_matches_workspace_and_skips_ignored_and_links(store, ws, make_junction):
    """The manifest covers exactly the walkable tree: ignored directories
    and reparse points are excluded, regular files everywhere else are in."""
    (ws / "node_modules").mkdir()
    (ws / "node_modules" / "x.js").write_bytes(b"x")
    (ws / ".git").mkdir()
    (ws / ".git" / "config").write_bytes(b"[core]")
    outside = ws.parent / "outside-target"
    outside.mkdir()
    (outside / "secret.txt").write_bytes(b"secret")
    make_junction(ws / "linked", outside)

    summary = store.capture(str(ws), "t1", "r1")

    assert summary["snapshot_id"] == "snap-r1"
    assert summary["status"] == "ok"
    assert summary["file_count"] == 2
    assert _rel_paths(store, "snap-r1") == {"src/a.py", "README.md"}


def test_second_snapshot_reuses_blobs(store, db: Path, ws):
    """Content addressing dedupes: unchanged files add no blob, and one
    genuinely changed file adds exactly one blob - never a second copy of
    the whole tree."""
    first = store.capture(str(ws), "t1", "r1")
    blobs_after_first = _blob_files(db)
    assert first["file_count"] == 2

    # Same bytes, fresh mtime: every capture re-hashes, finds the same
    # digest, and stores nothing new.
    (ws / "src" / "a.py").write_bytes(b"print('a')\n")
    os.utime(ws / "src" / "a.py")
    store.capture(str(ws), "t1", "r2")
    assert _blob_files(db) == blobs_after_first

    # Different bytes: exactly one new blob appears, the others are reused.
    (ws / "src" / "a.py").write_bytes(b"print('changed')\n")
    store.capture(str(ws), "t1", "r3")
    blobs_after_change = _blob_files(db)
    assert len(blobs_after_change) == len(blobs_after_first) + 1


def test_full_restore_returns_every_file_to_snapshot_bytes(store, ws):
    """Rewritten, deleted, and untouched files alike: after a full restore
    each manifest file's bytes equal what the snapshot captured."""
    (ws / "extra" / "deep").mkdir(parents=True)
    (ws / "extra" / "deep" / "note.txt").write_bytes(b"note\n")
    store.capture(str(ws), "t1", "r1")

    (ws / "src" / "a.py").write_bytes(b"print(\"vandalized\")\n")
    (ws / "README.md").unlink()
    (ws / "extra" / "deep" / "note.txt").write_bytes(b"overwritten\n")

    result = store.restore("snap-r1", thread_id="t1")

    assert result["restored"] == 3
    assert (ws / "src" / "a.py").read_bytes() == b"print('a')\n"
    assert (ws / "README.md").read_bytes() == b"readme\n"
    assert (ws / "extra" / "deep" / "note.txt").read_bytes() == b"note\n"


def test_full_restore_deletes_files_created_after_the_snapshot(store, ws):
    """Files the walk covers but the manifest lacks were created after the
    snapshot: a full restore removes them (and the directories they made),
    leaving everything else untouched."""
    store.capture(str(ws), "t1", "r1")

    (ws / "generated.txt").write_bytes(b"new\n")
    (ws / "build").mkdir()
    (ws / "build" / "out.js").write_bytes(b"built\n")

    result = store.restore("snap-r1", thread_id="t1")

    assert result["deleted"] == 2
    assert not (ws / "generated.txt").exists()
    assert not (ws / "build").exists()
    assert (ws / "src" / "a.py").read_bytes() == b"print('a')\n"
    assert (ws / "README.md").read_bytes() == b"readme\n"


def test_restore_takes_a_reversible_pre_restore_snapshot(store, ws):
    """Every restore first snapshots the current tree, so the rollback
    itself rolls back: restoring the pre-restore snapshot returns the
    workspace to the state the first restore destroyed."""
    store.capture(str(ws), "t1", "r1")
    (ws / "src" / "a.py").write_bytes(b"print('later')\n")
    (ws / "added.txt").write_bytes(b"added\n")

    result = store.restore("snap-r1", thread_id="t1")
    pre_id = result["pre_restore_snapshot_id"]
    assert pre_id is not None
    assert store.get(pre_id)["reason"] == REASON_PRE_RESTORE
    assert not (ws / "added.txt").exists()
    assert (ws / "src" / "a.py").read_bytes() == b"print('a')\n"

    undone = store.restore(pre_id, thread_id="t1")
    assert undone["restored"] == 3
    assert undone["deleted"] == 0
    assert (ws / "src" / "a.py").read_bytes() == b"print('later')\n"
    assert (ws / "added.txt").read_bytes() == b"added\n"
    assert (ws / "README.md").read_bytes() == b"readme\n"


def test_paths_restore_touches_only_the_listed_files(store, ws):
    """A listed path present in the manifest is rolled back alone; a
    listed path absent from the manifest is deleted; everything else,
    including other post-snapshot files, stays exactly as it is."""
    store.capture(str(ws), "t1", "r1")
    (ws / "src" / "a.py").write_bytes(b"print('edited')\n")
    (ws / "other-new.txt").write_bytes(b"keep me\n")

    only_a = store.restore("snap-r1", thread_id="t1", paths=["src/a.py"])
    assert only_a["restored"] == 1
    assert only_a["deleted"] == 0
    assert (ws / "src" / "a.py").read_bytes() == b"print('a')\n"
    assert (ws / "other-new.txt").read_bytes() == b"keep me\n"

    remove_new = store.restore("snap-r1", thread_id="t1", paths=["other-new.txt"])
    assert remove_new["deleted"] == 1
    assert not (ws / "other-new.txt").exists()
    assert (ws / "src" / "a.py").read_bytes() == b"print('a')\n"


def test_retention_prunes_oldest_and_collects_its_blobs(tmp_path: Path, ws):
    """Past the per-workspace cap the oldest snapshot row goes, and blob
    files only it referenced leave the disk; content newer snapshots still
    reference survives."""
    db_dir = tmp_path / "dbs"
    db_dir.mkdir()
    db = db_dir / "snap.db"
    store = SnapshotStore(db, max_snapshots=3)
    marker = ws / "marker.txt"

    digests: list[str] = []
    for generation in range(4):
        content = f"generation-{generation}\n".encode()
        marker.write_bytes(content)
        digests.append(hashlib.sha256(content).hexdigest())
        store.capture(str(ws), "t1", f"r{generation}")

    assert store.get("snap-r0") is None  # pruned: oldest beyond the cap
    assert store.get("snap-r1") is not None
    on_disk = {p.name for p in _blob_files(db)}
    assert digests[0][2:] not in on_disk  # exclusively the pruned one's
    assert digests[1][2:] in on_disk
    assert digests[3][2:] in on_disk


def test_truncated_snapshot_discloses_and_refuses_full_restore(tmp_path: Path, ws):
    """Files past the total budget are skipped, the snapshot says
    truncated with a nonzero skipped count, is flagged not restorable,
    and a full restore of it is refused - it would delete what it never
    captured. A listed manifest path still restores."""
    db_dir = tmp_path / "dbs"
    db_dir.mkdir()
    store = SnapshotStore(db_dir / "snap.db", max_total_bytes=10)

    summary = store.capture(str(ws), "t1", "r1")
    assert summary["status"] == STATUS_TRUNCATED
    assert summary["skipped_count"] > 0
    listed = store.list_for_thread("t1")
    assert listed[0]["restorable"] is False

    with pytest.raises(SnapshotError) as full:
        store.restore("snap-r1", thread_id="t1")
    assert full.value.code == "SNAPSHOT_TRUNCATED"

    # A path the manifest does list is proven present at snapshot time.
    (ws / "README.md").write_bytes(b"edited\n")
    partial = store.restore("snap-r1", thread_id="t1", paths=["README.md"])
    assert partial["restored"] == 1
    assert (ws / "README.md").read_bytes() == b"readme\n"


def test_escaping_restore_path_is_refused_without_disk_changes(store, ws):
    """A restore path resolving outside the workspace cage is a structured
    refusal before anything is written: no file appears outside, the
    workspace is untouched, and no extra snapshot row lands."""
    store.capture(str(ws), "t1", "r1")
    rows_before = len(store.list_for_thread("t1"))

    with pytest.raises(SnapshotError) as escaped:
        store.restore("snap-r1", thread_id="t1", paths=["../outside.txt"])
    assert escaped.value.code == "PATH_OUTSIDE_WORKSPACE"

    assert not (ws.parent / "outside.txt").exists()
    assert (ws / "src" / "a.py").read_bytes() == b"print('a')\n"
    assert len(store.list_for_thread("t1")) == rows_before

    # An absolute path is just another escape: same structured refusal.
    with pytest.raises(SnapshotError) as absolute:
        store.restore("snap-r1", thread_id="t1", paths=["C:/Windows/system32/config"])
    assert absolute.value.code == "PATH_OUTSIDE_WORKSPACE"


def test_memory_mode_takes_no_snapshots(tmp_path: Path):
    """db_path=None degrades like every other persisted structure here:
    capture is a no-op, listings are empty, restore refuses structured."""
    store = SnapshotStore(None)
    assert store.capture(str(tmp_path), "t", "r") is None
    assert store.list_for_thread("t") == []
    with pytest.raises(SnapshotError) as unavailable:
        store.restore("snap-r", thread_id="t")
    assert unavailable.value.code == "SNAPSHOTS_UNAVAILABLE"


def test_remove_thread_drops_rows_and_keeps_shared_blobs(store, ws):
    """Deleting one thread's snapshots keeps blobs other threads still
    reference and collects the ones nobody does."""
    store.capture(str(ws), "t1", "r1")
    store.capture(str(ws), "t2", "r2")

    removed = store.remove_thread("t1")

    assert removed == 1
    assert store.list_for_thread("t1") == []
    assert [row["snapshot_id"] for row in store.list_for_thread("t2")] == ["snap-r2"]
    # The README blob is shared by both captures and stays for t2's sake.
    rows = store.conn.execute(
        "SELECT sha256 FROM snapshot_files WHERE snapshot_id='snap-r2' "
        "AND rel_path='README.md'"
    ).fetchall()
    assert store._blob_path(rows[0][0]).is_file()


def test_unknown_snapshot_and_missing_workspace_refuse(store, ws, tmp_path: Path):
    """Unknown ids and vanished workspaces are structured refusals."""
    with pytest.raises(SnapshotError) as unknown:
        store.restore("snap-nope", thread_id="t1")
    assert unknown.value.code == "SNAPSHOT_UNKNOWN"
    with pytest.raises(SnapshotError) as missing:
        store.capture(str(tmp_path / "gone"), "t1", "r1")
    assert missing.value.code == "WORKSPACE_MISSING"


def test_full_restore_survives_a_case_only_rename(store, ws):
    """A file renamed on disk with only a casing change still matches its
    manifest key case-insensitively: the full restore rewrites it instead
    of listing it as created-after-snapshot and deleting the only copy."""
    (ws / "README.md").unlink()
    cased = ws / "readme.md"
    cased.write_bytes(b"lower original\n")
    store.capture(str(ws), "t1", "r1")
    # A two-step rename because some filesystems refuse a direct
    # case-only rename; the manifest key stays "readme.md".
    cased.rename(ws / "readme.md.case-swap")
    (ws / "readme.md.case-swap").rename(ws / "README.md")
    assert (ws / "README.md").read_bytes() == b"lower original\n"

    result = store.restore("snap-r1", thread_id="t1")

    assert result["deleted"] == 0
    assert (ws / "README.md").exists()
    assert (ws / "README.md").read_bytes() == b"lower original\n"


def test_wrong_case_paths_restore_maps_to_the_manifest_entry(store, ws):
    """A listed path spelled with the wrong casing must resolve to its
    manifest entry and be restored - not fall into the delete branch that
    unlinks the real file behind the case-insensitive filesystem."""
    store.capture(str(ws), "t1", "r1")
    (ws / "README.md").write_bytes(b"vandalized\n")

    result = store.restore("snap-r1", thread_id="t1", paths=["readme.md"])

    assert result["restored"] == 1
    assert result["deleted"] == 0
    assert (ws / "README.md").read_bytes() == b"readme\n"


def test_unreadable_file_disclosed_as_truncated(store, ws, monkeypatch):
    """A file whose content cannot be read (an exclusive lock held by an
    editor, a scanner, a vanish race) must not pass as a complete capture:
    the snapshot is marked truncated, because a later full restore deletes
    exactly what a complete manifest provably lacks."""
    original = Path.read_bytes

    def refusing(self: Path) -> bytes:
        if self.name == "README.md":
            raise PermissionError(13, "the process cannot access the file")
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", refusing)
    summary = store.capture(str(ws), "t1", "r1")
    assert summary["status"] == STATUS_TRUNCATED
    assert summary["skipped_count"] >= 1
    assert _rel_paths(store, "snap-r1") == {"src/a.py"}
    monkeypatch.undo()
    with pytest.raises(SnapshotError) as full:
        store.restore("snap-r1", thread_id="t1")
    assert full.value.code == "SNAPSHOT_TRUNCATED"


def test_restore_of_oldest_at_retention_cap_succeeds(tmp_path: Path, ws):
    """A full restore of the oldest snapshot at the retention cap must not
    have its own target evicted (and its blobs collected) by the pre-restore
    capture: every file comes back and the target row survives."""
    db_dir = tmp_path / "dbs"
    db_dir.mkdir()
    store = SnapshotStore(db_dir / "snap.db", max_snapshots=3)
    marker = ws / "marker.txt"
    for generation in range(3):
        marker.write_bytes(f"generation-{generation}\n".encode())
        store.capture(str(ws), "t1", f"r{generation}")

    result = store.restore("snap-r0", thread_id="t1")

    assert result["skipped"] == 0
    assert store.get("snap-r0") is not None
    assert marker.read_bytes() == b"generation-0\n"
    store.close()


def test_protected_git_path_is_refused_by_the_paths_restore(store, ws):
    """A .git path never enters a manifest, so a listed one would fall
    straight into the delete branch; the write protection the edit tools
    enforce refuses it as a structured error with the file untouched."""
    (ws / ".git").mkdir()
    (ws / ".git" / "config").write_bytes(b"[core]\n")
    store.capture(str(ws), "t1", "r1")

    with pytest.raises(SnapshotError) as refused:
        store.restore("snap-r1", thread_id="t1", paths=[".git/config"])
    assert refused.value.code == "PROTECTED_PATH"
    assert (ws / ".git" / "config").read_bytes() == b"[core]\n"


def test_forged_mtime_still_records_the_bytes_on_disk(store, ws):
    """Editing a file back to the same size and restoring its old mtime
    (touch -r / cp -p through the shell channel) must not let a stale
    digest ride along: the capture records the hash of what is actually
    on disk, so a later restore never silently reverts the edit."""
    target = ws / "src" / "a.py"
    store.capture(str(ws), "t1", "r1")
    stat_before = target.stat()
    target.write_bytes(b"print('b')\n")  # same length as print('a')\n
    os.utime(
        target, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns)
    )
    assert target.stat().st_mtime_ns == stat_before.st_mtime_ns

    store.capture(str(ws), "t1", "r2")

    row = store.conn.execute(
        "SELECT sha256 FROM snapshot_files WHERE snapshot_id='snap-r2' "
        "AND rel_path='src/a.py'"
    ).fetchone()
    assert row[0] == hashlib.sha256(b"print('b')\n").hexdigest()


def test_full_restore_refused_when_current_tree_exceeds_walk_cap(
    store, ws, monkeypatch
):
    """A current tree too big for the walk cannot prove which files are
    new: the full restore refuses instead of deleting from a partial scan,
    and the workspace is left untouched."""
    from alkaid.runtime import snapshots as snapshots_module

    store.capture(str(ws), "t1", "r1")
    monkeypatch.setattr(snapshots_module, "MAX_WALK_ENTRIES", 2)
    (ws / "new-a.txt").write_bytes(b"1\n")
    (ws / "new-b.txt").write_bytes(b"2\n")

    with pytest.raises(SnapshotError) as refused:
        store.restore("snap-r1", thread_id="t1")
    assert refused.value.code == "SNAPSHOT_TRUNCATED"
    assert (ws / "new-a.txt").exists()
    assert (ws / "new-b.txt").exists()
    assert (ws / "README.md").read_bytes() == b"readme\n"


def test_emptied_manifest_refuses_instead_of_deleting_the_tree(store, ws):
    """A manifest emptied underneath the restore (a concurrent thread
    removal deleting the snapshot's rows after the summary row was read)
    is refused: an empty manifest would make a full restore interpret the
    whole tree as created-after-snapshot."""
    store.capture(str(ws), "t1", "r1")
    (ws / "generated.txt").write_bytes(b"new\n")
    store.conn.execute("DELETE FROM snapshot_files WHERE snapshot_id='snap-r1'")
    store.conn.commit()

    with pytest.raises(SnapshotError) as refused:
        store.restore("snap-r1", thread_id="t1")
    assert refused.value.code == "SNAPSHOT_UNKNOWN"
    assert (ws / "generated.txt").exists()
    assert (ws / "README.md").exists()
