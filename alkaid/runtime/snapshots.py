"""Per-run workspace snapshots and their user-driven restoration.

A snapshot is taken once per run, at the run boundary - after the
workspace guard, before the first model call - so it captures "the code
as it stood when this task started". Content is stored content-addressed
(sha256 blobs in a directory beside the database file, deliberately
outside any workspace so no model tool can reach it), while the manifest
(path, size, hash, mtime, mode per file) lives in SQLite next to the
other durable stores. Repeated snapshots deduplicate at blob level; every
capture re-hashes file content - a (size, mtime) shortcut would trust
timestamps the shell channel can forge back onto an edited file - so an
unchanged tree costs one read pass and no new blob writes.

Restoration is a human action (REST only, never a model tool): a full
restore returns the walkable tree to the snapshot's state - manifest
files are rewritten from their blobs and files the walk covers but the
manifest does not (created after the snapshot) are deleted. Before any
restore, a pre-restore snapshot of the current tree is taken
automatically, so every rollback is itself reversible by restoring that
snapshot. Ignored directories (.git, node_modules, caches) and reparse
points are outside both capture and deletion by construction: a restore
never touches what a snapshot never saw.

With ``db_path=None`` the store degrades to memory mode like every other
persisted thing here: captures return None, listings are empty, and a
restore attempt fails with a structured error instead of pretending.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat as stat_module
import tempfile
import threading
import time
from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path

from langchain_core.tools import ToolException

from alkaid.runtime.storage import _connect
from alkaid.tools._cage import normcase_plain, safe_resolve
from alkaid.tools.file_edit import (
    _EDIT_LOCK,
    _atomic_write_bytes,
    _reject_protected_path,
)
from alkaid.tools.filesystem import IGNORED_DIR_NAMES, MAX_WALK_ENTRIES, _is_reparse_point

MAX_SNAPSHOT_FILE_BYTES = 32 * 1024 * 1024
"""Ceiling for one file to enter a snapshot; larger files are skipped and
disclosed through the snapshot's skipped_count."""

MAX_SNAPSHOT_TOTAL_BYTES = 256 * 1024 * 1024
"""Budget for the summed size of one snapshot's files; files past it are
skipped and the snapshot is marked truncated."""

MAX_SNAPSHOTS_PER_WORKSPACE = 50
"""Retention cap per workspace (run-start and pre-restore snapshots
alike); the oldest snapshots beyond it are pruned and their unreferenced
blobs collected."""

BLOB_DIR_NAME = "alkaid_snapshots"
"""Directory (beside the database file, holding ``blobs/`` inside) where
snapshot content lives. Outside every workspace by placement, and the
walkers skip the name as well so a colocated database cannot make the
store snapshot itself."""

REASON_RUN_START = "run_start"
REASON_PRE_RESTORE = "pre_restore"

STATUS_OK = "ok"
STATUS_TRUNCATED = "truncated"

_SNAPSHOTS_DDL = f"""
CREATE TABLE IF NOT EXISTS snapshots (
  snapshot_id TEXT PRIMARY KEY,
  thread_id TEXT NOT NULL,
  run_id TEXT,
  workspace TEXT NOT NULL,
  reason TEXT NOT NULL DEFAULT '{REASON_RUN_START}',
  status TEXT NOT NULL,
  file_count INTEGER NOT NULL,
  total_bytes INTEGER NOT NULL,
  skipped_count INTEGER NOT NULL,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS snapshots_workspace
  ON snapshots(workspace, created_at);
CREATE TABLE IF NOT EXISTS snapshot_files (
  snapshot_id TEXT NOT NULL,
  rel_path TEXT NOT NULL,
  size INTEGER NOT NULL,
  sha256 TEXT NOT NULL,
  mtime_ns INTEGER NOT NULL,
  mode INTEGER NOT NULL,
  PRIMARY KEY (snapshot_id, rel_path)
);
CREATE TABLE IF NOT EXISTS snapshot_restores (
  restore_id TEXT PRIMARY KEY,
  thread_id TEXT NOT NULL,
  snapshot_id TEXT NOT NULL,
  paths_json TEXT,
  pre_restore_snapshot_id TEXT,
  restored_count INTEGER NOT NULL,
  deleted_count INTEGER NOT NULL,
  skipped_count INTEGER NOT NULL,
  created_at REAL NOT NULL
);
"""

_HASH_CHUNK_BYTES = 1024 * 1024
_BLOB_TMP_PREFIX = ".blob-tmp-"

_STORE_LOCK = threading.RLock()
"""Process-wide serialization of snapshot mutations: blob writes, manifest
commits, retention pruning, and blob GC. A freshly written (or reused) blob
is unreferenced from the database's point of view until the manifest that
names it commits, so a reference-counted GC running in another store
instance - the server opens one per request - could delete it mid-capture.
Reentrant because pruning and GC run inside an already-locked capture; the
single-process server assumption is the same one the run registry makes."""


class SnapshotError(Exception):
    """A structured refusal or failure of a snapshot operation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class SnapshotUnknownError(SnapshotError):
    """No snapshot exists under the requested id."""

    def __init__(self, snapshot_id: str) -> None:
        super().__init__("SNAPSHOT_UNKNOWN", f"no snapshot {snapshot_id!r}")


def new_restore_id() -> str:
    """A unique restore audit id (mirror of the runner's run-id shape)."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return f"res-{stamp}-{time.time_ns() % 1_000_000:06d}"


def _clean_rel_path(path: str) -> str:
    """Normalize a workspace-relative path, refusing escaping forms.

    Backslashes become forward slashes, a leading "./" is dropped, and
    absolute or ``..``-containing paths are rejected before any filesystem
    call - the same rule the glob tools apply to model-supplied patterns.
    """
    if not isinstance(path, str) or not path.strip():
        raise SnapshotError("INVALID_ARGUMENT", "snapshot paths must be non-empty strings")
    if "\x00" in path:
        raise SnapshotError("INVALID_ARGUMENT", f"path contains a NUL byte: {path!r}")
    normalized = path.replace("\\", "/")
    if normalized.startswith(("/", "//")) or (len(normalized) > 1 and normalized[1] == ":"):
        raise SnapshotError("INVALID_ARGUMENT", f"path must be workspace-relative: {path!r}")
    parts = [p for p in normalized.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise SnapshotError("INVALID_ARGUMENT", f"path must not contain '..': {path!r}")
    if not parts:
        raise SnapshotError("INVALID_ARGUMENT", f"path has no components: {path!r}")
    return "/".join(parts)


def _tool_error_parts(exc: ToolException) -> tuple[str, str]:
    """Unpack a tools' structured ToolException into (code, message)."""
    try:
        payload = json.loads(str(exc.args[0]) if exc.args else "{}")
        code = payload.get("error", {}).get("code", "INVALID_ARGUMENT")
        message = payload.get("error", {}).get("message", str(exc))
    except (TypeError, ValueError):
        code, message = "INVALID_ARGUMENT", str(exc)
    return str(code), str(message)


def _restore_rel_path(root: Path, raw: str) -> str:
    """Clean one user-supplied restore path, refusing escapes and .git.

    The cage check runs on the raw path first (so an escaping form reports
    the escape itself), then the resolved target is screened against the
    version-control write protection the edit tools enforce - a path under
    .git never enters a manifest, so without this screen a listed .git path
    would fall into the restore's delete branch and unlink real history.
    The cleaner then canonicalizes what stayed inside.
    """
    try:
        candidate = safe_resolve(root, raw)
        _reject_protected_path(root, candidate)
    except ToolException as exc:
        code, message = _tool_error_parts(exc)
        raise SnapshotError(code, message) from None
    return _clean_rel_path(raw)


class SnapshotStore:
    """Manifest tables plus the content-addressed blob directory.

    One connection, opened with the shared WAL/timeout discipline. The
    writers are low-frequency by design (the runner's per-run capture and
    the user-driven restore endpoint), the same multi-writer pattern the
    thread registry uses; concurrent access rides on WAL, the shared
    busy-wait ceiling, and the module-wide mutation lock that keeps one
    instance's blob GC from racing another's in-flight capture.
    """

    def __init__(
        self,
        db_path: str | Path | None,
        *,
        max_file_bytes: int = MAX_SNAPSHOT_FILE_BYTES,
        max_total_bytes: int = MAX_SNAPSHOT_TOTAL_BYTES,
        max_snapshots: int = MAX_SNAPSHOTS_PER_WORKSPACE,
    ) -> None:
        self._max_file_bytes = max_file_bytes
        self._max_total_bytes = max_total_bytes
        self._max_snapshots = max_snapshots
        if db_path is None:
            self.conn: sqlite3.Connection | None = None
            self._blobs_dir: Path | None = None
            return
        self.conn = _connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SNAPSHOTS_DDL)
        self.conn.commit()
        self._blobs_dir = (
            Path(db_path).expanduser().resolve().parent / BLOB_DIR_NAME / "blobs"
        )

    # -- capture -----------------------------------------------------------

    def capture(
        self,
        workspace: str | Path,
        thread_id: str,
        run_id: str | None,
        *,
        snapshot_id: str | None = None,
        reason: str = REASON_RUN_START,
        extra_protect: Iterable[str] = (),
    ) -> dict | None:
        """Snapshot the workspace tree into blobs plus a manifest row.

        Returns the summary dict (snapshot_id, file_count, total_bytes,
        status, skipped_count), or None in memory mode. Files above the
        per-file ceiling or past the total budget are skipped and the
        snapshot is marked truncated; so is any file whose metadata or
        content could not be read (a lock held by an editor or scanner) -
        an incomplete snapshot is always disclosed, never silently
        partial, because a later full restore deletes what a complete
        manifest provably lacks.

        ``extra_protect`` names snapshots that retention pruning must
        keep alive alongside this one - the snapshot a restore is reading,
        which its own pre-restore capture could otherwise evict at the cap.
        """
        if self.conn is None:
            return None
        root = self._existing_root(workspace)
        key = normcase_plain(root)
        sid = snapshot_id or f"snap-{run_id}"

        entries: list[tuple[str, int, str, int, int]] = []
        skipped = 0
        total = 0
        truncated = False
        files, walk_truncated, links = self._walk_files(root)
        truncated = walk_truncated
        skipped += links  # reparse points are seen but never captured

        with _STORE_LOCK:
            for path in sorted(files):
                rel = path.relative_to(root).as_posix()
                try:
                    file_stat = path.stat(follow_symlinks=False)
                except OSError:
                    skipped += 1
                    truncated = True
                    continue
                if not stat_module.S_ISREG(file_stat.st_mode):
                    continue
                if file_stat.st_size > self._max_file_bytes:
                    skipped += 1
                    truncated = True
                    continue
                try:
                    data = path.read_bytes()
                except OSError:
                    skipped += 1
                    truncated = True
                    continue
                # The read size is the authority, not the earlier stat: a
                # file grown between the two would else blow the ceilings
                # after the check already passed.
                size = len(data)
                if size > self._max_file_bytes or total + size > self._max_total_bytes:
                    skipped += 1
                    truncated = True
                    continue
                digest = self._store_blob(data)
                entries.append(
                    (
                        rel,
                        size,
                        digest,
                        file_stat.st_mtime_ns,
                        stat_module.S_IMODE(file_stat.st_mode),
                    )
                )
                total += size

            self.conn.execute(
                "INSERT OR REPLACE INTO snapshots "
                "(snapshot_id, thread_id, run_id, workspace, reason, status, "
                " file_count, total_bytes, skipped_count, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    sid,
                    thread_id,
                    run_id,
                    key,
                    reason,
                    STATUS_TRUNCATED if truncated else STATUS_OK,
                    len(entries),
                    total,
                    skipped,
                    time.time(),
                ),
            )
            self.conn.execute("DELETE FROM snapshot_files WHERE snapshot_id=?", (sid,))
            self.conn.executemany(
                "INSERT INTO snapshot_files "
                "(snapshot_id, rel_path, size, sha256, mtime_ns, mode) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [(sid, *entry) for entry in entries],
            )
            self.conn.commit()
            self._prune(key, protect={sid, *extra_protect})
        return {
            "snapshot_id": sid,
            "file_count": len(entries),
            "total_bytes": total,
            "status": STATUS_TRUNCATED if truncated else STATUS_OK,
            "skipped_count": skipped,
        }

    # -- restore -----------------------------------------------------------

    def restore(
        self,
        snapshot_id: str,
        *,
        thread_id: str,
        paths: list[str] | None = None,
        restore_id: str | None = None,
    ) -> dict:
        """Restore one snapshot; a human rollback, always reversible.

        Without ``paths`` the walkable tree returns to the snapshot's
        state: manifest files are rewritten from their blobs and files
        the walk covers but the manifest lacks are deleted. With
        ``paths`` only those files are touched - a listed path that is
        absent from the manifest did not exist at snapshot time and is
        deleted. Manifest membership is compared case-insensitively, so a
        file renamed on disk with only a casing change is neither deleted
        as "new" nor matched to the wrong entry. Before anything changes,
        a pre-restore snapshot of the current tree is captured so the
        rollback itself can be undone.
        """
        if self.conn is None:
            raise SnapshotError(
                "SNAPSHOTS_UNAVAILABLE", "snapshots require a durable database"
            )
        row = self.get(snapshot_id)
        if row is None:
            raise SnapshotUnknownError(snapshot_id)
        root = self._existing_root(row["workspace"])
        manifest = self._manifest(snapshot_id)
        if row["file_count"] != len(manifest):
            # The row and its manifest are written in one transaction, so
            # a mismatch means the rows were emptied underneath this read
            # (a concurrent thread removal); an empty manifest would make
            # a full restore delete the whole tree as "created after".
            raise SnapshotUnknownError(snapshot_id)
        # Case-folded index: on case-insensitive filesystems a disk entry
        # spelled differently from its manifest key is the same file.
        manifest_by_case = {os.path.normcase(rel): rel for rel in manifest}
        rid = restore_id or new_restore_id()

        if paths:
            # Each listed path is caged and screened against the .git
            # write protection before anything touches the disk - a .git
            # path never enters a manifest, so it would otherwise fall
            # straight into the delete branch below.
            cleaned: list[str] = []
            for raw in paths:
                cleaned.append(_restore_rel_path(root, raw))
            if row["status"] != STATUS_OK:
                # A truncated manifest cannot prove a missing path was
                # absent at snapshot time - it may simply have been skipped.
                for cleaned_path in cleaned:
                    if os.path.normcase(cleaned_path) not in manifest_by_case:
                        raise SnapshotError(
                            "SNAPSHOT_TRUNCATED",
                            f"snapshot {snapshot_id!r} is truncated; path "
                            f"{cleaned_path!r} cannot be proven absent at "
                            "snapshot time",
                        )
            restore_rels: list[str] = []
            delete_rels: list[str] = []
            for cleaned_path in cleaned:
                mapped = manifest_by_case.get(os.path.normcase(cleaned_path))
                if mapped is not None:
                    restore_rels.append(mapped)
                else:
                    delete_rels.append(cleaned_path)
        else:
            if row["status"] != STATUS_OK:
                raise SnapshotError(
                    "SNAPSHOT_TRUNCATED",
                    f"snapshot {snapshot_id!r} is truncated; a full restore "
                    "would delete files the snapshot never captured - "
                    "restore specific paths instead",
                )
            restore_rels = sorted(manifest)
            current, current_truncated, _links = self._walk_files(root)
            if current_truncated:
                # An incompletely scanned current tree cannot prove which
                # files are new; deleting from a partial walk would spare
                # files past the cap while claiming a full rollback.
                raise SnapshotError(
                    "SNAPSHOT_TRUNCATED",
                    f"the current tree of {str(root)!r} exceeds the walk "
                    "cap; a full restore could delete files its scan never "
                    "saw - shrink the tree and retry",
                )
            present = {p.relative_to(root).as_posix() for p in current}
            delete_rels = [
                rel for rel in sorted(present) if os.path.normcase(rel) not in manifest_by_case
            ]

        pre = self.capture(
            root,
            thread_id,
            None,
            snapshot_id=f"pre-{rid}",
            reason=REASON_PRE_RESTORE,
            extra_protect=(snapshot_id,),
        )
        pre_id = pre["snapshot_id"] if pre is not None else None

        restored = deleted = skipped = 0
        with _EDIT_LOCK:
            root_norm = normcase_plain(root.resolve())
            for rel in restore_rels:
                size, digest, mode = manifest[rel]
                blob = self._blob_path(digest)
                if not blob.is_file():
                    skipped += 1
                    continue
                target = root / rel
                try:
                    if self._current_digest(target, size) == digest:
                        restored += 1
                        continue
                    data = blob.read_bytes()
                    if hashlib.sha256(data).hexdigest() != digest:
                        # A torn blob (power loss without fsync) must never
                        # reach the workspace: skip it, disclose the count.
                        skipped += 1
                        continue
                    _atomic_write_bytes(root, root_norm, target, data)
                    with suppress(OSError):
                        os.chmod(target, mode)
                    restored += 1
                except (OSError, ToolException):
                    # A locked file or a mid-write cage violation: skipped,
                    # disclosed in the result, never fatal to the rest.
                    skipped += 1
            touched_parents = set()
            for rel in delete_rels:
                target = root / rel
                try:
                    if target.is_dir() and not target.is_symlink():
                        with suppress(OSError):
                            os.rmdir(target)  # an empty dir left behind
                            deleted += 1
                            touched_parents.add(target.parent)
                            continue
                        skipped += 1
                        continue
                    target.unlink()
                    deleted += 1
                    touched_parents.add(target.parent)
                except FileNotFoundError:
                    continue
                except OSError:
                    skipped += 1
            if not paths:
                self._prune_empty_dirs(root, touched_parents)

        self.conn.execute(
            "INSERT OR REPLACE INTO snapshot_restores "
            "(restore_id, thread_id, snapshot_id, paths_json, "
            " pre_restore_snapshot_id, restored_count, deleted_count, "
            " skipped_count, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                rid,
                thread_id,
                snapshot_id,
                json.dumps(paths, ensure_ascii=False) if paths else None,
                pre_id,
                restored,
                deleted,
                skipped,
                time.time(),
            ),
        )
        self.conn.commit()
        return {
            "restore_id": rid,
            "pre_restore_snapshot_id": pre_id,
            "restored": restored,
            "deleted": deleted,
            "skipped": skipped,
        }

    # -- queries -----------------------------------------------------------

    def get(self, snapshot_id: str) -> dict | None:
        """One snapshot's summary row, or None when the id is unknown."""
        if self.conn is None:
            return None
        row = self.conn.execute(
            "SELECT * FROM snapshots WHERE snapshot_id=?", (snapshot_id,)
        ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def list_for_thread(self, thread_id: str) -> list[dict]:
        """A thread's snapshots, newest first, with the restorable flag."""
        if self.conn is None:
            return []
        rows = self.conn.execute(
            "SELECT * FROM snapshots WHERE thread_id=? ORDER BY created_at DESC, snapshot_id",
            (thread_id,),
        ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    # -- lifecycle ---------------------------------------------------------

    def remove_thread(self, thread_id: str) -> int:
        """Drop one thread's snapshots and restore audit rows.

        Blobs go through the same reference-counted GC as pruning: only
        content no remaining snapshot references is deleted, so snapshots
        of other threads in a shared workspace keep their blobs.
        """
        if self.conn is None:
            return 0
        with _STORE_LOCK:
            rows = self.conn.execute(
                "SELECT snapshot_id FROM snapshots WHERE thread_id=?", (thread_id,)
            ).fetchall()
            for (snapshot_id,) in rows:
                self.conn.execute(
                    "DELETE FROM snapshot_files WHERE snapshot_id=?", (snapshot_id,)
                )
            self.conn.execute("DELETE FROM snapshots WHERE thread_id=?", (thread_id,))
            self.conn.execute(
                "DELETE FROM snapshot_restores WHERE thread_id=?", (thread_id,)
            )
            self.conn.commit()
            removed = len(rows)
            if removed:
                self._gc_blobs()
        return removed

    def close(self) -> None:
        """Close this store's connection (a no-op in memory mode)."""
        if self.conn is not None:
            self.conn.close()

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        record = dict(row)
        record["restorable"] = record["status"] == STATUS_OK
        return record

    def _existing_root(self, workspace: str | Path) -> Path:
        """The resolved workspace directory, refusing a vanished one."""
        try:
            root = Path(str(workspace)).resolve()
        except OSError as exc:
            raise SnapshotError("WORKSPACE_MISSING", f"cannot resolve workspace: {exc}") from None
        # A normcased key still resolves through the case-insensitive
        # filesystem to the real directory; a deleted one must refuse.
        if not root.is_dir():
            raise SnapshotError(
                "WORKSPACE_MISSING", f"workspace directory is gone: {workspace!r}"
            )
        return root

    def _manifest(self, snapshot_id: str) -> dict[str, tuple[int, str, int]]:
        """The snapshot's manifest as {rel_path: (size, sha256, mode)}."""
        assert self.conn is not None
        rows = self.conn.execute(
            "SELECT rel_path, size, sha256, mode FROM snapshot_files WHERE snapshot_id=?",
            (snapshot_id,),
        ).fetchall()
        return {row[0]: (row[1], row[2], row[3]) for row in rows}

    def _walk_files(self, root: Path) -> tuple[list[Path], bool, int]:
        """Regular files under root: ignored dirs skipped, links counted.

        The same traversal discipline as the listing tools - reparse
        points are never followed, each distinct directory is scanned
        once, and the walk is capped - so a snapshot covers exactly what
        the tools themselves can see.
        """
        files: list[Path] = []
        truncated = False
        links = 0
        scanned = 0
        seen_dirs: set[str] = set()
        stack: list[Path] = [root]
        while stack:
            current = stack.pop()
            try:
                rkey = normcase_plain(current.resolve())
            except OSError:
                continue
            if rkey in seen_dirs:
                continue
            seen_dirs.add(rkey)
            try:
                with os.scandir(current) as it:
                    children = list(it)
            except OSError:
                continue
            for entry in children:
                scanned += 1
                if scanned > MAX_WALK_ENTRIES:
                    truncated = True
                    stack.clear()
                    break
                if entry.name in IGNORED_DIR_NAMES or entry.name == BLOB_DIR_NAME:
                    continue
                try:
                    if _is_reparse_point(entry):
                        links += 1
                        continue
                    if entry.is_dir(follow_symlinks=True):
                        stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        files.append(Path(entry.path))
                except OSError:
                    continue
        return files, truncated, links

    def _blob_path(self, digest: str) -> Path:
        """The content-addressed blob file for one digest."""
        assert self._blobs_dir is not None
        return self._blobs_dir / digest[:2] / digest[2:]

    def _store_blob(self, data: bytes) -> str:
        """Hash content and persist it as a blob, deduplicated by name.

        The write goes through a temporary file and one rename, so a
        crash can only leave an orphan, never a half-named blob. Blob
        bytes are not fsynced per file - that costs milliseconds per
        unique file on this platform - because every blob is verified by
        digest at the one point it is trusted (restore), so a torn
        on-disk blob degrades to a disclosed skip, never corruption.
        """
        digest = hashlib.sha256(data).hexdigest()
        blob = self._blob_path(digest)
        if blob.is_file():
            return digest
        blob.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(blob.parent), prefix=_BLOB_TMP_PREFIX)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(tmp_path, blob)
        except OSError as exc:
            with suppress(OSError):
                tmp_path.unlink()
            raise SnapshotError("IO_ERROR", f"cannot store snapshot blob: {exc}") from None
        return digest

    @staticmethod
    def _current_digest(target: Path, expected_size: int) -> str | None:
        """Digest of a file whose size already matches, or None.

        Only called after the size comparison succeeded, so this reads at
        most the manifest's recorded size - the cheap way to leave
        already-restored files untouched (mtime and content survive).
        """
        try:
            if target.stat().st_size != expected_size:
                return None
            digest = hashlib.sha256()
            with target.open("rb") as handle:
                while chunk := handle.read(_HASH_CHUNK_BYTES):
                    digest.update(chunk)
            return digest.hexdigest()
        except OSError:
            return None

    def _prune(self, workspace_key: str, *, protect: Iterable[str] = ()) -> int:
        """Enforce the per-workspace retention cap, oldest first.

        ``protect`` keeps the named ids alive even when they are the
        oldest - the snapshot a restore is currently reading, plus the
        pre-restore capture being written, must never be evicted by the
        retention pass of that very capture.
        """
        assert self.conn is not None
        protect_set = set(protect)
        rows = self.conn.execute(
            "SELECT snapshot_id FROM snapshots WHERE workspace=? "
            "ORDER BY created_at, snapshot_id",
            (workspace_key,),
        ).fetchall()
        ids = [row[0] for row in rows]
        excess = [i for i in ids if i not in protect_set]
        excess = excess[: max(0, len(ids) - self._max_snapshots)]
        if not excess:
            return 0
        for snapshot_id in excess:
            self.conn.execute(
                "DELETE FROM snapshot_files WHERE snapshot_id=?", (snapshot_id,)
            )
            self.conn.execute(
                "DELETE FROM snapshots WHERE snapshot_id=?", (snapshot_id,)
            )
        self.conn.commit()
        self._gc_blobs()
        return len(excess)

    def _gc_blobs(self) -> int:
        """Delete blob files no snapshot references anymore."""
        assert self.conn is not None
        if self._blobs_dir is None or not self._blobs_dir.is_dir():
            return 0
        referenced = {
            row[0] for row in self.conn.execute("SELECT DISTINCT sha256 FROM snapshot_files")
        }
        removed = 0
        for shard in sorted(self._blobs_dir.iterdir()):
            if not shard.is_dir():
                continue
            for blob in sorted(shard.iterdir()):
                if shard.name + blob.name in referenced:
                    continue
                try:
                    blob.unlink()
                    removed += 1
                except OSError:
                    pass
            with suppress(OSError):
                shard.rmdir()
        return removed

    @staticmethod
    def _prune_empty_dirs(root: Path, touched_parents: set[Path]) -> None:
        """Remove directories a full restore emptied, bottom-up.

        Only directories that held a deleted file are considered. An
        rmdir on a non-empty directory fails, so directories the manifest
        still has files under protect themselves; the walk stops at the
        workspace root no matter what.
        """
        root_key = normcase_plain(root)
        for parent in sorted(touched_parents, key=lambda p: len(p.parts), reverse=True):
            current = parent
            while normcase_plain(current) != root_key:
                try:
                    os.rmdir(current)
                except OSError:
                    break
                current = current.parent
