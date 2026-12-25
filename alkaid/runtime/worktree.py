"""Git worktree lifecycle for thread-scoped task isolation.

A worktree gives one thread a private checkout of the base workspace's
repository: the run's tools are rooted there, every edit lands on a
dedicated branch, and the shared workspace stays untouched until a human
merges or discards the result. This module is the mechanism layer - one
manager over fixed-argv git subprocesses - while the REST surface that
decides WHO may call it lives in the server.

The git discipline follows the read-only git views: every invocation is a
fixed argv list, never a shell string, and no model-controlled value ever
reaches an option position (paths and refs ride behind their argument
slots). Unlike the views, these operations write - ``worktree add``,
``add``/``commit``, ``merge``, ``worktree remove`` - so they are driven by
explicit human actions, not model tool calls.

Merge safety: the conflict check runs ``git merge-tree --write-tree``
first, which computes the merge result without touching any working tree;
a conflict is reported with its file list while both trees keep their
bytes. Git older than 2.38 has no merge-tree, so the same guarantee is
reproduced with a trial ``merge --no-commit`` that is aborted on the
first sign of conflict. A clean check is completed by ``merge --no-ff``,
which always produces a merge commit tying the isolated work back to its
branch.

Worktree directories live outside the base workspace (default
``<base>/../.alkaid-worktrees/<repo>-<slug>``) so a full checkout never
pollutes the shared tree's git status, and a location guard refuses any
candidate that resolves inside the base workspace or contains it. The
base workspace must be the repository's top level: ``worktree add`` from
a subdirectory checks out the whole repository anyway, which would both
widen the run's cage past the subdirectory and drop the checkout inside
the shared tree - such bases are refused with NESTED_GIT_REPO. Slugs
are six hex characters: branch names and directory prefixes stay short
enough for Windows path-length limits even in deep repository trees.
"""

from __future__ import annotations

import re
import secrets
import subprocess
from pathlib import Path

from langchain_core.tools import ToolException

from alkaid.runtime.process_env import sanitized_child_env
from alkaid.tools._cage import inside_cage, normcase_plain
from alkaid.tools.git_tools import resolve_git

WORKTREES_DIR_NAME = ".alkaid-worktrees"
"""Default parent directory name, created next to the base workspace."""

SLUG_HEX_CHARS = 6
"""Slug length shared by the branch name and the directory suffix; short
by design so the worktree prefix cannot push deep paths past Windows
MAX_PATH."""

MAX_ACTIVE_WORKTREES = 8
"""Ceiling on concurrently active worktrees per installation, enforced by
the composition layer that owns the store; a constant here so the policy
lives beside the mechanism."""

WORKTREE_WRITE_TIMEOUT_S = 60.0
"""Wall-clock budget for the mutating operations (create, merge, discard)."""

WORKTREE_READ_TIMEOUT_S = 15.0
"""Wall-clock budget for the read-only operations (rev-parse, status)."""

WORKTREE_STATUS_ACTIVE = "active"
WORKTREE_STATUS_MERGED = "merged"
WORKTREE_STATUS_DISCARDED = "discarded"

AUTO_COMMIT_MESSAGE = "auto-commit worktree changes before merge"
"""Commit message used when a dirty worktree is committed prior to a
merge; the branch name in the merge commit ties it to this record."""

_BASE_CONFIG = ("-c", "core.quotepath=false", "-c", "core.fsmonitor=false")
"""Config applied to every invocation, mirroring the git views: quotepath
keeps non-ASCII paths readable and fsmonitor=false stops repository
config from summoning a background hook process."""

_CONFLICT_IN_RE = re.compile(r"^CONFLICT\b.*\bin\s+(.+)$", re.MULTILINE)

_LOCK_MARKERS = ("index.lock", "another git process")
"""stderr fragments that identify a competing git process rather than a
real failure; surfaced as GIT_LOCK so callers may retry."""

_BUSY_MARKERS = (
    "permission denied",
    "access is denied",
    "being used by another process",
    "failed to remove",
)
"""stderr fragments that identify a Windows file lock holding the
worktree directory (antivirus, indexer, a terminal task cwd)."""

_FALLBACK_USER_EMAIL = "alkaid@local"
_FALLBACK_USER_NAME = "Alkaid"
"""Identity the manager's own commits fall back to on a machine where no
user.email/user.name resolves from any git config - without it every
auto-commit and merge would fail on a pristine installation."""


class WorktreeError(Exception):
    """One structured worktree-operation failure.

    ``code`` names the refusal (the server maps known codes to 409
    detail payloads), ``message`` is the human-readable story, and
    ``detail`` carries structured evidence - the conflicted file list
    for CONFLICT, the dirty files for MAIN_DIRTY.
    """

    def __init__(self, code: str, message: str, detail: dict | None = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.detail = dict(detail or {})

    def __repr__(self) -> str:  # pragma: no cover - diagnostic sugar
        return f"WorktreeError(code={self.code!r}, message={self.message!r})"


_MERGE_TREE_MIN_VERSION = (2, 38)
"""First git release with ``merge-tree --write-tree``."""

_merge_tree_supported: bool | None = None
"""Cached capability probe; None means "not probed yet". Module-level so
tests can force the legacy fallback path deterministically."""


def _probe_merge_tree(git_exe: str) -> bool:
    """Whether the installed git speaks ``merge-tree --write-tree``."""
    try:
        cp = subprocess.run(
            [git_exe, "--version"],
            capture_output=True,
            timeout=WORKTREE_READ_TIMEOUT_S,
            env=sanitized_child_env(),
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    match = re.search(
        rb"git version (\d+)\.(\d+)", cp.stdout or b"", re.IGNORECASE
    )
    if match is None:
        return False
    return (int(match.group(1)), int(match.group(2))) >= _MERGE_TREE_MIN_VERSION


def _merge_tree_available() -> bool:
    """The cached answer, probing the installed git on first use."""
    global _merge_tree_supported
    if _merge_tree_supported is None:
        try:
            git_exe = resolve_git()
        except ToolException:
            return False
        _merge_tree_supported = _probe_merge_tree(git_exe)
    return _merge_tree_supported


class WorktreeManager:
    """Creates, inspects, merges, and discards git worktrees.

    Every method takes the paths and refs it operates on; nothing here
    reads thread state - the caller (the server surface) joins this
    mechanism with the worktree store and the run registry. All git
    traffic goes through one fixed-argv subprocess helper with the
    read/write timeout split above.
    """

    def __init__(
        self,
        *,
        write_timeout_s: float = WORKTREE_WRITE_TIMEOUT_S,
        read_timeout_s: float = WORKTREE_READ_TIMEOUT_S,
    ) -> None:
        self._write_timeout_s = write_timeout_s
        self._read_timeout_s = read_timeout_s

    # -- create -------------------------------------------------------------

    def create(
        self,
        base_workspace: str | Path,
        *,
        parent_dir: str | Path | None = None,
        slug: str | None = None,
    ) -> dict:
        """Create one worktree of the base workspace's HEAD, on a new branch.

        Returns the binding record (base workspace, worktree path,
        branch, base ref and commit) for the caller to persist. The
        directory is ``<parent>/<repo name>-<slug>`` with the parent
        defaulting to ``<toplevel>/../.alkaid-worktrees``, where toplevel
        is the repository root the base workspace must BE (a base inside
        the repository as a subdirectory is refused: its worktree would
        check out the whole repository, escaping the subdirectory's
        cage); a candidate that resolves outside its parent, inside the
        repository toplevel, or containing the base workspace is refused
        before git runs.
        """
        base = Path(base_workspace).resolve()
        head_commit, base_ref = self._head(base)
        toplevel = self._toplevel(base)
        parent = (
            Path(parent_dir).resolve()
            if parent_dir is not None
            else (toplevel.parent / WORKTREES_DIR_NAME).resolve()
        )
        chosen = (slug or secrets.token_hex(SLUG_HEX_CHARS // 2))[:SLUG_HEX_CHARS]
        if not re.fullmatch(r"[0-9a-f]+", chosen):
            raise WorktreeError(
                "INVALID_ARGUMENT",
                f"slug {chosen!r} must be 1-{SLUG_HEX_CHARS} lowercase hex characters",
            )
        worktree_path = (parent / f"{base.name}-{chosen}").resolve()
        self._guard_location(toplevel, parent, worktree_path)
        branch = f"alkaid/{chosen}"
        if worktree_path.exists():
            raise WorktreeError(
                "ALREADY_EXISTS",
                f"worktree directory {worktree_path} already exists",
                {"worktree_path": str(worktree_path)},
            )
        parent.mkdir(parents=True, exist_ok=True)
        cp = self._git(
            base,
            self._write_timeout_s,
            "worktree", "add", "-b", branch, str(worktree_path), "HEAD",
        )
        if cp.returncode != 0:
            stderr = self._stderr(cp)
            if "already exists" in stderr.lower():
                raise WorktreeError(
                    "ALREADY_EXISTS",
                    f"git refused to create {branch} or {worktree_path}: "
                    "the branch or directory already exists",
                    {"stderr": stderr[:500]},
                )
            self._raise_git_error(cp, "worktree add")
        return {
            "base_workspace": str(base),
            "worktree_path": str(worktree_path),
            "branch": branch,
            "base_ref": base_ref,
            "base_commit": head_commit,
        }

    # -- state --------------------------------------------------------------

    def state(
        self, base_workspace: str | Path, *, worktree_path: str | Path, branch: str
    ) -> dict:
        """Inspect one worktree: dirty files and commits ahead of the base.

        Fail-closed when the directory or the branch is gone (a user
        deleted either by hand): the caller must surface WORKTREE_MISSING
        and offer a rebuild, never silently fall back to the shared
        workspace.
        """
        base = Path(base_workspace).resolve()
        _, base_ref = self._head(base)
        worktree = Path(worktree_path).resolve()
        if not worktree.is_dir():
            raise WorktreeError(
                "WORKTREE_MISSING",
                f"worktree directory {worktree_path} does not exist; "
                "discard the worktree record and create a new one",
                {"worktree_path": str(worktree)},
            )
        listed = self._git(
            base, self._read_timeout_s, "branch", "--list", branch
        )
        self._raise_git_error(listed, "branch --list")
        if not listed.stdout.decode("utf-8", errors="replace").strip():
            raise WorktreeError(
                "WORKTREE_MISSING",
                f"branch {branch} no longer exists in the repository",
                {"branch": branch},
            )
        dirty = self._porcelain(worktree)
        ahead = self._git(
            base,
            self._read_timeout_s,
            "rev-list", "--count", f"HEAD..{branch}",
        )
        self._raise_git_error(ahead, "rev-list")
        return {
            "worktree_path": str(worktree),
            "branch": branch,
            "base_branch": base_ref,
            "dirty_files": [entry["path"] for entry in dirty],
            "commits_ahead": int(ahead.stdout.decode("utf-8", "ascii").strip() or 0),
        }

    # -- merge --------------------------------------------------------------

    def merge(
        self,
        base_workspace: str | Path,
        *,
        worktree_path: str | Path,
        branch: str,
        message: str | None = None,
    ) -> dict:
        """Merge one worktree's branch into the base workspace's branch.

        Order of guards: the main working tree must be clean (tracked or
        untracked dirt refuses with MAIN_DIRTY - a merge must never mix
        with uncommitted user work); a dirty worktree is auto-committed
        first and the committed files are disclosed in the response; a
        branch with nothing ahead reports ``merged=False`` instead of
        producing an empty merge commit. The conflict check is lossless
        (merge-tree, or a trial merge that is aborted on conflict), and
        a clean result is landed with ``merge --no-ff`` so every merge
        carries a traceable merge commit.
        """
        base = Path(base_workspace).resolve()
        self._head(base)
        worktree = Path(worktree_path).resolve()
        if not worktree.is_dir():
            raise WorktreeError(
                "WORKTREE_MISSING",
                f"worktree directory {worktree_path} does not exist; "
                "discard the worktree record and create a new one",
                {"worktree_path": str(worktree)},
            )
        main_dirty = self._porcelain(base)
        if main_dirty:
            raise WorktreeError(
                "MAIN_DIRTY",
                "the main workspace has uncommitted changes; commit or "
                "stash them before merging a worktree",
                {"files": [entry["path"] for entry in main_dirty]},
            )
        auto_committed = self._auto_commit(worktree)
        ahead = self._git(
            base,
            self._read_timeout_s,
            "rev-list", "--count", f"HEAD..{branch}",
        )
        self._raise_git_error(ahead, "rev-list")
        ahead_count = int(ahead.stdout.decode("utf-8", "ascii").strip() or 0)
        if ahead_count == 0 and not auto_committed:
            return {"merged": False, "reason": "nothing-to-merge"}
        merge_message = message or f"merge worktree branch {branch}"
        conflicted = self._lossless_conflicts(base, branch)
        if conflicted is not None:
            raise WorktreeError(
                "CONFLICT",
                f"merging {branch} would conflict with changes already on "
                f"the base branch; nothing was written to either tree",
                {"conflicted": conflicted, "branch": branch},
            )
        if not _merge_tree_available():
            # The legacy path left the trial merge staged; committing it
            # completes the merge with the same message discipline.
            self._commit(base, merge_message)
        else:
            cp = self._git(
                base,
                self._write_timeout_s,
                *self._identity_config(base),
                "merge", "--no-ff", "-m", merge_message, branch,
            )
            if cp.returncode != 0:
                stderr = self._stderr(cp)
                if "CONFLICT" in stderr or "conflict" in stderr.lower():
                    raise WorktreeError(
                        "CONFLICT",
                        f"merging {branch} conflicted; run 'git merge --abort' "
                        "in the base workspace if anything remains",
                        {"conflicted": self._unmerged_paths(base), "branch": branch},
                    )
                self._raise_git_error(cp, "merge")
        merge_commit = self._git(
            base, self._read_timeout_s, "rev-parse", "HEAD"
        )
        self._raise_git_error(merge_commit, "rev-parse")
        changed = self._git(
            base,
            self._read_timeout_s,
            "diff", "--name-only", "HEAD^", "HEAD",
        )
        self._raise_git_error(changed, "diff")
        return {
            "merged": True,
            "merge_commit": merge_commit.stdout.decode("ascii").strip(),
            "auto_committed_files": auto_committed,
            "changed_files": [
                line
                for line in changed.stdout.decode("utf-8", errors="replace")
                .replace("\r\n", "\n")
                .split("\n")
                if line
            ],
        }

    # -- discard ------------------------------------------------------------

    def discard(
        self, base_workspace: str | Path, *, worktree_path: str | Path, branch: str
    ) -> None:
        """Remove one worktree's directory and delete its branch.

        ``worktree remove --force`` (the worktree may hold uncommitted
        work - discarding IS the refusal to keep it) followed by
        ``branch -D`` (the branch is typically unmerged). A directory
        held by a Windows file lock fails with WORKTREE_BUSY and the
        caller may retry; a directory already deleted by hand is pruned
        so the branch delete still happens.
        """
        base = Path(base_workspace).resolve()
        self._head(base)
        worktree = Path(worktree_path)
        if worktree.is_dir():
            cp = self._git(
                base,
                self._write_timeout_s,
                "worktree", "remove", "--force", str(worktree),
            )
            if cp.returncode != 0:
                stderr = self._stderr(cp)
                lowered = stderr.lower()
                if any(marker in lowered for marker in _BUSY_MARKERS):
                    raise WorktreeError(
                        "WORKTREE_BUSY",
                        "the worktree directory is locked by another process; "
                        "stop tasks using it and retry",
                        {"worktree_path": str(worktree), "stderr": stderr[:500]},
                    )
                self._raise_git_error(cp, "worktree remove")
        else:
            # Hand-deleted directory: clean the stale administrative entry
            # so the branch delete is not refused by a phantom worktree.
            prune = self._git(base, self._write_timeout_s, "worktree", "prune")
            self._raise_git_error(prune, "worktree prune")
        deleted = self._git(
            base, self._write_timeout_s, "branch", "-D", branch
        )
        if deleted.returncode != 0:
            stderr = self._stderr(deleted)
            if "not found" not in stderr.lower():
                self._raise_git_error(deleted, "branch -D")

    def prune(self, base_workspace: str | Path) -> None:
        """Drop git's administrative entries of worktrees already gone.

        The startup sweep's companion: a worktree directory deleted by
        hand (or a crashed discard) leaves ``.git/worktrees/<name>``
        behind, and every future ``worktree add`` of that repository pays
        for it with a stale listing entry. One prune per repository
        clears them; failures surface to the caller, which degrades.
        """
        base = Path(base_workspace).resolve()
        self._head(base)
        cp = self._git(base, self._write_timeout_s, "worktree", "prune")
        self._raise_git_error(cp, "worktree prune")

    # -- internals ----------------------------------------------------------

    def _git(self, cwd: Path, timeout_s: float, *argv: str) -> subprocess.CompletedProcess[bytes]:
        """Run one fixed-argv git command; never raises for a git failure.

        The child environment drops credential-shaped parent variables, the
        same way every other agent-started process does.
        """
        try:
            git_exe = resolve_git()
        except ToolException as exc:
            raise WorktreeError(
                "GIT_UNAVAILABLE", f"cannot locate the git binary: {exc}"
            ) from None
        try:
            return subprocess.run(
                [git_exe, *_BASE_CONFIG, *argv],
                cwd=str(cwd),
                capture_output=True,
                timeout=timeout_s,
                env=sanitized_child_env(),
            )
        except subprocess.TimeoutExpired:
            raise WorktreeError(
                "GIT_TIMEOUT",
                f"git {argv[0]} exceeded {timeout_s}s and was killed",
                {"argv": list(argv)[:2]},
            ) from None
        except OSError as exc:
            raise WorktreeError(
                "GIT_UNAVAILABLE", f"cannot start git ({exc.strerror or exc})"
            ) from None

    @staticmethod
    def _stderr(cp: subprocess.CompletedProcess[bytes]) -> str:
        return cp.stderr.decode("utf-8", errors="replace")

    def _raise_git_error(
        self, cp: subprocess.CompletedProcess[bytes], what: str
    ) -> None:
        """Turn one non-zero git exit into a structured refusal."""
        stderr = self._stderr(cp)
        lowered = stderr.lower()
        if cp.returncode == 128 and "not a git repository" in lowered:
            raise WorktreeError(
                "NOT_A_GIT_REPO",
                f"the workspace is not inside a git repository "
                f"({stderr.strip().splitlines()[0] if stderr.strip() else 'git refused'})",
            )
        if any(marker in lowered for marker in _LOCK_MARKERS):
            raise WorktreeError(
                "GIT_LOCK",
                f"a competing git process holds the repository lock "
                f"({stderr.strip().splitlines()[0] if stderr.strip() else 'index.lock'})",
                {"what": what},
            )
        if cp.returncode != 0:
            first = stderr.strip().splitlines()[0] if stderr.strip() else ""
            raise WorktreeError(
                "GIT_ERROR",
                f"git {what} exited with code {cp.returncode}: {first or 'no stderr'}",
                {"what": what, "returncode": cp.returncode},
            )

    def _head(self, base: Path) -> tuple[str, str]:
        """The base repository's HEAD commit and branch name.

        Doubles as the not-a-repository guard: every public method starts
        here, so a plain directory is refused with NOT_A_GIT_REPO before
        anything is created.
        """
        commit = self._git(base, self._read_timeout_s, "rev-parse", "HEAD")
        if commit.returncode != 0:
            stderr = self._stderr(commit)
            if (
                commit.returncode == 128
                and "not a git repository" in stderr.lower()
            ):
                raise WorktreeError(
                    "NOT_A_GIT_REPO",
                    "the workspace is not inside a git repository; "
                    "the thread keeps running in shared mode",
                    {"workspace": str(base)},
                )
            self._raise_git_error(commit, "rev-parse")
        ref = self._git(
            base, self._read_timeout_s, "rev-parse", "--abbrev-ref", "HEAD"
        )
        self._raise_git_error(ref, "rev-parse")
        return (
            commit.stdout.decode("ascii").strip(),
            ref.stdout.decode("utf-8", errors="replace").strip(),
        )

    def _toplevel(self, base: Path) -> Path:
        """The repository's top-level directory; the base must BE it.

        A base registered as a subdirectory still runs every git command
        fine, but ``worktree add`` would check out the WHOLE repository -
        handing the run's cage the repository's root files while the
        thread believes it isolated one package. The refusal names the
        toplevel so the operator can re-register the workspace at the
        root.
        """
        cp = self._git(
            base, self._read_timeout_s, "rev-parse", "--show-toplevel"
        )
        self._raise_git_error(cp, "rev-parse --show-toplevel")
        toplevel = Path(
            cp.stdout.decode("utf-8", errors="replace").strip()
        ).resolve()
        if normcase_plain(toplevel) != normcase_plain(base):
            raise WorktreeError(
                "NESTED_GIT_REPO",
                f"the workspace {base} sits inside the repository rooted "
                f"at {toplevel}; a worktree of a subdirectory would check "
                "out the whole repository - register the repository root "
                "as the workspace instead",
                {"toplevel": str(toplevel), "workspace": str(base)},
            )
        return toplevel

    def _porcelain(self, root: Path) -> list[dict]:
        """``status --porcelain=v1`` entries of one working tree."""
        cp = self._git(root, self._read_timeout_s, "status", "--porcelain=v1")
        self._raise_git_error(cp, "status")
        entries: list[dict] = []
        for raw in cp.stdout.decode("utf-8", errors="replace").split("\n"):
            line = raw[:-1] if raw.endswith("\r") else raw
            if len(line) < 4:
                continue
            status, rest = line[:2], line[3:]
            if " -> " in rest:
                rest = rest.split(" -> ", 1)[1]
            entries.append({"status": status, "path": rest})
        return entries

    def _auto_commit(self, worktree: Path) -> list[str]:
        """Commit a dirty worktree; returns the committed paths (empty when
        the tree was clean)."""
        dirty = self._porcelain(worktree)
        if not dirty:
            return []
        staged = self._git(
            worktree, self._write_timeout_s, "add", "-A"
        )
        self._raise_git_error(staged, "add")
        self._commit(worktree, AUTO_COMMIT_MESSAGE)
        return [entry["path"] for entry in dirty]

    def _commit(self, root: Path, message: str) -> None:
        """One fixed-message commit in the given working tree."""
        cp = self._git(
            root,
            self._write_timeout_s,
            *self._identity_config(root),
            "commit",
            "-m",
            message,
        )
        self._raise_git_error(cp, "commit")

    def _identity_config(self, root: Path) -> tuple[str, ...]:
        """``-c`` overrides supplying a commit identity where none resolves.

        Probes each axis (user.email, user.name) through the repository's
        own config chain first and injects the fallback for the missing
        ones only: a ``-c`` pair overrides repository config outright, so
        a configured identity must never be shadowed by the fallback.
        """
        argv: list[str] = []
        for key, fallback in (
            ("user.email", _FALLBACK_USER_EMAIL),
            ("user.name", _FALLBACK_USER_NAME),
        ):
            probe = self._git(root, self._read_timeout_s, "config", key)
            if probe.returncode not in (0, 1):
                self._raise_git_error(probe, f"config {key}")
            configured = probe.stdout.decode("utf-8", errors="replace").strip()
            if probe.returncode != 0 or not configured:
                argv.extend(("-c", f"{key}={fallback}"))
        return tuple(argv)

    def _unmerged_paths(self, base: Path) -> list[str]:
        """Paths currently in conflict in the base working tree."""
        cp = self._git(
            base, self._read_timeout_s, "diff", "--name-only", "--diff-filter=U"
        )
        if cp.returncode != 0:
            return []
        return [
            line
            for line in cp.stdout.decode("utf-8", errors="replace")
            .replace("\r\n", "\n")
            .split("\n")
            if line
        ]

    def _lossless_conflicts(self, base: Path, branch: str) -> list[str] | None:
        """The conflicted paths of merging ``branch`` into HEAD, or None
        when the merge is clean. Neither working tree is modified.

        merge-tree computes the merge between tree objects and reports
        conflicts on stdout (exit 1); a git too old for it falls back to
        a trial ``merge --no-commit`` that is aborted on any conflict -
        the main tree is restored, and a clean trial is left staged for
        the caller's completing commit.
        """
        if _merge_tree_available():
            cp = self._git(
                base,
                self._write_timeout_s,
                "merge-tree", "--write-tree", "HEAD", branch,
            )
            if cp.returncode == 0:
                return None
            if cp.returncode == 1:
                return self._parse_merge_tree_conflicts(
                    cp.stdout.decode("utf-8", errors="replace")
                )
            self._raise_git_error(cp, "merge-tree")
        trial = self._git(
            base,
            self._write_timeout_s,
            "merge", "--no-commit", "--no-ff", branch,
        )
        if trial.returncode == 0:
            return None  # staged, not committed; the caller completes it
        conflicted = self._unmerged_paths(base)
        abort = self._git(base, self._write_timeout_s, "merge", "--abort")
        if abort.returncode != 0:
            raise WorktreeError(
                "GIT_ERROR",
                "the trial merge failed and the abort failed too; the main "
                "workspace may hold conflict markers - inspect it before "
                "retrying",
                {"conflicted": conflicted, "stderr": self._stderr(abort)[:500]},
            )
        return conflicted

    @staticmethod
    def _parse_merge_tree_conflicts(stdout: str) -> list[str]:
        """Conflicted paths from merge-tree output.

        The listing after the tree oid carries one line per conflicted
        path in ls-files stage format (``mode blob stage\\tpath``); the
        message tail after the blank line adds ``CONFLICT ... in <path>``
        lines that cover conflict kinds with no stage entry. Both are
        harvested, de-duplicated in first-seen order.
        """
        seen: dict[str, None] = {}
        for line in stdout.replace("\r\n", "\n").split("\n"):
            if "\t" in line:
                candidate = line.rsplit("\t", 1)[1].strip()
                if candidate:
                    seen.setdefault(candidate, None)
        for match in _CONFLICT_IN_RE.finditer(stdout):
            seen.setdefault(match.group(1).strip(), None)
        return list(seen)

    def _guard_location(self, base: Path, parent: Path, worktree_path: Path) -> None:
        """Refuse worktree locations that escape their parent directory or
        overlap the base workspace, comparing normcased resolved paths so
        junction and symlink spellings cannot slip a refusal."""
        if not inside_cage(normcase_plain(parent), worktree_path):
            raise WorktreeError(
                "WORKTREE_LOCATION_REFUSED",
                f"worktree path {worktree_path} resolves outside its parent "
                f"directory {parent}",
                {"worktree_path": str(worktree_path), "parent": str(parent)},
            )
        if inside_cage(normcase_plain(base), worktree_path):
            raise WorktreeError(
                "WORKTREE_LOCATION_REFUSED",
                f"worktree path {worktree_path} resolves inside the base "
                f"workspace {base}; a full checkout would pollute the "
                "shared tree",
                {"worktree_path": str(worktree_path), "base": str(base)},
            )
        if inside_cage(normcase_plain(worktree_path), base):
            raise WorktreeError(
                "WORKTREE_LOCATION_REFUSED",
                f"worktree path {worktree_path} contains the base workspace "
                f"{base}",
                {"worktree_path": str(worktree_path), "base": str(base)},
            )
