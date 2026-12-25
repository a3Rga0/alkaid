"""Unit tests for the worktree manager (fixed-argv git lifecycle).

Every scenario builds its own throwaway git repository under pytest's
temporary directory and drives the manager against it; the machine's
global git config (identity, signing, line endings) is pinned per
invocation so results are byte-stable on any host.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from alkaid.runtime import worktree
from alkaid.runtime.worktree import WorktreeError, WorktreeManager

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


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    """One committed repository with a single tracked file.

    The manager deliberately respects repository git config (a user's
    autocrlf choice applies to its checkouts exactly as it applies to
    their own), so the fixture pins the machine-global settings that
    would otherwise leak into byte-level assertions: line endings,
    identity, and signing. Repository-local config reaches the worktrees
    too - they share the repository's config file."""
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


def _commit_all(repo: Path, message: str) -> None:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)


def test_create_worktree_creates_branch_and_dir(git_repo: Path):
    """Creation lands outside the base workspace, registers with git as a
    worktree on a dedicated branch, checks out the base content, and
    leaves the shared tree clean."""
    info = WorktreeManager().create(git_repo)

    worktree_path = Path(info["worktree_path"])
    assert worktree_path.is_dir()
    # outside the base, under the conventional parent directory
    assert worktree_path.parent.name == worktree.WORKTREES_DIR_NAME
    assert worktree_path.parent.parent == git_repo.resolve().parent
    # the checkout carries the base content, byte for byte
    assert (worktree_path / "app.py").read_bytes() == (git_repo / "app.py").read_bytes()
    # git knows the worktree and the branch (git prints forward slashes)
    listing = _git_out(git_repo, "worktree", "list", "--porcelain")
    assert worktree_path.as_posix() in listing
    assert _git_out(git_repo, "branch", "--list", info["branch"]).strip() != ""
    # the binding record names the base ref and commit it grew from
    assert info["base_ref"] == "main"
    assert info["base_commit"] == _git_out(git_repo, "rev-parse", "HEAD").strip()
    # slug is short hex; branch rides the alkaid/ namespace
    slug = info["branch"].split("/", 1)[1]
    assert len(slug) <= worktree.SLUG_HEX_CHARS and int(slug, 16) >= 0
    # the shared tree stays clean: the full checkout lives outside it
    assert _git_out(git_repo, "status", "--porcelain").strip() == ""


def test_create_refuses_non_git_workspace(tmp_path: Path):
    """Creation in a plain directory reports NOT_A_GIT_REPO and creates
    nothing on disk."""
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(WorktreeError) as caught:
        WorktreeManager().create(plain)
    assert caught.value.code == "NOT_A_GIT_REPO"
    assert not (tmp_path / ".alkaid-worktrees").exists()


def test_create_refuses_subdirectory_workspace(git_repo: Path):
    """A base registered as a subdirectory is refused with
    NESTED_GIT_REPO naming the toplevel: a worktree of a subdirectory
    would still check out the whole repository, escaping the
    subdirectory's cage, and nothing is created anywhere."""
    sub = git_repo / "pkg"
    sub.mkdir()
    (sub / "mod.py").write_bytes(b"x = 1\n")
    _commit_all(git_repo, "add a package directory")

    with pytest.raises(WorktreeError) as caught:
        WorktreeManager().create(sub)

    assert caught.value.code == "NESTED_GIT_REPO"
    assert caught.value.detail["toplevel"] == str(git_repo.resolve())
    assert caught.value.detail["workspace"] == str(sub.resolve())
    # nothing was created: no branch, no worktree parent, clean tree
    assert _git_out(git_repo, "branch", "--list", "alkaid/*").strip() == ""
    assert not (git_repo.parent / ".alkaid-worktrees").exists()
    assert _git_out(git_repo, "status", "--porcelain").strip() == ""


def test_worktree_dir_refused_inside_workspace(git_repo: Path):
    """A parent directory inside the base workspace is refused with
    WORKTREE_LOCATION_REFUSED before git runs; no branch appears."""
    with pytest.raises(WorktreeError) as caught:
        WorktreeManager().create(git_repo, parent_dir=git_repo / "wt-area")
    assert caught.value.code == "WORKTREE_LOCATION_REFUSED"
    assert _git_out(git_repo, "branch", "--list", "alkaid/*").strip() == ""
    assert not (git_repo / "wt-area").exists()
    assert _git_out(git_repo, "status", "--porcelain").strip() == ""


def test_merge_clean_applies_and_reports_files(git_repo: Path):
    """A committed worktree change merges into the base branch as a merge
    commit whose tree matches the worktree; the base tree ends clean."""
    manager = WorktreeManager()
    info = manager.create(git_repo)
    worktree_path = Path(info["worktree_path"])
    (worktree_path / "feature.txt").write_bytes(b"feature line\n")
    (worktree_path / "app.py").write_bytes(b"def add(a, b):\n    return a + b + 0\n")
    _commit_all(worktree_path, "feature work")

    result = manager.merge(
        git_repo,
        worktree_path=info["worktree_path"],
        branch=info["branch"],
        message="merge the isolated feature",
    )

    assert result["merged"] is True
    assert result["auto_committed_files"] == []
    assert set(result["changed_files"]) == {"feature.txt", "app.py"}
    # base now equals the worktree content
    assert (git_repo / "feature.txt").read_bytes() == b"feature line\n"
    assert (git_repo / "app.py").read_bytes() == (
        worktree_path / "app.py"
    ).read_bytes()
    # the tip is a two-parent merge commit carrying the message
    assert _git_out(git_repo, "log", "-1", "--pretty=%s").strip() == (
        "merge the isolated feature"
    )
    assert len(_git_out(git_repo, "log", "-1", "--pretty=%P").split()) == 2
    assert result["merge_commit"] == _git_out(git_repo, "rev-parse", "HEAD").strip()
    assert _git_out(git_repo, "status", "--porcelain").strip() == ""


def test_merge_conflict_returns_conflict_and_leaves_main_untouched(git_repo: Path):
    """A conflicting merge is detected losslessly: the structured CONFLICT
    error names the file, the base bytes do not move, and porcelain
    stays empty - the check never touched the tree."""
    manager = WorktreeManager()
    info = manager.create(git_repo)
    worktree_path = Path(info["worktree_path"])
    (worktree_path / "app.py").write_bytes(b"def add(a, b):\n    return a * b\n")
    _commit_all(worktree_path, "worktree side")
    (git_repo / "app.py").write_bytes(b"def add(a, b):\n    return a - b\n")
    _commit_all(git_repo, "main side")

    with pytest.raises(WorktreeError) as caught:
        manager.merge(
            git_repo, worktree_path=info["worktree_path"], branch=info["branch"]
        )

    assert caught.value.code == "CONFLICT"
    assert caught.value.detail["conflicted"] == ["app.py"]
    # the main tree is byte-identical and porcelain-clean
    assert (git_repo / "app.py").read_bytes() == b"def add(a, b):\n    return a - b\n"
    assert _git_out(git_repo, "status", "--porcelain").strip() == ""
    # no merge commit landed
    assert len(_git_out(git_repo, "log", "-1", "--pretty=%P").split()) == 1


def test_merge_refuses_dirty_main(git_repo: Path):
    """Uncommitted work in the base workspace refuses with MAIN_DIRTY and
    the worktree branch tip does not move."""
    manager = WorktreeManager()
    info = manager.create(git_repo)
    worktree_path = Path(info["worktree_path"])
    (worktree_path / "feature.txt").write_bytes(b"feature\n")
    _commit_all(worktree_path, "feature work")
    tip_before = _git_out(git_repo, "rev-parse", info["branch"]).strip()

    (git_repo / "scratch.txt").write_bytes(b"uncommitted\n")
    with pytest.raises(WorktreeError) as caught:
        manager.merge(
            git_repo, worktree_path=info["worktree_path"], branch=info["branch"]
        )

    assert caught.value.code == "MAIN_DIRTY"
    assert caught.value.detail["files"] == ["scratch.txt"]
    assert _git_out(git_repo, "rev-parse", info["branch"]).strip() == tip_before
    assert not (git_repo / "feature.txt").exists()


def test_merge_auto_commits_dirty_worktree(git_repo: Path):
    """A dirty worktree is committed automatically before the merge: the
    committed files are disclosed and the branch tip advances."""
    manager = WorktreeManager()
    info = manager.create(git_repo)
    worktree_path = Path(info["worktree_path"])
    (worktree_path / "feature.txt").write_bytes(b"draft feature\n")
    tip_before = _git_out(git_repo, "rev-parse", info["branch"]).strip()

    result = manager.merge(
        git_repo, worktree_path=info["worktree_path"], branch=info["branch"]
    )

    assert result["merged"] is True
    assert result["auto_committed_files"] == ["feature.txt"]
    assert _git_out(git_repo, "rev-parse", info["branch"]).strip() != tip_before
    assert (git_repo / "feature.txt").read_bytes() == b"draft feature\n"
    assert _git_out(git_repo, "status", "--porcelain").strip() == ""


def test_discard_removes_dir_and_branch(git_repo: Path):
    """Discard deletes the worktree directory and its branch, including
    work that was never merged."""
    manager = WorktreeManager()
    info = manager.create(git_repo)
    worktree_path = Path(info["worktree_path"])
    (worktree_path / "feature.txt").write_bytes(b"thrown away\n")
    _commit_all(worktree_path, "unmerged work")

    manager.discard(
        git_repo, worktree_path=info["worktree_path"], branch=info["branch"]
    )

    assert not worktree_path.exists()
    assert _git_out(git_repo, "branch", "--list", info["branch"]).strip() == ""
    assert _git_out(git_repo, "status", "--porcelain").strip() == ""


# ---------------------------------------------------------------------------
# mechanism branches beyond the core eight
# ---------------------------------------------------------------------------


def test_merge_reports_nothing_to_merge(git_repo: Path):
    """A branch with no commits and a clean worktree reports nothing to
    merge instead of producing an empty merge commit."""
    manager = WorktreeManager()
    info = manager.create(git_repo)
    head_before = _git_out(git_repo, "rev-parse", "HEAD").strip()

    result = manager.merge(
        git_repo, worktree_path=info["worktree_path"], branch=info["branch"]
    )

    assert result == {"merged": False, "reason": "nothing-to-merge"}
    assert _git_out(git_repo, "rev-parse", "HEAD").strip() == head_before


def test_state_reports_dirty_files_and_commits_ahead(git_repo: Path):
    """state() reports the worktree's dirty files and how many commits its
    branch is ahead, and fails closed when the directory is gone."""
    manager = WorktreeManager()
    info = manager.create(git_repo)
    worktree_path = Path(info["worktree_path"])
    (worktree_path / "feature.txt").write_bytes(b"committed\n")
    _commit_all(worktree_path, "one commit")
    (worktree_path / "draft.txt").write_bytes(b"uncommitted\n")

    state = manager.state(
        git_repo, worktree_path=info["worktree_path"], branch=info["branch"]
    )

    assert state["branch"] == info["branch"]
    assert state["base_branch"] == "main"
    assert state["dirty_files"] == ["draft.txt"]
    assert state["commits_ahead"] == 1

    shutil.rmtree(worktree_path)
    with pytest.raises(WorktreeError) as caught:
        manager.state(
            git_repo, worktree_path=info["worktree_path"], branch=info["branch"]
        )
    assert caught.value.code == "WORKTREE_MISSING"


def test_merge_on_missing_worktree_dir_fails_closed(git_repo: Path):
    """A hand-deleted worktree directory refuses with WORKTREE_MISSING
    before any merge attempt."""
    manager = WorktreeManager()
    info = manager.create(git_repo)
    head_before = _git_out(git_repo, "rev-parse", "HEAD").strip()
    shutil.rmtree(Path(info["worktree_path"]))

    with pytest.raises(WorktreeError) as caught:
        manager.merge(
            git_repo, worktree_path=info["worktree_path"], branch=info["branch"]
        )
    assert caught.value.code == "WORKTREE_MISSING"
    assert _git_out(git_repo, "rev-parse", "HEAD").strip() == head_before


def test_legacy_merge_fallback_conflicts_and_merges(git_repo: Path, monkeypatch):
    """With merge-tree reported unavailable (git older than 2.38), the
    trial-merge fallback still detects conflicts losslessly and completes
    a clean merge with the same message discipline."""
    monkeypatch.setattr(worktree, "_merge_tree_supported", False)
    manager = WorktreeManager()

    # conflicting side: worktree and main edit the same lines
    conflict_info = manager.create(git_repo, slug="aa1001")
    conflict_wt = Path(conflict_info["worktree_path"])
    (conflict_wt / "app.py").write_bytes(b"worktree version\n")
    _commit_all(conflict_wt, "worktree side")
    (git_repo / "app.py").write_bytes(b"main version\n")
    _commit_all(git_repo, "main side")

    with pytest.raises(WorktreeError) as caught:
        manager.merge(
            git_repo,
            worktree_path=conflict_info["worktree_path"],
            branch=conflict_info["branch"],
        )
    assert caught.value.code == "CONFLICT"
    assert caught.value.detail["conflicted"] == ["app.py"]
    assert (git_repo / "app.py").read_bytes() == b"main version\n"
    assert _git_out(git_repo, "status", "--porcelain").strip() == ""

    # clean side: a non-conflicting branch merges through the trial path
    clean_info = manager.create(git_repo, slug="bb2002")
    clean_wt = Path(clean_info["worktree_path"])
    (clean_wt / "clean.txt").write_bytes(b"clean addition\n")
    _commit_all(clean_wt, "clean work")

    result = manager.merge(
        git_repo,
        worktree_path=clean_info["worktree_path"],
        branch=clean_info["branch"],
        message="merge via the trial path",
    )

    assert result["merged"] is True
    assert result["changed_files"] == ["clean.txt"]
    assert (git_repo / "clean.txt").read_bytes() == b"clean addition\n"
    assert _git_out(git_repo, "log", "-1", "--pretty=%s").strip() == (
        "merge via the trial path"
    )
    assert len(_git_out(git_repo, "log", "-1", "--pretty=%P").split()) == 2
    assert _git_out(git_repo, "status", "--porcelain").strip() == ""


def test_discard_prunes_a_hand_deleted_worktree(git_repo: Path):
    """When the directory was removed by hand, discard prunes the stale
    administrative entry and still deletes the branch."""
    manager = WorktreeManager()
    info = manager.create(git_repo)
    shutil.rmtree(Path(info["worktree_path"]))

    manager.discard(
        git_repo, worktree_path=info["worktree_path"], branch=info["branch"]
    )

    assert _git_out(git_repo, "branch", "--list", info["branch"]).strip() == ""
    assert info["worktree_path"] not in _git_out(
        git_repo, "worktree", "list", "--porcelain"
    )


def test_prune_drops_stale_worktree_entries(git_repo: Path):
    """A hand-deleted directory keeps its administrative entry until an
    explicit prune; prune alone clears the listing without touching any
    live worktree of the same repository."""
    manager = WorktreeManager()
    stale = manager.create(git_repo, slug="aa0001")
    live = manager.create(git_repo, slug="bb0002")
    shutil.rmtree(Path(stale["worktree_path"]))
    listing = _git_out(git_repo, "worktree", "list", "--porcelain")
    assert Path(stale["worktree_path"]).as_posix() in listing

    manager.prune(git_repo)

    listing = _git_out(git_repo, "worktree", "list", "--porcelain")
    assert Path(stale["worktree_path"]).as_posix() not in listing
    assert Path(live["worktree_path"]).as_posix() in listing


def test_merge_without_configured_identity_falls_back(
    tmp_path: Path, monkeypatch
):
    """On a machine where no user.email/user.name resolves from any git
    config, the manager's own commits (the dirty worktree's auto-commit
    and the merge commit) fall back to the built-in identity instead of
    failing the merge."""
    # Hermetic config: redirect the global and system files git would
    # otherwise read, so the probe genuinely finds nothing.
    empty_config = tmp_path / "empty-gitconfig"
    empty_config.write_bytes(b"")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty_config))
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", str(empty_config))
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "core.autocrlf", "false")
    (repo / "app.py").write_bytes(b"print('hi')\n")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-q", "-m", "init")
    # The fixture's helper pins identity per invocation only; the
    # repository-local config never receives one, which is the point.
    probe = subprocess.run(
        ["git", "config", "user.email"],
        cwd=str(repo), capture_output=True, timeout=60,
    )
    assert probe.returncode == 1, "test setup leaked a configured identity"

    manager = WorktreeManager()
    info = manager.create(repo)
    worktree_path = Path(info["worktree_path"])
    (worktree_path / "feature.txt").write_bytes(b"identity-free work\n")

    result = manager.merge(
        repo, worktree_path=info["worktree_path"], branch=info["branch"]
    )

    assert result["merged"] is True
    assert result["auto_committed_files"] == ["feature.txt"]
    assert (repo / "feature.txt").read_bytes() == b"identity-free work\n"
    # both fallback commits carry the built-in identity
    assert _git_out(repo, "log", "-1", "--format=%an").strip() == "Alkaid"
    assert (
        _git_out(repo, "log", info["branch"], "-1", "--format=%an").strip()
        == "Alkaid"
    )
    assert _git_out(repo, "status", "--porcelain").strip() == ""
