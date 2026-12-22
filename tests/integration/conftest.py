"""Shared fixtures for real-model integration tests."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEMO_PROJECT = _REPO_ROOT / "fixtures" / "demo_project"

# The fixture tree on disk collects build noise (stale __pycache__ with
# pre-edit bytecode, run logs, a local uv.lock); none of it belongs in a
# test workspace, and stale .pyc files would actively lie about the
# agent's edits. A smuggled .git would drag repository state along.
_COPY_IGNORE = shutil.ignore_patterns(
    "__pycache__", "*.pyc", ".pytest_cache", "logs", "uv.lock", ".git"
)


@pytest.fixture(autouse=True)
def _isolated_permissions_file(tmp_path: Path, monkeypatch):
    """Never read or write the developer's real permissions file: a
    hand-edited allow entry on the host machine must not change what the
    agent may do inside these tests."""
    monkeypatch.setattr(
        "alkaid.permissions.policy.PERMISSIONS_FILE", tmp_path / "absent-permissions.json"
    )


@pytest.fixture
def demo_project_copy(tmp_path: Path) -> Path:
    """A private copy of the planted-bug demo project, as a git repo.

    The copy is the workspace; the pristine fixture under fixtures/ is
    never the target of an agent run, so the reserved bug stays
    reserved. Initializing a repository gives the run a truthful git
    working tree (the system prompt asks the agent to check dirty state
    before editing) and exercises the read-only git views against a real
    model instead of a NOT_A_GIT_REPO error."""
    target = tmp_path / "demo_project"
    shutil.copytree(_DEMO_PROJECT, target, ignore=_COPY_IGNORE)
    if shutil.which("git") is not None:
        for argv in (
            ["init", "-q", "-b", "main"],
            ["-c", "user.email=e2e@alkaid", "-c", "user.name=alkaid-e2e",
             "-c", "commit.gpgsign=false", "add", "."],
            ["-c", "user.email=e2e@alkaid", "-c", "user.name=alkaid-e2e",
             "-c", "commit.gpgsign=false", "commit", "-q", "-m", "fixture baseline"],
        ):
            cp = subprocess.run(["git", *argv], cwd=str(target), capture_output=True, timeout=60)
            assert cp.returncode == 0, cp.stderr.decode("utf-8", "replace")
    return target
