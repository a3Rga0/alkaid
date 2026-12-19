"""Shared fixtures for graph-level tests."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A scratch workspace with a two-line README the tests can read and diff."""
    (tmp_path / "README.md").write_bytes(b"alkaid demo readme\nsecond line\n")
    return tmp_path


@pytest.fixture(autouse=True)
def _isolated_permissions_file(tmp_path: Path, monkeypatch):
    """Graph tests must not read or write the developer's real permissions
    file: a hand-edited allow entry on the host machine would change what
    the agent may do inside these tests, and remember-choices would
    persist into it."""
    monkeypatch.setattr(
        "alkaid.permissions.policy.PERMISSIONS_FILE", tmp_path / "absent-permissions.json"
    )
