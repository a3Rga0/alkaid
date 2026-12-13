"""Tests for the glob_files tool."""

import json
import sys
from pathlib import Path

import pytest
from langchain_core.tools import ToolException

from alkaid.tools import filesystem as fs
from alkaid.tools.filesystem import _glob_files


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / "sub" / "inner").mkdir(parents=True)
    (root / "README.md").write_bytes(b"r\n")
    (root / "sub" / "note.md").write_bytes(b"n\n")
    (root / "sub" / "inner" / "deep.py").write_bytes(b"d\n")
    (root / "other.py").write_bytes(b"o\n")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "x.js").write_bytes(b"x\n")
    return root


def test_star_matches_only_the_top_level(root: Path):
    assert _glob_files(root, "*.py", "")["matches"] == ["other.py"]


def test_double_star_crosses_directories(root: Path):
    assert _glob_files(root, "**/*.py", "")["matches"] == ["other.py", "sub/inner/deep.py"]


def test_path_restricts_the_base(root: Path):
    assert _glob_files(root, "**/*.md", "sub")["matches"] == ["sub/note.md"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows matching is case-insensitive")
def test_matching_is_case_insensitive_on_windows(root: Path):
    assert _glob_files(root, "**/readme.md", "")["matches"] == ["README.md"]


def test_ignored_dirs_are_never_matched(root: Path):
    result = _glob_files(root, "**/*.js", "")
    assert result["matches"] == []
    assert result["note"] is None  # silently absent, not silently skipped


@pytest.mark.parametrize(
    "pattern",
    [
        "",
        "   ",
        "..",
        "../**",
        "../*.py",
        "a/../b",
        "sub/../secret",
        "/abs/*.py",
        "E:/x/*.py",
        "e:x",
        "//server/share/*",
        "\\\\?\\E:\\agent-projects\\*.md",
    ],
)
def test_escaping_or_absolute_patterns_rejected(root: Path, pattern: str):
    with pytest.raises(ToolException) as exc_info:
        _glob_files(root, pattern, "")
    assert json.loads(exc_info.value.args[0])["error"]["code"] == "INVALID_ARGUMENT"


def test_result_cap_truncates_but_reports_total(root: Path, monkeypatch):
    monkeypatch.setattr(fs, "MAX_GLOB_RESULTS", 1)
    result = _glob_files(root, "**/*.py", "")
    assert result["matches"] == ["other.py"]
    assert result["matches_returned"] == 1
    assert result["total_matched"] == 2
    assert result["truncated"] is True
    assert "result cap" in result["note"]


def test_missing_base_is_file_not_found(root: Path):
    with pytest.raises(ToolException) as exc_info:
        _glob_files(root, "**/*.py", "nope")
    assert json.loads(exc_info.value.args[0])["error"]["code"] == "FILE_NOT_FOUND"


def test_base_file_is_not_a_directory(root: Path):
    with pytest.raises(ToolException) as exc_info:
        _glob_files(root, "**/*.py", "README.md")
    assert json.loads(exc_info.value.args[0])["error"]["code"] == "NOT_A_DIRECTORY"


@pytest.mark.skipif(sys.platform != "win32", reason="directory junctions are Windows-specific")
def test_glob_does_not_leak_through_escaping_junction(root: Path, tmp_path_factory, make_junction):
    outside = tmp_path_factory.mktemp("j-out")
    (outside / "secret.py").write_bytes(b"s\n")
    make_junction(root / "jleak", outside)
    result = _glob_files(root, "**/*.py", "")
    assert "jleak/secret.py" not in result["matches"]
    assert all("secret" not in m for m in result["matches"])