"""Tests for the list_files tool."""

import json
import sys
from pathlib import Path

import pytest
from langchain_core.tools import ToolException

from alkaid.tools import filesystem as fs
from alkaid.tools.filesystem import _list_files


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / "sub" / "inner").mkdir(parents=True)
    (root / "README.md").write_bytes(b"r\n")
    (root / "sub" / "note.md").write_bytes(b"n\n")
    (root / "sub" / "inner" / "deep.py").write_bytes(b"d\n")
    (root / "node_modules" / "pkg").mkdir(parents=True)
    (root / "node_modules" / "pkg" / "x.js").write_bytes(b"x\n")
    return root


def _error(root: Path, path: str) -> dict:
    with pytest.raises(ToolException) as exc_info:
        _list_files(root, path, 4)
    return json.loads(exc_info.value.args[0])["error"]


def test_tree_is_sorted_workspace_relative_and_typed(root: Path):
    result = _list_files(root, "", 4)
    assert result["path"] == "."
    assert [e["path"] for e in result["entries"]] == [
        "README.md",
        "sub",
        "sub/inner",
        "sub/inner/deep.py",
        "sub/note.md",
    ]
    by_path = {e["path"]: e for e in result["entries"]}
    assert by_path["README.md"]["type"] == "file"
    assert by_path["README.md"]["size"] == 2
    assert by_path["sub"]["type"] == "dir"
    assert by_path["sub"]["size"] is None
    assert result["truncated"] is False
    assert result["note"] is None


def test_ignored_dirs_are_skipped_and_disclosed(root: Path):
    result = _list_files(root, "", 4)
    assert "node_modules" in result["ignored_dirs"]
    assert all("node_modules" not in e["path"] for e in result["entries"])


def test_depth_1_lists_only_direct_children(root: Path):
    assert [e["path"] for e in _list_files(root, "", 1)["entries"]] == ["README.md", "sub"]


def test_depth_bound_is_inclusive_of_listing_level(root: Path):
    names = [e["path"] for e in _list_files(root, "", 2)["entries"]]
    assert "sub/inner" in names  # depth 2
    assert "sub/note.md" in names  # depth 2
    assert "sub/inner/deep.py" not in names  # depth 3 - beyond the bound


def test_listing_a_subdirectory_is_workspace_relative(root: Path):
    result = _list_files(root, "sub", 4)
    assert result["path"] == "sub"
    assert [e["path"] for e in result["entries"]] == ["sub/inner", "sub/inner/deep.py", "sub/note.md"]


def test_missing_base_is_file_not_found(root: Path):
    assert _error(root, "nope")["code"] == "FILE_NOT_FOUND"


def test_base_file_is_not_a_directory(root: Path):
    assert _error(root, "README.md")["code"] == "NOT_A_DIRECTORY"


@pytest.mark.parametrize("depth", [0, -1, fs.MAX_LIST_DEPTH + 1])
def test_max_depth_argument_bounds(root: Path, depth: int):
    with pytest.raises(ToolException) as exc_info:
        _list_files(root, "", depth)
    assert json.loads(exc_info.value.args[0])["error"]["code"] == "INVALID_ARGUMENT"


def test_entry_cap_truncates_and_flags(root: Path, monkeypatch):
    monkeypatch.setattr(fs, "MAX_LIST_ENTRIES", 1)
    result = _list_files(root, "", 4)
    assert len(result["entries"]) == 1
    assert result["truncated"] is True
    assert "entry cap" in result["note"]


def test_scan_cap_truncates_and_flags(root: Path, monkeypatch):
    monkeypatch.setattr(fs, "MAX_WALK_ENTRIES", 2)
    result = _list_files(root, "", 4)
    assert result["truncated"] is True
    assert "scan cap" in result["note"]


@pytest.mark.skipif(sys.platform != "win32", reason="directory junctions are Windows-specific")
def test_escaping_junction_is_a_link_that_is_never_descended(root: Path, tmp_path_factory, make_junction):
    outside = tmp_path_factory.mktemp("junction-outside")
    (outside / "outside.txt").write_bytes(b"TOP SECRET\n")
    make_junction(root / "jlink", outside)
    result = _list_files(root, "", 4)
    names = [e["path"] for e in result["entries"]]
    entry = next(e for e in result["entries"] if e["path"] == "jlink")
    assert entry["type"] == "symlink"  # a reparse point escaping the cage: listed, not descended
    assert all("outside.txt" not in p for p in names)


@pytest.mark.skipif(sys.platform != "win32", reason="directory junctions are Windows-specific")
def test_caged_junction_is_a_link_never_descended(root: Path, make_junction):
    """Junctions are links for listing purposes: the real directory keeps its
    canonical spelling and children; the link is never walked through."""
    make_junction(root / "jback", root / "sub")
    result = _list_files(root, "", 4)
    names = [e["path"] for e in result["entries"]]
    entry = next(e for e in result["entries"] if e["path"] == "jback")
    assert entry["type"] == "symlink"
    assert entry["size"] is None
    assert "jback/note.md" not in names
    assert "sub/note.md" in names  # the real spelling keeps its children
    assert "sub/inner/deep.py" in names