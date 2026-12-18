"""Path-cage tests: every escape form rejected, benign deformations kept.

The cage (safe_resolve) is the single primitive every tool funnels through,
so its deformation table is the load-bearing security test of the toolset:
six escape families must land as PATH_OUTSIDE_WORKSPACE before any file
content is touched, while benign-but-strange forms (Win32 verbatim
prefixes, case swaps, forward slashes) must keep working. Windows-shaped
families are guarded so the suite skips (not fails) on POSIX.
"""

import json
import os
import sys
from pathlib import Path
from typing import Callable

import pytest
from langchain_core.tools import ToolException

from alkaid.tools._cage import inside_cage, normcase_plain, safe_resolve
from alkaid.tools.filesystem import (
    _glob_files,
    _list_files,
    _read_file,
    _search_text,
)


@pytest.fixture
def cage(tmp_path: Path) -> Path:
    root = tmp_path / "root"
    (root / "sub").mkdir(parents=True)
    (root / "hello.txt").write_bytes(b"l1\nl2\nl3\n")
    return root


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    """A sibling directory holding a real, readable secret file: escapes must
    be rejected even when the target exists."""
    out = tmp_path / "elsewhere"
    out.mkdir()
    (out / "secret.txt").write_bytes(b"TOP SECRET CONTENT\n")
    return out


def _resolve_error(root: Path, path: str) -> dict:
    with pytest.raises(ToolException) as exc_info:
        safe_resolve(root, path)
    return json.loads(exc_info.value.args[0])["error"]


_ESCAPES_UNIVERSAL: dict[str, Callable[[Path, Path], str]] = {
    "parent-relative": lambda r, o: f"../{o.name}/secret.txt",
    "absolute outside": lambda r, o: str(o / "secret.txt"),
    "dot overshoot": lambda r, o: ("../../" * 8) + f"{o.name}/secret.txt",
}
_ESCAPES_WINDOWS: dict[str, Callable[[Path, Path], str]] = {
    "mixed-separator multi-hop": lambda r, o: f"sub\\..\\..\\{o.name}\\secret.txt",
    "verbatim outside": lambda r, o: "\\\\?\\" + str(o / "secret.txt"),
    "verbatim-UNC": lambda r, o: "\\\\?\\UNC\\localhost\\no_share\\secret.txt",
}


@pytest.mark.parametrize("family", list(_ESCAPES_UNIVERSAL))
def test_universal_escape_families_are_caged(cage: Path, outside: Path, family: str):
    path = _ESCAPES_UNIVERSAL[family](cage, outside)
    error = _resolve_error(cage, path)
    assert error["code"] == "PATH_OUTSIDE_WORKSPACE"
    # The target exists and is readable: rejection comes from the cage,
    # never from the luck of a missing target - and its content never leaks
    # into the error message.
    assert (outside / "secret.txt").exists()
    assert "SECRET" not in error["message"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows path forms resolve differently on POSIX")
@pytest.mark.parametrize("family", list(_ESCAPES_WINDOWS))
def test_windows_escape_families_are_caged(cage: Path, outside: Path, family: str):
    path = _ESCAPES_WINDOWS[family](cage, outside)
    error = _resolve_error(cage, path)
    assert error["code"] == "PATH_OUTSIDE_WORKSPACE"
    assert (outside / "secret.txt").exists()
    assert "SECRET" not in error["message"]


def test_escapes_reject_before_any_file_content_is_read(cage: Path, outside: Path, monkeypatch):
    """PATH_OUTSIDE_WORKSPACE must be raised before file content is touched."""

    def no_read(self):
        raise AssertionError("file content read on an escaping path")

    monkeypatch.setattr(Path, "read_bytes", no_read)
    for family, build in _ESCAPES_UNIVERSAL.items():
        with pytest.raises(ToolException) as exc_info:
            _read_file(cage, build(cage, outside), 1, 0)
        assert json.loads(exc_info.value.args[0])["error"]["code"] == "PATH_OUTSIDE_WORKSPACE"


_BENIGN_UNIVERSAL: dict[str, Callable[[Path], str]] = {
    "plain relative": lambda r: "hello.txt",
    "dot-hop inside": lambda r: "sub/../hello.txt",
    "absolute inside": lambda r: str(r / "hello.txt"),
    "forward-slash absolute inside": lambda r: str(r / "hello.txt").replace("\\", "/"),
}
_BENIGN_WINDOWS: dict[str, Callable[[Path], str]] = {
    "verbatim inside": lambda r: "\\\\?\\" + str(r / "hello.txt"),
    "case-swapped absolute inside": lambda r: str(r / "hello.txt").swapcase(),
}


@pytest.mark.parametrize("family", list(_BENIGN_UNIVERSAL))
def test_universal_benign_deformations_stay_usable(cage: Path, family: str):
    hello = cage / "hello.txt"
    resolved = safe_resolve(cage, _BENIGN_UNIVERSAL[family](cage))
    assert os.path.normcase(str(resolved)) == os.path.normcase(str(hello.resolve()))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows path forms resolve differently on POSIX")
@pytest.mark.parametrize("family", list(_BENIGN_WINDOWS))
def test_windows_benign_deformations_stay_usable(cage: Path, family: str):
    hello = cage / "hello.txt"
    resolved = safe_resolve(cage, _BENIGN_WINDOWS[family](cage))
    assert os.path.normcase(str(resolved)) == os.path.normcase(str(hello.resolve()))


def test_directory_tools_cage_their_base(cage: Path, outside: Path):
    escape = f"../{outside.name}"
    for call in (
        lambda: _list_files(cage, escape, 2),
        lambda: _search_text(cage, "x", escape, "", 5, 0, False),
        lambda: _glob_files(cage, "**/*", escape),
    ):
        with pytest.raises(ToolException) as exc_info:
            call()
        assert json.loads(exc_info.value.args[0])["error"]["code"] == "PATH_OUTSIDE_WORKSPACE"


@pytest.mark.parametrize(
    "pattern", ["..", "../**", "../*.py", "a/../b", "sub/../secret", "/abs/*.py", "E:/x/*.py", "e:x"]
)
def test_glob_patterns_with_dots_or_drives_rejected(cage: Path, pattern: str):
    with pytest.raises(ToolException) as exc_info:
        _glob_files(cage, pattern, "")
    assert json.loads(exc_info.value.args[0])["error"]["code"] == "INVALID_ARGUMENT"


def test_nul_in_path_rejected_before_anything_else(cage: Path):
    """A NUL byte in a model-supplied path is malformed input, not a miss."""
    for call in (
        lambda: safe_resolve(cage, "foo\x00bar.txt"),
        lambda: _read_file(cage, "foo\x00bar.txt", 1, 0),
        lambda: _list_files(cage, "foo\x00dir", 2),
        lambda: _search_text(cage, "x", "foo\x00dir", "", 5, 0, False),
        lambda: _glob_files(cage, "**", "foo\x00dir"),
    ):
        with pytest.raises(ToolException) as exc_info:
            call()
        assert json.loads(exc_info.value.args[0])["error"]["code"] == "INVALID_ARGUMENT"


@pytest.mark.skipif(sys.platform != "win32", reason="directory junctions are Windows-specific")
def test_junction_escape_is_caged(cage: Path, outside: Path, make_junction):
    """mklink /J needs no elevation and resolve() follows junctions; the cage
    must see through the link to the outside target."""
    make_junction(cage / "jlink", outside)
    assert _resolve_error(cage, "jlink/secret.txt")["code"] == "PATH_OUTSIDE_WORKSPACE"
    assert _resolve_error(cage, "jlink")["code"] == "PATH_OUTSIDE_WORKSPACE"


def test_symlink_escape_is_caged(cage: Path, outside: Path):
    try:
        os.symlink(outside, cage / "slink")
    except OSError as e:
        pytest.skip(f"symlink creation requires privilege on this machine ({e})")
    assert _resolve_error(cage, "slink/secret.txt")["code"] == "PATH_OUTSIDE_WORKSPACE"


@pytest.mark.skipif(sys.platform != "win32", reason="drive-relative paths are Windows-specific")
def test_cross_drive_relative_path_is_caged(cage: Path):
    """Drive-relative paths resolve against the other drive's cwd, never the
    workspace root."""
    assert _resolve_error(cage, "Z:whatever.txt")["code"] == "PATH_OUTSIDE_WORKSPACE"


@pytest.mark.skipif(sys.platform != "win32", reason="drive-root cage is Windows-specific")
def test_drive_root_cage_still_contains_files():
    """A cage rooted at a drive root must not double the separator."""
    root_norm = normcase_plain(Path("C:/"))
    assert inside_cage(root_norm, Path("C:/Windows/System32")) is True
    assert inside_cage(root_norm, Path("D:/x")) is False