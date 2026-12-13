"""Unit tests for the read_file filesystem tool."""

import json
import sys
from pathlib import Path

import pytest
from langchain_core.tools import ToolException

from alkaid.tools import filesystem as fs
from alkaid.tools.filesystem import _read_file, make_read_file_tool


@pytest.fixture
def root(tmp_path: Path) -> Path:
    # Byte-exact fixtures: write_text would translate \n to \r\n on Windows.
    (tmp_path / "hello.txt").write_bytes(b"l1\nl2\nl3\n")
    (tmp_path / "bom.txt").write_bytes("café\n".encode("utf-8-sig"))
    (tmp_path / "binary.bin").write_bytes(b"\x00\x01\x02")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "note.md").write_bytes(b"nested\n")
    return tmp_path


def _read(root: Path, path: str, offset: int = 1, limit: int = 0) -> dict:
    return _read_file(root, path, offset, limit)


def _read_error(root: Path, path: str, offset: int = 1, limit: int = 0) -> dict:
    with pytest.raises(ToolException) as exc_info:
        _read(root, path, offset, limit)
    return json.loads(exc_info.value.args[0])["error"]


def test_reads_file_with_envelope(root: Path):
    result = _read(root, "hello.txt")
    assert result["content"] == "l1\nl2\nl3"
    assert result["total_lines"] == 3
    assert result["offset"] == 1
    assert result["lines_read"] == 3
    assert result["truncated"] is False
    assert result["note"] is None
    assert result["ends_with_newline"] is True
    assert result["encoding"] == "utf-8"
    assert result["path"] == "hello.txt"


def test_crlf_file_round_trips_byte_faithfully(root: Path):
    (root / "crlf.txt").write_bytes(b"a\r\nb\r\n")
    result = _read(root, "crlf.txt")
    # Byte-faithful up to the disclosed trailing newline: carriage returns
    # survive, control characters are never treated as line breaks.
    assert result["content"] + "\n" == "a\r\nb\r\n"
    assert result["total_lines"] == 2
    assert result["ends_with_newline"] is True


def test_file_without_trailing_newline_is_disclosed(root: Path):
    (root / "noeol.txt").write_bytes(b"l1\nl2")
    result = _read(root, "noeol.txt")
    assert result["content"] == "l1\nl2"
    assert result["ends_with_newline"] is False


def test_strips_utf8_bom(root: Path):
    result = _read(root, "bom.txt")
    assert result["content"] == "café"
    assert result["encoding"] == "utf-8-sig"


def test_invalid_bytes_without_bom_decode_lossily(root: Path):
    """Undecodable bytes must never crash the run: replace and disclose."""
    (root / "latin.txt").write_bytes(b"caf\xe9\n")  # 0xe9 is invalid utf-8
    result = _read(root, "latin.txt")
    assert result["content"] == "caf�"
    assert result["encoding"] == "utf-8 (lossy replacement)"


def test_invalid_bytes_with_bom_decode_lossily(root: Path):
    """BOM + invalid bytes (BOM-prefixed legacy-encoded file) is the same deal."""
    (root / "bom_latin.txt").write_bytes(b"\xef\xbb\xbfcaf\xe9\n")
    result = _read(root, "bom_latin.txt")
    assert result["content"] == "caf�"
    assert result["encoding"] == "utf-8-sig (lossy replacement)"


def test_reads_nested_path(root: Path):
    assert _read(root, "sub/note.md")["content"] == "nested"


def test_window_read_offset_and_limit(root: Path):
    result = _read(root, "hello.txt", offset=2, limit=1)
    assert result["content"] == "l2"
    assert result["total_lines"] == 3
    assert result["lines_read"] == 1


def test_window_past_end_is_empty_not_error(root: Path):
    result = _read(root, "hello.txt", offset=99, limit=5)
    assert result["content"] == ""
    assert result["lines_read"] == 0


def test_window_byte_cap_flags_truncation(root: Path, monkeypatch):
    monkeypatch.setattr(fs, "MAX_WINDOW_BYTES", 4)
    result = _read(root, "hello.txt")
    assert result["content"] == "l1"
    assert result["truncated"] is True
    assert result["lines_read"] == 1
    assert result["note"] is None  # partial progress was made, no hint needed


def test_single_oversize_line_gets_explicit_note(root: Path, monkeypatch):
    monkeypatch.setattr(fs, "MAX_WINDOW_BYTES", 8)
    (root / "longline.json").write_bytes(b'{"minified":"' + b"x" * 100 + b'"}')
    result = _read(root, "longline.json")
    assert result["content"] == ""
    assert result["lines_read"] == 0
    assert result["truncated"] is True
    assert "exceeds" in result["note"]
    assert "line 1" in result["note"]


def test_os_error_becomes_structured_io_error(root: Path, monkeypatch):
    """A locked/denied file must produce a JSON error, never a raw crash."""

    def locked_read(self):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "read_bytes", locked_read)
    error = _read_error(root, "hello.txt")
    assert error["code"] == "IO_ERROR"
    assert "hello.txt" in error["message"]


def test_missing_file_returns_error_code(root: Path):
    error = _read_error(root, "missing.md")
    assert error["code"] == "FILE_NOT_FOUND"
    assert "missing.md" in error["message"]


def test_directory_returns_error_code(root: Path):
    assert _read_error(root, "sub")["code"] == "PATH_IS_DIRECTORY"


def test_parent_escape_rejected_even_when_target_exists(root: Path, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    error = _read_error(root, f"../{outside.name}/secret.txt")
    assert error["code"] == "PATH_OUTSIDE_WORKSPACE"


def test_absolute_path_outside_rejected(root: Path, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside-abs")
    target = outside / "secret.txt"
    target.write_text("secret", encoding="utf-8")
    error = _read_error(root, str(target))
    assert error["code"] == "PATH_OUTSIDE_WORKSPACE"


def test_absolute_path_inside_workspace_allowed(root: Path):
    """An absolute path that still resolves inside the cage is contained."""
    assert _read(root, str(root / "hello.txt"))["content"] == "l1\nl2\nl3"


def test_binary_file_rejected(root: Path):
    assert _read_error(root, "binary.bin")["code"] == "BINARY_FILE"


@pytest.mark.skipif(sys.platform != "win32", reason="the NUL device is Windows-specific")
def test_reserved_device_name_rejected(root: Path):
    """NUL resolves from any directory but is a device, not a readable file."""
    assert _read_error(root, "NUL")["code"] == "NOT_A_REGULAR_FILE"


def test_oversize_file_requires_window(root: Path, monkeypatch):
    monkeypatch.setattr(fs, "MAX_FILE_BYTES", 16)
    (root / "big.log").write_bytes(b"x" * 64 + b"\n" + b"y" * 8 + b"\n")
    error = _read_error(root, "big.log")
    assert error["code"] == "FILE_TOO_LARGE"
    windowed = _read(root, "big.log", offset=1, limit=10)
    assert windowed["lines_read"] == 2
    assert windowed["truncated"] is False


def test_absolute_readability_ceiling_blocks_even_windowed_reads(root: Path, monkeypatch):
    """No read mode may load an arbitrarily large file into memory."""
    monkeypatch.setattr(fs, "MAX_READABLE_BYTES", 32)
    (root / "huge.log").write_bytes(b"x" * 64 + b"\n")
    error = _read_error(root, "huge.log", offset=1, limit=1)
    assert error["code"] == "FILE_TOO_LARGE"
    assert "ceiling" in error["message"]
    assert _read_error(root, "huge.log")["code"] == "FILE_TOO_LARGE"


def test_invalid_offset_and_limit(root: Path):
    assert _read_error(root, "hello.txt", offset=0)["code"] == "INVALID_ARGUMENT"
    assert _read_error(root, "hello.txt", limit=-1)["code"] == "INVALID_ARGUMENT"


def test_tool_schema_exposes_only_model_arguments(root: Path):
    tool = make_read_file_tool(root)
    assert tool.name == "read_file"
    assert set(tool.args) == {"path", "offset", "limit"}
    assert tool.tool_call_schema.model_json_schema()["required"] == ["path"]
    assert tool.description


def test_tool_error_payload_is_json_first_arg(root: Path):
    """ToolException must carry the JSON object in args[0] (tool-level error
    handling forwards exactly that string to the model)."""
    with pytest.raises(ToolException) as exc_info:
        _read_file(root, "missing.md", 1, 0)
    payload = json.loads(exc_info.value.args[0])
    assert payload["error"]["code"] == "FILE_NOT_FOUND"


@pytest.mark.skipif(sys.platform != "win32", reason="the Win32 verbatim path form is Windows-specific")
def test_verbatim_inside_workspace_is_read(root: Path):
    """Win32 verbatim form of a domain-internal path must be accepted:
    resolve() keeps the prefix, so the cage strips it before comparing."""
    result = _read(root, "\\\\?\\" + str(root / "hello.txt"))
    assert result["content"] == "l1\nl2\nl3"
    assert result["path"] == "hello.txt"
