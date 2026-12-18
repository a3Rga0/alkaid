"""Unit tests for the file-editing tools (bodies, wiring, failure paths).

The invariants under test: byte-exact writes, whole-batch atomicity (a
failed edit leaves the file byte-for-byte unchanged with no temporary
residue), honest structured errors for every failure mode (including the
crash-shaped ones: device-name paths, unpaired surrogates, mid-write cage
escapes), the workspace cage extended to destructive operations, and the
(content, artifact) response split that only materializes through a full
tool-call dict invocation.
"""

import json
import os
import stat as stat_module
import tempfile
from pathlib import Path

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool, ToolException

import alkaid.tools.file_edit as fe
from alkaid.tools._cage import normcase_plain
from alkaid.tools.file_edit import (
    MAX_DIFF_CHARS,
    MAX_LINE_NUMBERS,
    EditSpec,
    _atomic_write_bytes,
    _multi_edit,
    _replace_in_file,
    _write_file,
    make_file_edit_tools,
    make_multi_edit_tool,
    make_replace_in_file_tool,
    make_write_file_tool,
)

# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def _decode_envelope(result: tuple[str, dict]) -> dict:
    """The content half must be the JSON serialization of the artifact half."""
    content, artifact = result
    assert isinstance(content, str)
    assert isinstance(artifact, dict)
    assert json.loads(content) == artifact
    return artifact


def _error_of(exc: pytest.ExceptionInfo) -> dict:
    """The {"error": {...}} object carried by a raised tool error."""
    return json.loads(exc.value.args[0])["error"]


def _dir_names(directory: Path) -> list[str]:
    """Exact sorted directory listing, for residue assertions.

    Fails on ANY unexpected file, not just ones matching the
    implementation's temporary-file prefix.
    """
    return sorted(e.name for e in directory.iterdir())


def _invoke_tool(tool: StructuredTool, call_id: str, **args: object) -> ToolMessage:
    """Invoke through a full tool-call dict, the way ToolNode does."""
    return tool.invoke({"name": tool.name, "args": args, "id": call_id, "type": "tool_call"})


# ---------------------------------------------------------------------------
# write_file
# ---------------------------------------------------------------------------


def test_write_file_creates_new_file_byte_exact(tmp_path: Path):
    content = "def add(a, b):\n    return a + b\n# 中文注释 ✓\n"
    envelope = _decode_envelope(_write_file(tmp_path, "pkg/new_file.py", content))
    assert (tmp_path / "pkg" / "new_file.py").read_bytes() == content.encode("utf-8")
    assert envelope["action"] == "created"
    assert envelope["bytes"] == len(content.encode("utf-8"))
    assert envelope["path"] == "pkg/new_file.py"
    assert _dir_names(tmp_path / "pkg") == ["new_file.py"]


def test_write_file_diff_of_creation_shows_added_lines(tmp_path: Path):
    envelope = _decode_envelope(_write_file(tmp_path, "notes.txt", "one\ntwo\n"))
    diff = envelope["diff"]
    assert "--- a/notes.txt" in diff
    assert "+++ b/notes.txt" in diff
    assert "+one" in diff and "+two" in diff
    assert envelope["diff_truncated"] is False


def test_write_file_overwrite_diff_shows_both_sides(tmp_path: Path):
    target = tmp_path / "app.py"
    target.write_bytes(b"def f():\n    return 1\n")
    envelope = _decode_envelope(_write_file(tmp_path, "app.py", "def f():\n    return 2\n"))
    assert envelope["action"] == "overwritten"
    assert target.read_bytes() == b"def f():\n    return 2\n"
    diff = envelope["diff"]
    assert "-    return 1" in diff
    assert "+    return 2" in diff


def test_write_file_idempotent_replay(tmp_path: Path):
    _write_file(tmp_path, "same.txt", "stable content\n")
    first = (tmp_path / "same.txt").read_bytes()
    _write_file(tmp_path, "same.txt", "stable content\n")
    assert (tmp_path / "same.txt").read_bytes() == first
    envelope = _decode_envelope(_write_file(tmp_path, "same.txt", "stable content\n"))
    assert envelope["diff"] == ""


def test_write_file_empty_content_creates_empty_file(tmp_path: Path):
    envelope = _decode_envelope(_write_file(tmp_path, "empty.txt", ""))
    assert (tmp_path / "empty.txt").read_bytes() == b""
    assert envelope["action"] == "created"
    assert envelope["bytes"] == 0


def test_write_file_rejects_nul_and_oversize(tmp_path: Path):
    with pytest.raises(ToolException) as e:
        _write_file(tmp_path, "bad.txt", "a\x00b")
    assert _error_of(e)["code"] == "INVALID_ARGUMENT"
    assert not (tmp_path / "bad.txt").exists()
    with pytest.raises(ToolException) as e:
        _write_file(tmp_path, "big.txt", "x" * (2 * 1024 * 1024 + 1))
    assert _error_of(e)["code"] == "INVALID_ARGUMENT"
    assert not (tmp_path / "big.txt").exists()
    assert _dir_names(tmp_path) == []


def test_write_file_rejects_directory_target_and_escapes(tmp_path: Path):
    (tmp_path / "adir").mkdir()
    with pytest.raises(ToolException) as e:
        _write_file(tmp_path, "adir", "nope")
    assert _error_of(e)["code"] == "PATH_IS_DIRECTORY"
    with pytest.raises(ToolException) as e:
        _write_file(tmp_path, "../outside.txt", "nope")
    assert _error_of(e)["code"] == "PATH_OUTSIDE_WORKSPACE"
    assert not (tmp_path.parent / "outside.txt").exists()


def test_write_file_over_binary_previous_content_is_allowed(tmp_path: Path):
    target = tmp_path / "blob.bin"
    target.write_bytes(b"\x00\x01\x02")
    envelope = _decode_envelope(_write_file(tmp_path, "blob.bin", "now text\n"))
    assert envelope["action"] == "overwritten"
    assert target.read_bytes() == b"now text\n"


def test_write_file_diff_is_capped(tmp_path: Path):
    big = "".join(f"line {i}\n" for i in range(20_000))
    envelope = _decode_envelope(_write_file(tmp_path, "big.txt", big))
    assert len(envelope["diff"]) <= MAX_DIFF_CHARS + 100
    assert envelope["diff_truncated"] is True
    assert envelope["note"]
    assert (tmp_path / "big.txt").read_bytes() == big.encode("utf-8")


def test_overwrite_of_huge_previous_content_omits_diff(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(fe, "MAX_EDIT_FILE_BYTES", 16)
    target = tmp_path / "big_old.txt"
    target.write_bytes(b"0123456789abcdefghij")  # 20 bytes > the patched ceiling
    envelope = _decode_envelope(_write_file(tmp_path, "big_old.txt", "small\n"))
    assert envelope["action"] == "overwritten"
    assert envelope["diff"] == ""
    assert "diff omitted" in envelope["note"]
    assert target.read_bytes() == b"small\n"


@pytest.mark.skipif(os.name != "nt", reason="device names are a Windows path form")
def test_windows_device_name_is_structured_error(tmp_path: Path):
    with pytest.raises(ToolException) as e:
        _write_file(tmp_path, "NUL", "data\n")
    assert _error_of(e)["code"] == "NOT_A_REGULAR_FILE"
    assert _dir_names(tmp_path) == []


def test_unpaired_surrogates_are_structured_rejections(tmp_path: Path):
    with pytest.raises(ToolException) as e:
        _write_file(tmp_path, "sur.txt", "before \ud800 after")
    assert _error_of(e)["code"] == "INVALID_ARGUMENT"
    assert not (tmp_path / "sur.txt").exists()
    (tmp_path / "ok.txt").write_bytes(b"hello\n")
    with pytest.raises(ToolException) as e:
        _replace_in_file(tmp_path, "ok.txt", "hello", "x\udfffy")
    assert _error_of(e)["code"] == "INVALID_ARGUMENT"
    assert (tmp_path / "ok.txt").read_bytes() == b"hello\n"


def test_overwrite_inherits_existing_file_mode(tmp_path: Path, monkeypatch):
    target = tmp_path / "app.sh"
    target.write_bytes(b"old\n")
    os.chmod(target, 0o755)
    mode_before = stat_module.S_IMODE(target.stat().st_mode)
    calls: list[int] = []
    real_chmod = os.chmod

    def recording_chmod(path, mode):
        calls.append(mode)
        return real_chmod(path, mode)

    monkeypatch.setattr(os, "chmod", recording_chmod)
    _write_file(tmp_path, "app.sh", "new\n")
    assert target.read_bytes() == b"new\n"
    # Observable contract first (POSIX discriminates modes); the recorded
    # chmod guards the Windows case, where every writable file stats the
    # same and the file mode alone cannot prove inheritance.
    assert stat_module.S_IMODE(target.stat().st_mode) == mode_before
    assert mode_before in calls


# ---------------------------------------------------------------------------
# replace_in_file
# ---------------------------------------------------------------------------


SAMPLE = (
    "def add(a, b):\n"
    "    return a + b\n"
    "\n"
    "def sub(a, b):\n"
    "    return a - b\n"
    "\n"
    "def mul(a, b):\n"
    "    return a * b\n"
)


def test_replace_unique_match_changes_only_target(tmp_path: Path):
    target = tmp_path / "core.py"
    target.write_bytes(SAMPLE.encode("utf-8"))
    envelope = _decode_envelope(
        _replace_in_file(
            tmp_path,
            "core.py",
            "def add(a, b):\n    return a + b",
            "def add(a, b):\n    return a + b + 0",
        )
    )
    new_text = target.read_text(encoding="utf-8")
    assert "return a + b + 0" in new_text
    # Everything outside the replaced span is untouched.
    assert "def sub(a, b):\n    return a - b" in new_text
    assert new_text.count("def mul") == 1
    assert envelope["replacements"] == 1
    assert envelope["line_numbers"] == [1]
    assert "+    return a + b + 0" in envelope["diff"]
    assert "-    return a + b" in envelope["diff"]


def test_replace_zero_matches_reports_closest_region(tmp_path: Path):
    target = tmp_path / "core.py"
    target.write_bytes(SAMPLE.encode("utf-8"))
    before_stat = target.stat()
    before_bytes = target.read_bytes()
    with pytest.raises(ToolException) as e:
        _replace_in_file(
            tmp_path,
            "core.py",
            "def add(a, b):\n    return a - b",  # right shape, wrong body
            "anything",
        )
    error = _error_of(e)
    assert error["code"] == "STRING_NOT_FOUND"
    # The closest region is quoted with 1-based line numbers to re-anchor:
    # the best window here is the def add block at the top of the file.
    assert f"{1:>6} | " in error["message"]
    assert "def add" in error["message"]
    assert target.stat().st_mtime_ns == before_stat.st_mtime_ns
    assert target.read_bytes() == before_bytes
    assert _dir_names(tmp_path) == ["core.py"]


def test_zero_match_closest_region_anchors_mid_file(tmp_path: Path):
    """A near-miss resembling a block below the file top must quote that block.

    The fragment re-anchors the model where the near-miss lives, not at an
    arbitrary top-of-file block.
    """
    target = tmp_path / "core.py"
    target.write_bytes(SAMPLE.encode("utf-8"))
    with pytest.raises(ToolException) as e:
        _replace_in_file(
            tmp_path,
            "core.py",
            "def mul(a, b):\n    return a * bbbb",  # resembles lines 7-8
            "anything",
        )
    error = _error_of(e)
    assert error["code"] == "STRING_NOT_FOUND"
    assert "def mul" in error["message"]
    # Preview spans file lines 4-9 (context around lines 7-8); line 1 must
    # not appear - a top-anchored fragment would be the wrong re-anchor.
    assert f"{1:>6} | " not in error["message"]
    assert f"{7:>6} | " in error["message"]


def test_zero_match_closest_region_fallback_for_tall_files(tmp_path: Path, monkeypatch):
    """The longest-common-block fallback produces the same structured error.

    Past the slide budget it must not crash or return an empty fragment.
    """
    monkeypatch.setattr(fe, "_SLIDE_LINE_BUDGET", 0)
    target = tmp_path / "core.py"
    target.write_bytes(SAMPLE.encode("utf-8"))
    with pytest.raises(ToolException) as e:
        _replace_in_file(
            tmp_path,
            "core.py",
            "def mul(a, b):\n    return a * bbbb",
            "anything",
        )
    error = _error_of(e)
    assert error["code"] == "STRING_NOT_FOUND"
    assert "def mul" in error["message"]


def test_replace_ambiguous_match_refuses_with_line_numbers(tmp_path: Path):
    target = tmp_path / "dup.txt"
    target.write_bytes(b"value = 1\nnoise\nvalue = 2\n")
    before_stat = target.stat()
    with pytest.raises(ToolException) as e:
        _replace_in_file(tmp_path, "dup.txt", "value =", "amount =")
    error = _error_of(e)
    assert error["code"] == "AMBIGUOUS_MATCH"
    assert "lines 1, 3" in error["message"]
    assert target.stat().st_mtime_ns == before_stat.st_mtime_ns
    assert target.read_bytes() == b"value = 1\nnoise\nvalue = 2\n"
    assert _dir_names(tmp_path) == ["dup.txt"]


def test_replace_all_replaces_every_occurrence(tmp_path: Path):
    target = tmp_path / "dup.txt"
    target.write_bytes(b"value = 1\nnoise\nvalue = 2\n")
    envelope = _decode_envelope(
        _replace_in_file(tmp_path, "dup.txt", "value =", "amount =", True)
    )
    assert target.read_bytes() == b"amount = 1\nnoise\namount = 2\n"
    assert envelope["replacements"] == 2
    assert envelope["line_numbers"] == [1, 3]


def test_replace_line_numbers_capped_in_envelope(tmp_path: Path):
    target = tmp_path / "many.txt"
    target.write_bytes(b"tick\n" * 80)
    envelope = _decode_envelope(_replace_in_file(tmp_path, "many.txt", "tick", "tock", True))
    assert envelope["replacements"] == 80
    assert len(envelope["line_numbers"]) == MAX_LINE_NUMBERS
    assert "capped" in envelope["note"]


def test_replace_adapts_bare_lf_needle_to_crlf_file(tmp_path: Path):
    target = tmp_path / "crlf.txt"
    target.write_bytes(b"alpha\r\nbeta\r\n")
    envelope = _decode_envelope(
        _replace_in_file(tmp_path, "crlf.txt", "alpha\nbeta", "gamma\ndelta")
    )
    assert target.read_bytes() == b"gamma\r\ndelta\r\n"
    assert "CRLF" in (envelope["note"] or "")


def test_crlf_adaptation_does_not_double_convert_crlf_replacement(tmp_path: Path):
    """A replacement that already carries CRLF must survive adaptation intact.

    Naive bare-LF expansion would write \r\r\n corruption.
    """
    target = tmp_path / "crlf2.txt"
    target.write_bytes(b"alpha\r\nbeta\r\n")
    _replace_in_file(tmp_path, "crlf2.txt", "alpha\nbeta", "DELTA\r\nomega")
    assert target.read_bytes() == b"DELTA\r\nomega\r\n"


def test_exact_match_wins_over_crlf_adaptation_in_mixed_eol_file(tmp_path: Path):
    """An exact bare-LF match wins; no adaptation may fire.

    The CRLF occurrence elsewhere in a mixed-endings file is a different
    span.
    """
    target = tmp_path / "mix.txt"
    target.write_bytes(b"p\r\nq\np\nq\n")
    envelope = _decode_envelope(_replace_in_file(tmp_path, "mix.txt", "p\nq", "NEW"))
    assert target.read_bytes() == b"p\r\nq\nNEW\n"
    assert envelope["note"] is None


def test_replace_preserves_bom_and_reports_encoding(tmp_path: Path):
    target = tmp_path / "bom.txt"
    target.write_bytes(b"\xef\xbb\xbfhello world\n")
    envelope = _decode_envelope(_replace_in_file(tmp_path, "bom.txt", "hello", "goodbye"))
    assert target.read_bytes() == b"\xef\xbb\xbfgoodbye world\n"
    assert envelope["encoding"] == "utf-8-sig"


def test_write_file_over_bom_file_drops_bom_and_discloses(tmp_path: Path):
    """write_file always writes UTF-8 without a BOM; dropping a previous
    file's BOM must be disclosed in the note, not passed silently."""
    target = tmp_path / "bom.txt"
    target.write_bytes(b"\xef\xbb\xbfhello world\n")
    envelope = _decode_envelope(_write_file(tmp_path, "bom.txt", "goodbye world\n"))
    assert envelope["action"] == "overwritten"
    assert target.read_bytes() == b"goodbye world\n"
    assert envelope["encoding"] == "utf-8"
    assert "BOM" in (envelope["note"] or "")
    # A BOM file with undecodable bytes decodes lossily (label "utf-8-sig
    # (lossy replacement)") and still loses its BOM: disclosed as well.
    target.write_bytes(b"\xef\xbb\xbfhello\n\xff\xfe bad\n")
    envelope = _decode_envelope(_write_file(tmp_path, "bom.txt", "clean now\n"))
    assert target.read_bytes() == b"clean now\n"
    note = envelope["note"] or ""
    assert "BOM" in note and "lossily" in note


def test_replace_refuses_lossy_decoded_file(tmp_path: Path):
    target = tmp_path / "mojibake.txt"
    target.write_bytes(b"ok text\n\xff\xfe broken\n")
    before = target.read_bytes()
    with pytest.raises(ToolException) as e:
        _replace_in_file(tmp_path, "mojibake.txt", "ok text", "edited")
    assert _error_of(e)["code"] == "NOT_EDITABLE_TEXT"
    assert target.read_bytes() == before


def test_replace_rejects_binary_missing_and_invalid_args(tmp_path: Path):
    (tmp_path / "bin.dat").write_bytes(b"a\x00b")
    with pytest.raises(ToolException) as e:
        _replace_in_file(tmp_path, "bin.dat", "a", "c")
    assert _error_of(e)["code"] == "BINARY_FILE"
    with pytest.raises(ToolException) as e:
        _replace_in_file(tmp_path, "missing.txt", "a", "b")
    assert _error_of(e)["code"] == "FILE_NOT_FOUND"
    (tmp_path / "adir").mkdir()
    with pytest.raises(ToolException) as e:
        _replace_in_file(tmp_path, "adir", "a", "b")
    assert _error_of(e)["code"] == "PATH_IS_DIRECTORY"
    with pytest.raises(ToolException) as e:
        _replace_in_file(tmp_path, "x.txt", "", "b")
    assert _error_of(e)["code"] == "INVALID_ARGUMENT"
    with pytest.raises(ToolException) as e:
        _replace_in_file(tmp_path, "x.txt", "a\x00", "b")
    assert _error_of(e)["code"] == "INVALID_ARGUMENT"


def test_replace_oversized_file_rejected(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(fe, "MAX_EDIT_FILE_BYTES", 10)
    (tmp_path / "big.txt").write_bytes(b"0123456789abcdefghij\n")
    with pytest.raises(ToolException) as e:
        _replace_in_file(tmp_path, "big.txt", "0", "1")
    assert _error_of(e)["code"] == "FILE_TOO_LARGE"


def test_edit_result_size_ceiling_enforced(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(fe, "MAX_WRITE_BYTES", 10)
    target = tmp_path / "grow.txt"
    target.write_bytes(b"abc\n")
    before = target.stat()
    with pytest.raises(ToolException) as e:
        _replace_in_file(tmp_path, "grow.txt", "abc", "0123456789abcdefghij")
    assert _error_of(e)["code"] == "INVALID_ARGUMENT"
    assert target.read_bytes() == b"abc\n"
    assert target.stat().st_mtime_ns == before.st_mtime_ns
    assert _dir_names(tmp_path) == ["grow.txt"]


# ---------------------------------------------------------------------------
# multi_edit
# ---------------------------------------------------------------------------


def test_multi_edit_applies_batch_sequentially_and_writes_once(tmp_path: Path):
    target = tmp_path / "core.py"
    target.write_bytes(SAMPLE.encode("utf-8"))
    envelope = _decode_envelope(
        _multi_edit(
            tmp_path,
            "core.py",
            [
                EditSpec(old_string="return a + b", new_string="return (a + b)"),
                # Second edit sees the first edit's result.
                EditSpec(old_string="return (a + b)", new_string="return (a + b) % MOD"),
            ],
        )
    )
    assert "return (a + b) % MOD" in target.read_text(encoding="utf-8")
    assert envelope["edits_applied"] == 2
    assert envelope["replacements"] == 2
    assert _dir_names(tmp_path) == ["core.py"]


def test_multi_edit_is_atomic_on_any_failure(tmp_path: Path):
    target = tmp_path / "core.py"
    target.write_bytes(SAMPLE.encode("utf-8"))
    before_stat = target.stat()
    with pytest.raises(ToolException) as e:
        _multi_edit(
            tmp_path,
            "core.py",
            [
                EditSpec(old_string="return a - b", new_string="return a - b - 0"),
                EditSpec(old_string="not in file at all", new_string="x"),
            ],
        )
    assert _error_of(e)["code"] == "STRING_NOT_FOUND"
    assert target.stat().st_mtime_ns == before_stat.st_mtime_ns
    assert target.read_bytes() == SAMPLE.encode("utf-8")
    assert _dir_names(tmp_path) == ["core.py"]


def test_multi_edit_rejects_empty_batch(tmp_path: Path):
    (tmp_path / "f.txt").write_bytes(b"content\n")
    with pytest.raises(ToolException) as e:
        _multi_edit(tmp_path, "f.txt", [])
    assert _error_of(e)["code"] == "INVALID_ARGUMENT"


def test_multi_edit_rejects_empty_or_nul_spec_strings(tmp_path: Path):
    """An empty old_string must be refused up front, like replace_in_file.

    It would scan for zero-length matches forever (and match everywhere).
    """
    (tmp_path / "f.txt").write_bytes(b"content\n")
    with pytest.raises(ToolException) as e:
        _multi_edit(tmp_path, "f.txt", [EditSpec(old_string="", new_string="X")])
    assert _error_of(e)["code"] == "INVALID_ARGUMENT"
    with pytest.raises(ToolException) as e:
        _multi_edit(tmp_path, "f.txt", [EditSpec(old_string="a", new_string="b\x00c")])
    assert _error_of(e)["code"] == "INVALID_ARGUMENT"
    assert (tmp_path / "f.txt").read_bytes() == b"content\n"


def test_multi_edit_replace_all_flag_flows_through(tmp_path: Path):
    target = tmp_path / "dup.txt"
    target.write_bytes(b"aa\nbb\naa\n")
    _multi_edit(
        tmp_path,
        "dup.txt",
        [
            EditSpec(old_string="aa", new_string="cc", replace_all=True),
            EditSpec(old_string="bb", new_string="dd"),
        ],
    )
    assert target.read_bytes() == b"cc\ndd\ncc\n"


def test_multi_edit_batch_with_ambiguous_edit_is_rejected(tmp_path: Path):
    """An ambiguous edit inside a batch refuses the whole batch atomically,
    exactly like a standalone replace_in_file."""
    target = tmp_path / "dup.txt"
    target.write_bytes(b"same\nmiddle\nsame\n")
    before_stat = target.stat()
    with pytest.raises(ToolException) as e:
        _multi_edit(
            tmp_path,
            "dup.txt",
            [
                EditSpec(old_string="middle", new_string="MIDDLE"),
                EditSpec(old_string="same", new_string="different"),
            ],
        )
    assert _error_of(e)["code"] == "AMBIGUOUS_MATCH"
    assert target.stat().st_mtime_ns == before_stat.st_mtime_ns
    assert target.read_bytes() == b"same\nmiddle\nsame\n"
    assert _dir_names(tmp_path) == ["dup.txt"]


def test_multi_edit_line_numbers_locate_replacements_in_final_text(tmp_path: Path):
    """Line numbers survive later edits that shift earlier lines.

    The first edit grows the file by three lines, so the second edit's
    match - line 3 of the intermediate text - lands on line 5 of the file
    actually written.
    """
    target = tmp_path / "grow.txt"
    target.write_bytes(b"a\nb\nc\n")
    envelope = _decode_envelope(
        _multi_edit(
            tmp_path,
            "grow.txt",
            [
                EditSpec(old_string="b", new_string="X\nY\nb"),
                EditSpec(old_string="c", new_string="C"),
            ],
        )
    )
    assert target.read_bytes() == b"a\nX\nY\nb\nC\n"
    assert envelope["replacements"] == 2
    assert envelope["line_numbers"] == [2, 5]


# ---------------------------------------------------------------------------
# atomicity failure injection
# ---------------------------------------------------------------------------


def test_failed_rename_leaves_original_intact_and_no_residue(tmp_path: Path, monkeypatch):
    target = tmp_path / "keep.txt"
    target.write_bytes(b"precious\n")
    before_stat = target.stat()

    def no_space(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", no_space)
    with pytest.raises(ToolException) as e:
        _write_file(tmp_path, "keep.txt", "garbage\n")
    assert _error_of(e)["code"] == "IO_ERROR"
    assert target.read_bytes() == b"precious\n"
    assert target.stat().st_mtime_ns == before_stat.st_mtime_ns
    assert _dir_names(tmp_path) == ["keep.txt"]


def test_failed_fsync_cleans_up_temporary_file(tmp_path: Path, monkeypatch):
    def no_space(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", no_space)
    with pytest.raises(ToolException) as e:
        _write_file(tmp_path, "fresh.txt", "content\n")
    assert _error_of(e)["code"] == "IO_ERROR"
    assert not (tmp_path / "fresh.txt").exists()
    assert _dir_names(tmp_path) == []


def test_crash_shaped_failure_mid_write_leaves_no_residue(tmp_path: Path, monkeypatch):
    """An exception that is neither OSError nor ToolException - here a
    plain RuntimeError out of fsync - must still clean up the temporary
    file while propagating unchanged."""

    def explode(*args, **kwargs):
        raise RuntimeError("simulated crash")

    monkeypatch.setattr(os, "fsync", explode)
    with pytest.raises(RuntimeError):
        _write_file(tmp_path, "crash.txt", "data\n")
    assert not (tmp_path / "crash.txt").exists()
    assert _dir_names(tmp_path) == []


def test_failed_mkdir_reports_io_error(tmp_path: Path):
    blocker = tmp_path / "blocker"
    blocker.write_bytes(b"i am a file\n")
    with pytest.raises(ToolException) as e:
        _write_file(tmp_path, "blocker/child.txt", "content\n")
    assert _error_of(e)["code"] == "IO_ERROR"
    assert blocker.read_bytes() == b"i am a file\n"
    assert _dir_names(tmp_path) == ["blocker"]


@pytest.mark.skipif(os.name != "nt", reason="replacing a read-only target is refused only on Windows")
def test_readonly_target_fails_without_residue(tmp_path: Path):
    target = tmp_path / "locked.txt"
    target.write_bytes(b"keep\n")
    os.chmod(target, stat_module.S_IREAD)
    try:
        with pytest.raises(ToolException) as e:
            _write_file(tmp_path, "locked.txt", "nope\n")
        assert _error_of(e)["code"] == "IO_ERROR"
        assert target.read_bytes() == b"keep\n"
        # The read-only bit was copied onto the temporary before the failed
        # rename; cleanup must clear it or the residue file survives.
        assert _dir_names(tmp_path) == ["locked.txt"]
    finally:
        os.chmod(target, stat_module.S_IREAD | stat_module.S_IWRITE)


def test_write_aborted_when_tmp_lands_outside_cage(tmp_path: Path, monkeypatch):
    """A parent swapped for an outside-pointing junction mid-write aborts.

    The swap between resolve and mkstemp must end in a structured error,
    never a write outside the workspace.
    """
    outside = tmp_path.parent / "alkaid-outside-probe"
    outside.mkdir()
    real_mkstemp = tempfile.mkstemp

    def swapped_mkstemp(*args, **kwargs):
        kwargs["dir"] = str(outside)  # simulate the post-swap resolution
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr(tempfile, "mkstemp", swapped_mkstemp)
    with pytest.raises(ToolException) as e:
        _write_file(tmp_path, "sub/f.txt", "data\n")
    assert _error_of(e)["code"] == "PATH_OUTSIDE_WORKSPACE"
    assert _dir_names(outside) == []  # the escaped temporary was removed
    assert not (tmp_path / "sub" / "f.txt").exists()


def test_atomic_write_refuses_junction_swap_destination(tmp_path: Path, make_junction):
    """The same race reached through a real junction.

    The resolved-destination re-check before the rename must refuse and
    leave no outside residue.
    """
    ws = tmp_path / "ws"
    (ws / "sub").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    root_norm = normcase_plain(ws.resolve())
    target = ws / "sub" / "f.txt"  # resolved inside the cage before the swap
    os.rename(ws / "sub", tmp_path / "sub_real")
    make_junction(ws / "sub", outside)
    with pytest.raises(ToolException) as e:
        _atomic_write_bytes(ws, root_norm, target, b"data\n")
    assert _error_of(e)["code"] == "PATH_OUTSIDE_WORKSPACE"
    assert _dir_names(outside) == []


# ---------------------------------------------------------------------------
# protected paths (.git)
# ---------------------------------------------------------------------------


def test_git_internals_are_protected_from_writes(tmp_path: Path):
    (tmp_path / ".git" / "hooks").mkdir(parents=True)
    (tmp_path / ".git" / "config").write_bytes(b"[core]\n")
    with pytest.raises(ToolException) as e:
        _write_file(tmp_path, ".git/hooks/pre-commit", "#!/bin/sh\n")
    assert _error_of(e)["code"] == "PROTECTED_PATH"
    with pytest.raises(ToolException) as e:
        _replace_in_file(tmp_path, ".git/config", "[core]", "[core]\n")
    assert _error_of(e)["code"] == "PROTECTED_PATH"
    with pytest.raises(ToolException) as e:
        _multi_edit(tmp_path, ".git/config", [EditSpec(old_string="[core]", new_string="x")])
    assert _error_of(e)["code"] == "PROTECTED_PATH"
    assert not (tmp_path / ".git" / "hooks" / "pre-commit").exists()
    assert (tmp_path / ".git" / "config").read_bytes() == b"[core]\n"
    # A nested .git (submodule-style layout) is equally refused.
    (tmp_path / "pkg" / ".git").mkdir(parents=True)
    with pytest.raises(ToolException) as e:
        _write_file(tmp_path, "pkg/.git/x", "y")
    assert _error_of(e)["code"] == "PROTECTED_PATH"
    # Lookalike names stay writable.
    _write_file(tmp_path, ".gitty", "fine\n")
    assert (tmp_path / ".gitty").read_bytes() == b"fine\n"


def test_junction_alias_into_git_is_caught(tmp_path: Path, make_junction):
    (tmp_path / ".git").mkdir()
    make_junction(tmp_path / "gitz", tmp_path / ".git")
    with pytest.raises(ToolException) as e:
        _write_file(tmp_path, "gitz/hook.txt", "payload\n")
    assert _error_of(e)["code"] == "PROTECTED_PATH"
    assert _dir_names(tmp_path / ".git") == []


def test_git_alias_spellings_are_protected(tmp_path: Path):
    """Windows alias spellings of a ".git" component are refused up front.

    Trailing spaces or dots and alternate-data-stream suffixes are
    normalized by the filesystem past a plain string compare, so the
    component check must catch them before anything is created on disk.
    """
    for path in (".git /hooks/pre-commit", ".git./hooks/pre-commit", ".git:hooks"):
        with pytest.raises(ToolException) as e:
            _write_file(tmp_path, path, "payload\n")
        assert _error_of(e)["code"] == "PROTECTED_PATH", path
    # Refusal happens before any directory creation: no residue at all.
    assert _dir_names(tmp_path) == []


@pytest.mark.skipif(os.name != "nt", reason="case folding is a Windows filesystem behavior")
def test_git_case_folding_is_protected(tmp_path: Path):
    with pytest.raises(ToolException) as e:
        _write_file(tmp_path, ".GIT/hooks/pre-commit", "payload\n")
    assert _error_of(e)["code"] == "PROTECTED_PATH"
    assert _dir_names(tmp_path) == []


def test_midwrite_junction_swap_into_git_is_refused(tmp_path: Path, make_junction):
    """A directory swapped for a junction into the workspace's own .git
    mid-write is refused at the pre-rename re-check.

    The upfront protected-path check passed (the path spelled a normal
    directory and never left the cage); only the destination re-check
    immediately before the rename can catch the swap.
    """
    ws = tmp_path / "ws"
    (ws / ".git").mkdir(parents=True)
    (ws / "sub").mkdir()
    root_norm = normcase_plain(ws.resolve())
    target = ws / "sub" / "f.txt"  # spelled and resolved inside the cage
    os.rename(ws / "sub", tmp_path / "sub_real")
    make_junction(ws / "sub", ws / ".git")
    with pytest.raises(ToolException) as e:
        _atomic_write_bytes(ws, root_norm, target, b"payload\n")
    assert _error_of(e)["code"] == "PROTECTED_PATH"
    assert _dir_names(ws / ".git") == []


# ---------------------------------------------------------------------------
# tool wiring: content/artifact split and schema surface
# ---------------------------------------------------------------------------


def test_write_tools_split_content_and_artifact_via_tool_call_dict(tmp_path: Path):
    for tool, args in [
        (make_write_file_tool(tmp_path), {"path": "w.txt", "content": "written\n"}),
        (
            make_replace_in_file_tool(tmp_path),
            {"path": "w.txt", "old_string": "written", "new_string": "edited"},
        ),
    ]:
        result = _invoke_tool(tool, "call_1", **args)
        assert isinstance(result, ToolMessage)
        assert result.status == "success"
        assert result.artifact is not None
        assert json.loads(result.content) == result.artifact
        assert result.artifact["path"] == "w.txt"
    assert (tmp_path / "w.txt").read_bytes() == b"edited\n"


def test_multi_edit_tool_round_trip(tmp_path: Path):
    (tmp_path / "m.txt").write_bytes(b"one\ntwo\n")
    tool = make_multi_edit_tool(tmp_path)
    result = _invoke_tool(
        tool,
        "call_m",
        path="m.txt",
        edits=[{"old_string": "one", "new_string": "ONE"}, {"old_string": "two", "new_string": "TWO"}],
    )
    assert result.status == "success"
    assert (tmp_path / "m.txt").read_bytes() == b"ONE\nTWO\n"
    assert result.artifact["edits_applied"] == 2


def test_error_invocation_yields_error_tool_message_without_artifact(tmp_path: Path):
    tool = make_replace_in_file_tool(tmp_path)
    result = _invoke_tool(tool, "call_e", path="none.txt", old_string="a", new_string="b")
    assert result.status == "error"
    assert result.artifact is None
    assert json.loads(result.content)["error"]["code"] == "FILE_NOT_FOUND"


def test_plain_invocation_returns_content_only(tmp_path: Path):
    # The documented artifact trap: without a tool-call dict there is no
    # ToolMessage, so only the content half comes back.
    result = make_write_file_tool(tmp_path).invoke({"path": "p.txt", "content": "x\n"})
    assert isinstance(result, str)
    assert json.loads(result)["path"] == "p.txt"


def test_edit_registry_and_wiring(tmp_path: Path):
    tools = {tool.name: tool for tool in make_file_edit_tools(tmp_path)}
    assert set(tools) == {"write_file", "replace_in_file", "multi_edit"}
    for name, tool in tools.items():
        assert tool.handle_tool_error is True, name
        schema = tool.tool_call_schema.model_json_schema()
        for param, spec in schema["properties"].items():
            if param == "edits":
                continue  # array of objects: described via its item schema below
            assert spec.get("description"), f"{name}.{param} has no model-visible description"
        assert "Returns a JSON object" in tool.description, name
        assert '"error"' in tool.description, name
    # "required" carries no ordering semantics in JSON Schema; compare as sets.
    assert set(tools["write_file"].tool_call_schema.model_json_schema()["required"]) == {
        "path",
        "content",
    }
    assert set(tools["replace_in_file"].tool_call_schema.model_json_schema()["required"]) == {
        "path",
        "old_string",
        "new_string",
    }
    assert set(tools["multi_edit"].tool_call_schema.model_json_schema()["required"]) == {
        "path",
        "edits",
    }
    # The nested edit item schema must describe its own fields.
    defs = tools["multi_edit"].tool_call_schema.model_json_schema().get("$defs", {})
    edit_defs = next(iter(defs.values()))
    for param, spec in edit_defs["properties"].items():
        assert spec.get("description"), f"EditSpec.{param} has no description"


def test_path_cage_shared_with_read_tools(tmp_path: Path):
    with pytest.raises(ToolException) as e:
        _write_file(tmp_path, "../escape.txt", "nope")
    assert _error_of(e)["code"] == "PATH_OUTSIDE_WORKSPACE"
    with pytest.raises(ToolException) as e:
        _replace_in_file(tmp_path, "../escape.txt", "a", "b")
    assert _error_of(e)["code"] == "PATH_OUTSIDE_WORKSPACE"
    assert not (tmp_path.parent / "escape.txt").exists()
