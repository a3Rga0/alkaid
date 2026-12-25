"""Tests for the search_text tool.

Assertions are engine-independent wherever possible (this machine has no
ripgrep on PATH, others may); engine-specific behavior is pinned either by
forcing the Python engine or by mocking the ripgrep subprocess.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from langchain_core.tools import ToolException

from alkaid.tools import filesystem as fs
from alkaid.tools.filesystem import _glob_files, _search_text

EXPECTED_BASIC = [("a.txt", 1), ("a.txt", 2), ("sub/b.py", 1)]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_bytes(b"needle l1\nneedle l2\nplain l3\n")
    (root / "sub").mkdir()
    (root / "sub" / "b.py").write_bytes(b"py needle\nplain\n")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "j.js").write_bytes(b"needle\n")
    # a nested ignored dir: the engines must exclude it at any depth
    (root / "packages" / "api" / "node_modules").mkdir(parents=True)
    (root / "packages" / "api" / "node_modules" / "deep.js").write_bytes(b"needle\n")
    return root


@pytest.fixture
def force_python(monkeypatch):
    """No ripgrep on PATH: deterministic pure-Python engine behavior."""
    real_which = shutil.which
    monkeypatch.setattr(fs.shutil, "which", lambda name: None if name == "rg" else real_which(name))


def _rg_event(path_text: str, line_number: int) -> dict:
    return {"type": "match", "data": {"path": {"text": path_text}, "line_number": line_number}}


def _completed(stdout: bytes, returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=["rg"], returncode=returncode, stdout=stdout, stderr=b"")


def _install_fake_rg(monkeypatch, stdout: bytes, returncode: int = 0) -> dict:
    """Point which() at a fake rg and serve canned subprocess output."""
    holder = {"argv": None, "cwd": None}

    def fake_run(argv, **kwargs):
        holder["argv"] = argv
        holder["cwd"] = kwargs.get("cwd")
        return _completed(stdout, returncode)

    monkeypatch.setattr(fs.shutil, "which", lambda name: "C:/Tools/rg.exe" if name == "rg" else None)
    monkeypatch.setattr(fs.subprocess, "run", fake_run)
    return holder


# ---------------------------------------------------------------------------
# engine-independent behavior
# ---------------------------------------------------------------------------


def test_basic_search_reports_every_matched_line(root: Path):
    result = _search_text(root, "needle", "", "", 50, 0, False)
    assert result["engine"] in {"python", "rg"}
    assert [(m["path"], m["line_number"]) for m in result["matches"]] == EXPECTED_BASIC
    assert result["matches_returned"] == 3
    assert result["total_matched"] == 3
    assert result["truncated"] is False
    assert result["note"] is None
    assert all(m["context"] is None for m in result["matches"])
    assert all(m["line_truncated"] is False for m in result["matches"])


def test_broad_search_filters_sensitive_hits_and_discloses_count(root: Path):
    (root / ".env").write_text("needle=environment-secret\n", encoding="utf-8")
    (root / "id_rsa").write_text("needle private-key\n", encoding="utf-8")

    for glob_filter in ("", "*", "**"):
        result = _search_text(root, "needle", "", glob_filter, 50, 0, False)
        assert [(m["path"], m["line_number"]) for m in result["matches"]] == EXPECTED_BASIC
        assert result["sensitive_filtered"] == 2
        assert "2 sensitive matched lines filtered" in result["note"]


def test_explicit_env_glob_retains_hits_after_permission_approval(root: Path):
    (root / ".env").write_bytes(b"needle=approved-for-this-call\n")
    (root / "id_rsa").write_bytes(b"needle private-key\n")

    env = _search_text(root, "needle", "", ".env*", 50, 0, False)
    assert [(m["path"], m["line"]) for m in env["matches"]] == [
        (".env", "needle=approved-for-this-call")
    ]
    assert env["sensitive_filtered"] == 0

    # Key material remains tool-layer denied even for a direct body call that
    # bypassed the permission gate in a unit test or an embedding application.
    key = _search_text(root, "needle", "", "id_*", 50, 0, False)
    assert key["matches"] == []
    assert key["sensitive_filtered"] == 1


def test_fallback_engine_matches_the_available_one(root: Path, monkeypatch):
    """With ripgrep forced unavailable the walker must return the same hits."""
    natural = _search_text(root, "needle", "", "", 50, 0, False)
    real_which = shutil.which
    monkeypatch.setattr(
        fs.shutil, "which", lambda name: None if name == "rg" else real_which(name)
    )
    fallback = _search_text(root, "needle", "", "", 50, 0, False)
    assert fallback["engine"] == "python"
    assert [(m["path"], m["line_number"]) for m in fallback["matches"]] == [
        (m["path"], m["line_number"]) for m in natural["matches"]
    ]


def test_glob_filter_without_separator_matches_basenames(root: Path):
    result = _search_text(root, "needle", "", "*.txt", 50, 0, False)
    assert [(m["path"], m["line_number"]) for m in result["matches"]] == [
        ("a.txt", 1),
        ("a.txt", 2),
    ]


def test_glob_filter_with_separator_matches_paths(root: Path):
    result = _search_text(root, "needle", "", "sub/*.py", 50, 0, False)
    assert [(m["path"], m["line_number"]) for m in result["matches"]] == [("sub/b.py", 1)]


def test_ignore_case_matches_case_variants(root: Path):
    result = _search_text(root, "NEEDLE", "", "", 50, 0, True)
    assert [(m["path"], m["line_number"]) for m in result["matches"]] == EXPECTED_BASIC


def test_context_window_centers_on_the_hit(root: Path):
    result = _search_text(root, "needle", "", "", 50, 1, False)
    hit = next(m for m in result["matches"] if m["path"] == "a.txt" and m["line_number"] == 2)
    assert hit["context"] == "needle l1\nneedle l2\nplain l3"


def test_invalid_arguments_are_structured_errors(root: Path):
    for args in (
        ("needle", "", "", 0, 0, False),
        ("needle", "", "", -1, 0, False),
        ("needle", "", "", fs.MAX_SEARCH_RESULTS + 1, 0, False),
        ("needle", "", "", 50, -1, False),
        ("needle", "", "", 50, fs.MAX_CONTEXT_LINES + 1, False),
        ("(unclosed", "", "", 50, 0, False),
        ("needle\x00tail", "", "", 50, 0, False),
    ):
        with pytest.raises(ToolException) as exc_info:
            _search_text(root, *args)
        assert json.loads(exc_info.value.args[0])["error"]["code"] == "INVALID_ARGUMENT"


def test_missing_base_is_file_not_found(root: Path):
    with pytest.raises(ToolException) as exc_info:
        _search_text(root, "needle", "nope", "", 5, 0, False)
    assert json.loads(exc_info.value.args[0])["error"]["code"] == "FILE_NOT_FOUND"


def test_base_file_is_not_a_directory(root: Path):
    with pytest.raises(ToolException) as exc_info:
        _search_text(root, "needle", "a.txt", "", 5, 0, False)
    assert json.loads(exc_info.value.args[0])["error"]["code"] == "NOT_A_DIRECTORY"


def test_long_line_preview_is_truncated(root: Path, monkeypatch):
    monkeypatch.setattr(fs, "LINE_PREVIEW_CHARS", 10)
    (root / "long.txt").write_bytes(b"needle " + b"x" * 40 + b"\n")
    result = _search_text(root, "needle", "", "", 50, 0, False)
    hit = next(m for m in result["matches"] if m["path"] == "long.txt")
    assert hit["line_truncated"] is True
    assert len(hit["line"]) == 11  # 10 chars + ellipsis
    assert hit["line"].startswith("needle")
    assert hit["line"].endswith("…")


def test_context_preview_is_capped(root: Path, monkeypatch):
    monkeypatch.setattr(fs, "CONTEXT_PREVIEW_CHARS", 10)
    result = _search_text(root, "needle", "", "*.txt", 50, 3, False)
    hit = next(m for m in result["matches"] if m["path"] == "a.txt" and m["line_number"] == 1)
    assert len(hit["context"]) == 11  # 10 chars + ellipsis
    assert hit["context"].endswith("…")


# ---------------------------------------------------------------------------
# python-engine-specific behavior (forced engine)
# ---------------------------------------------------------------------------


def test_result_cap_truncates_and_reports_total(root: Path, force_python):
    result = _search_text(root, "needle", "", "", 1, 0, False)
    assert result["matches_returned"] == 1
    assert result["truncated"] is True
    assert result["total_matched"] == 3
    assert "result cap of 1 reached of 3" in result["note"]


def test_binary_files_skipped_and_disclosed(root: Path, force_python):
    (root / "blob.bin").write_bytes(b"needle\x00needle\n")
    result = _search_text(root, "needle", "", "", 50, 0, False)
    assert all(m["path"] != "blob.bin" for m in result["matches"])
    assert "binary-looking files skipped" in result["note"]


def test_oversize_files_skipped_and_disclosed(root: Path, force_python, monkeypatch):
    monkeypatch.setattr(fs, "MAX_SEARCH_FILE_BYTES", 8)
    result = _search_text(root, "needle", "", "", 50, 0, False)
    assert result["matches"] == []
    assert "files above 8 bytes skipped" in result["note"]


# ---------------------------------------------------------------------------
# ripgrep engine integration (mocked subprocess; real rg via skipif)
# ---------------------------------------------------------------------------


def test_rg_engine_parses_json_events_and_verifies(root: Path, monkeypatch):
    events = [
        _rg_event(".\\a.txt", 1),
        _rg_event(".\\sub\\b.py", 1),
        {"type": "summary", "data": {"stats": {"matched_lines": 2}}},
    ]
    stdout = "\n".join(json.dumps(e) for e in events).encode("utf-8")
    _install_fake_rg(monkeypatch, stdout)
    result = _search_text(root, "needle", "", "", 50, 0, False)
    assert result["engine"] == "rg"
    assert [(m["path"], m["line_number"]) for m in result["matches"]] == [
        ("a.txt", 1),
        ("sub/b.py", 1),
    ]
    assert result["total_matched"] == 2


def test_rg_argv_carries_pattern_filters_and_cwd(root: Path, monkeypatch):
    holder = _install_fake_rg(monkeypatch, b"")
    result = _search_text(root, "needle", "sub", "*.py", 5, 0, True)
    argv = holder["argv"]
    assert result["engine"] == "rg"
    assert argv[0] == "C:/Tools/rg.exe"
    assert "--hidden" in argv
    assert "--no-ignore" in argv
    assert not any(a.startswith("--max-count") for a in argv)
    assert argv[argv.index("-e") + 1] == "needle"
    assert "-i" in argv
    assert "*.py" not in argv  # the include filter is applied in Python, not by rg
    assert "!**/node_modules" in argv  # the entry itself, file or directory
    assert "!**/node_modules/**" in argv  # and anything under it
    assert argv[-2:] == ["--", "."]
    assert holder["cwd"] == str(root / "sub")


def test_rg_failure_falls_back_to_the_python_walker(root: Path, monkeypatch):
    _install_fake_rg(monkeypatch, b"", returncode=2)
    result = _search_text(root, "needle", "", "", 50, 0, False)
    assert result["engine"] == "python"
    assert "ripgrep failed" in result["note"]
    assert [(m["path"], m["line_number"]) for m in result["matches"]] == EXPECTED_BASIC


def test_rg_timeout_falls_back_to_the_python_walker(root: Path, monkeypatch):
    monkeypatch.setattr(fs.shutil, "which", lambda name: "C:/Tools/rg.exe" if name == "rg" else None)

    def hang(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, 10)

    monkeypatch.setattr(fs.subprocess, "run", hang)
    result = _search_text(root, "needle", "", "", 50, 0, False)
    assert result["engine"] == "python"
    assert "ripgrep failed" in result["note"]


def test_pattern_valid_in_python_but_not_in_rg_falls_back(root: Path, monkeypatch):
    """Lookahead compiles in Python re but not in Rust regex; the walker
    handles it instead of surfacing a dialect error."""
    _install_fake_rg(monkeypatch, b"", returncode=2)
    result = _search_text(root, "needle(?= l)", "", "", 50, 0, False)
    assert result["engine"] == "python"
    assert [(m["path"], m["line_number"]) for m in result["matches"]] == [
        ("a.txt", 1),
        ("a.txt", 2),
    ]


def test_stale_rg_hits_are_dropped(root: Path, monkeypatch):
    stdout = json.dumps(_rg_event(".\\a.txt", 99)).encode("utf-8")
    _install_fake_rg(monkeypatch, stdout)
    result = _search_text(root, "needle", "", "", 50, 0, False)
    assert result["matches"] == []
    assert "1 stale hits dropped" in result["note"]


def test_rg_events_beyond_cap_report_the_true_total(root: Path, monkeypatch):
    """Every event is parsed (no early break), so the cap discloses the true
    total instead of a per-file-capped undercount."""
    events = [_rg_event(".\\a.txt", i) for i in range(1, 6)]  # 5 matched lines, cap 2
    stdout = "\n".join(json.dumps(e) for e in events).encode("utf-8")
    _install_fake_rg(monkeypatch, stdout)
    result = _search_text(root, "needle", "", "", 2, 0, False)
    assert result["engine"] == "rg"
    assert result["matches_returned"] == 2  # the cap slices before re-verification
    assert result["total_matched"] == 5
    assert result["truncated"] is True
    assert "reached of 5 matched lines" in result["note"]


def test_malformed_rg_events_are_skipped_and_disclosed(root: Path, monkeypatch):
    stdout = json.dumps(_rg_event(".\\a.txt", 1)).encode("utf-8") + b"\nnot json"
    _install_fake_rg(monkeypatch, stdout)
    result = _search_text(root, "needle", "", "", 50, 0, False)
    assert result["engine"] == "rg"
    assert [(m["path"], m["line_number"]) for m in result["matches"]] == [("a.txt", 1)]
    assert "1 unparseable ripgrep events skipped" in result["note"]


@pytest.mark.skipif(shutil.which("rg") is None, reason="no ripgrep installed on PATH")
def test_real_ripgrep_engine_is_used_when_available(root: Path):
    result = _search_text(root, "needle", "", "", 50, 0, False)
    assert result["engine"] == "rg"
    assert [(m["path"], m["line_number"]) for m in result["matches"]] == EXPECTED_BASIC


@pytest.mark.skipif(sys.platform != "win32", reason="PATHEXT script shims are Windows-only")
def test_rg_script_shims_are_refused_in_favor_of_the_walker(root: Path, monkeypatch):
    """A PATHEXT-resolved .bat/.cmd shim re-enters cmd.exe, whose quoting
    rules break argument isolation; only real executables may run as rg."""
    monkeypatch.setattr(fs.shutil, "which", lambda name: "C:/fake/rg.BAT" if name == "rg" else None)
    result = _search_text(root, "needle", "", "", 50, 0, False)
    assert result["engine"] == "python"
    assert [(m["path"], m["line_number"]) for m in result["matches"]] == EXPECTED_BASIC


def test_invalid_glob_filters_are_rejected(root: Path):
    for glob_filter in ("/sub/*.py", "..", "E:/x/*.py", "e:x"):
        with pytest.raises(ToolException) as exc_info:
            _search_text(root, "needle", "", glob_filter, 5, 0, False)
        assert json.loads(exc_info.value.args[0])["error"]["code"] == "INVALID_ARGUMENT"


def test_rg_events_with_subdir_base_are_joined_workspace_relative(root: Path, monkeypatch):
    stdout = json.dumps(_rg_event(".\\b.py", 1)).encode("utf-8")
    _install_fake_rg(monkeypatch, stdout)
    result = _search_text(root, "needle", "sub", "", 50, 0, False)
    assert result["engine"] == "rg"
    assert [(m["path"], m["line_number"]) for m in result["matches"]] == [("sub/b.py", 1)]


def test_rg_hit_on_a_nonmatching_line_is_dropped(root: Path, monkeypatch):
    # a.txt line 3 exists but does not match: the re-read verification drops it
    stdout = json.dumps(_rg_event(".\\a.txt", 3)).encode("utf-8")
    _install_fake_rg(monkeypatch, stdout)
    result = _search_text(root, "needle", "", "", 50, 0, False)
    assert result["matches"] == []
    assert "1 stale hits dropped" in result["note"]


def test_max_arguments_accepted_at_documented_bounds(root: Path):
    result = _search_text(root, "needle", "", "", fs.MAX_SEARCH_RESULTS, fs.MAX_CONTEXT_LINES, False)
    assert result["matches_returned"] >= 1


def test_nul_in_pattern_and_filters_is_rejected(root: Path):
    """A raw NUL byte cannot ride a subprocess argv (the OS raises ValueError),
    so it is malformed input before any engine is chosen."""
    with pytest.raises(ToolException) as exc_info:
        _search_text(root, "needle\x00tail", "", "", 50, 0, False)
    assert json.loads(exc_info.value.args[0])["error"]["code"] == "INVALID_ARGUMENT"
    for glob_filter in ("*.py\x00", "\x00"):
        with pytest.raises(ToolException) as exc_info:
            _search_text(root, "needle", "", glob_filter, 5, 0, False)
        assert json.loads(exc_info.value.args[0])["error"]["code"] == "INVALID_ARGUMENT"
    with pytest.raises(ToolException) as exc_info:
        _glob_files(root, "*.py\x00", "")
    assert json.loads(exc_info.value.args[0])["error"]["code"] == "INVALID_ARGUMENT"


def test_non_object_rg_events_are_counted_not_crashed(root: Path, monkeypatch):
    """An executable named rg.exe that is not ripgrep can emit non-object JSON:
    counted as malformed instead of crashing the run."""
    lines = [
        "[1, 2]",
        json.dumps({"type": "match", "data": {"path": "plain-string", "line_number": 1}}),
        json.dumps(_rg_event(".\\a.txt", 1)),
    ]
    _install_fake_rg(monkeypatch, "\n".join(lines).encode("utf-8"))
    result = _search_text(root, "needle", "", "", 50, 0, False)
    assert result["engine"] == "rg"
    assert [(m["path"], m["line_number"]) for m in result["matches"]] == [("a.txt", 1)]
    assert "2 unparseable ripgrep events skipped" in result["note"]


def test_entries_named_like_ignored_dirs_are_excluded_whatever_they_are(root: Path):
    """A FILE named .git (the git-worktree form) is skipped by name on both
    engines: the walker by entry name, ripgrep via the !**/name exclusion."""
    (root / ".git").write_bytes(b"needle\n")
    result = _search_text(root, "needle", "", "", 50, 0, False)
    assert all(m["path"] != ".git" for m in result["matches"])


# ---------------------------------------------------------------------------
# reparse-point defense
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "win32", reason="directory junctions are Windows-specific")
def test_search_does_not_leak_through_an_escaping_junction(root: Path, tmp_path_factory, make_junction):
    outside = tmp_path_factory.mktemp("j-out")
    (outside / "secret.py").write_bytes(b"needle\n")
    make_junction(root / "jleak", outside)
    result = _search_text(root, "needle", "", "", 50, 0, False)
    assert all("secret" not in m["path"] for m in result["matches"])
    assert "jleak" not in {m["path"].split("/")[0] for m in result["matches"]}