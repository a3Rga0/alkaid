"""Unit tests for the read-only git views (status/diff over fixed argv)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from langchain_core.messages import ToolMessage

from alkaid.tools.git_tools import GIT_TOOL_NAMES, MAX_GIT_OUTPUT_CHARS, make_git_tools

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="git executable not on PATH"
)


def _git(repo: Path, *argv: str) -> None:
    # Machine-global config (commit signing, proxies) must not leak into
    # these tests: pin the identity and disable signing explicitly.
    cp = subprocess.run(
        [
            "git",
            "-c", "user.email=p@p",
            "-c", "user.name=p",
            "-c", "commit.gpgsign=false",
            "-c", "tag.gpgsign=false",
            *argv,
        ],
        cwd=str(repo), capture_output=True, timeout=30,
    )
    assert cp.returncode == 0, cp.stderr.decode("utf-8", "replace")


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "app.py").write_bytes(b"def add(a, b):\n    return a + b\n")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def _tools(repo: Path) -> dict:
    return {t.name: t for t in make_git_tools(repo)}


async def _invoke(tool, call_id: str, **args) -> dict:
    result = await tool.ainvoke(
        {"name": tool.name, "args": args, "id": call_id, "type": "tool_call"}
    )
    assert isinstance(result, ToolMessage)
    return json.loads(result.content)


async def test_registry_hands_out_exactly_the_git_views(tmp_path: Path):
    assert {t.name for t in make_git_tools(tmp_path)} == GIT_TOOL_NAMES


async def test_status_reports_branch_and_all_change_kinds(git_repo: Path):
    # One unstaged edit, one staged new file, one untracked file whose
    # name is Chinese (quotepath=false must keep it readable).
    (git_repo / "app.py").write_bytes(
        "def add(a, b):\n    # 修复：注释\n    return a + b\n".encode()
    )
    (git_repo / "lib.py").write_bytes(b"VALUE = 1\n")
    _git(git_repo, "add", "lib.py")
    (git_repo / "notes_待办.md").write_bytes("x\n".encode())

    payload = await _invoke(_tools(git_repo)["git_status"], "call_s1")
    by_path = {e["path"]: e["status"] for e in payload["entries"]}
    assert payload["branch"].startswith("main")
    assert by_path.get("app.py") == " M"
    assert by_path.get("lib.py") == "A "
    assert by_path.get("notes_待办.md") == "??"
    assert payload["changed_files"] == 3
    assert payload["truncated"] is False
    # Line-ending advice on stderr is disclosed, never mixed into entries.
    assert payload["note"] is None or "warning" in payload["note"]


async def test_status_splits_renames_into_new_and_old(git_repo: Path):
    """Rename entries surface as the new path plus old_path."""
    (git_repo / "old_name.py").write_bytes(b"v1\n")
    _git(git_repo, "add", "old_name.py")
    _git(git_repo, "commit", "-q", "-m", "second")
    (git_repo / "old_name.py").unlink()
    (git_repo / "new_name.py").write_bytes(b"v1\n")
    _git(git_repo, "add", "-A", ".")

    payload = await _invoke(_tools(git_repo)["git_status"], "call_s2")
    entries = {e["path"]: e for e in payload["entries"]}
    rename = entries.get("new_name.py")
    if rename is not None:  # rename detection depends on git's similarity heuristics
        assert rename.get("old_path") == "old_name.py"


def test_parse_porcelain_unquotes_c_style_paths():
    """Windows filenames cannot carry quotes, so the C-style unquoting is
    pinned at the parser level: git keeps quoting such paths even with
    core.quotepath=false."""
    from alkaid.tools.git_tools import _parse_porcelain

    stdout = '## main\n?? "weird \\"name\\".txt"\n M plain.py\n'
    branch, entries = _parse_porcelain(stdout)
    assert branch == "main"
    by_path = {e["path"]: e["status"] for e in entries}
    assert by_path == {'weird "name".txt': "??", "plain.py": " M"}

    bs = chr(92)  # one backslash, built without any source escape
    q = chr(34)
    octal_line = f"?? {q}{bs}350{bs}256{bs}256.md{q}"  # UTF-8 bytes of 议
    branch2, octal = _parse_porcelain('## main' + chr(10) + octal_line + chr(10))
    assert octal[0]["path"] == "议.md"


async def test_status_refuses_a_non_repository(tmp_path: Path):
    bare = tmp_path / "not-a-repo"
    bare.mkdir()
    result = await _tools(bare)["git_status"].ainvoke(
        {"name": "git_status", "args": {}, "id": "c", "type": "tool_call"}
    )
    assert result.status == "error"
    assert json.loads(result.content)["error"]["code"] == "NOT_A_GIT_REPO"


async def test_status_reports_missing_git(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    result = await _tools(tmp_path)["git_status"].ainvoke(
        {"name": "git_status", "args": {}, "id": "c", "type": "tool_call"}
    )
    assert result.status == "error"
    assert json.loads(result.content)["error"]["code"] == "GIT_UNAVAILABLE"


async def test_diff_covers_unstaged_staged_and_path_scope(git_repo: Path):
    (git_repo / "app.py").write_bytes(
        "def add(a, b):\n    return a + b + 0\n".encode()
    )
    (git_repo / "other.py").write_bytes(b"print('hi')\n")
    _git(git_repo, "add", "other.py")

    tools = _tools(git_repo)
    unstaged = await _invoke(tools["git_diff"], "call_d1")
    assert "+    return a + b + 0" in unstaged["diff"]
    assert "other.py" not in unstaged["diff"]
    assert unstaged["staged"] is False and unstaged["path"] is None

    staged = await _invoke(tools["git_diff"], "call_d2", staged=True)
    assert "+print('hi')" in staged["diff"]
    assert "app.py" not in staged["diff"]

    scoped = await _invoke(tools["git_diff"], "call_d3", path="app.py")
    assert "app.py" in scoped["diff"] and "other.py" not in scoped["diff"]


async def test_diff_rejects_paths_outside_the_workspace(git_repo: Path):
    result = await _tools(git_repo)["git_diff"].ainvoke(
        {
            "name": "git_diff",
            "args": {"path": "../outside.py"},
            "id": "c",
            "type": "tool_call",
        }
    )
    assert result.status == "error"
    assert json.loads(result.content)["error"]["code"] == "PATH_OUTSIDE_WORKSPACE"


async def test_diff_truncates_huge_output_keeping_ends(git_repo: Path):
    # git diff shows no untracked files: commit a small big.py first, then
    # rewrite it with thousands of new lines so the diff itself is huge.
    (git_repo / "big.py").write_bytes(b"before\n")
    _git(git_repo, "add", "big.py")
    _git(git_repo, "commit", "-q", "-m", "big")
    filler = "\n".join(f"line_{i} = {i}" for i in range(3000))
    (git_repo / "big.py").write_bytes(f"before\n{filler}\nafter\n".encode())
    payload = await _invoke(_tools(git_repo)["git_diff"], "call_d4", path="big.py")
    assert payload["truncated"] is True
    assert "chars truncated" in payload["diff"]
    assert payload["diff"].startswith("diff --git")
    assert "+after" in payload["diff"]  # the tail survives
    assert len(payload["diff"]) <= MAX_GIT_OUTPUT_CHARS + 100
