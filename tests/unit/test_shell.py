"""Unit tests for the shell execution tool (encoding, timeout, reporting).

The invariants under test: honest reporting (exit codes as-is, timeouts
flagged with whatever partial output reached the pipe, never a pretended
success), the three-layer encoding contract (environment injection,
PowerShell preamble, deterministic decode with disclosure), whole-tree
kills on timeout, and registration flowing only through the agent graph,
where the permission gate disciplines the tool.
"""

import asyncio
import json
import os
import re
from pathlib import Path

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import ToolException

import alkaid.tools.shell as sh
from alkaid.tools.file_edit import make_file_edit_tools
from alkaid.tools.filesystem import make_filesystem_tools
from alkaid.tools.shell import (
    CAPTURE_GRACE_S,
    MAX_OUTPUT_CHARS,
    SHELL_TOOL_NAME,
    _run_command,
    _truncate_middle,
    decode_output,
    make_run_command_tool,
)

pytestmark = pytest.mark.skipif(os.name != "nt", reason="the shell tool targets PowerShell")

QUICK = "Write-Output 'ok'"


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


# ---------------------------------------------------------------------------
# decode / truncate helpers
# ---------------------------------------------------------------------------


def test_decode_output_prefers_clean_utf8_and_strips_bom():
    assert decode_output(b"hello") == ("hello", None)
    assert decode_output(b"\xef\xbb\xbfhello") == ("hello", None)
    assert decode_output(b"\xef\xbb\xbf\xef\xbb\xbfhello") == ("hello", None)


def test_decode_output_falls_back_to_gbk_with_disclosure():
    text, note = decode_output("中文探针".encode("gbk"))
    assert text == "中文探针"
    assert note is not None and "GBK" in note


def test_decode_output_lossy_when_neither_codec_is_valid():
    text, note = decode_output(b"\x80\xbf\x81")
    assert "�" in text
    assert note is not None and "lossy" in note


def test_truncate_middle_keeps_head_and_tail_with_count():
    assert _truncate_middle("a" * MAX_OUTPUT_CHARS) == ("a" * MAX_OUTPUT_CHARS, False)
    cut, truncated = _truncate_middle("a" * (MAX_OUTPUT_CHARS + 5000))
    assert truncated is True
    omitted = int(re.search(r"\[(\d+) chars truncated\]", cut).group(1))
    assert omitted == 5000
    assert cut.startswith("a" * 100) and cut.endswith("a" * 100)


# ---------------------------------------------------------------------------
# encoding three layers (end to end through the executor)
# ---------------------------------------------------------------------------


async def test_powershell_own_strings_arrive_as_utf8(tmp_path: Path):
    """Layer 2: the preamble makes PowerShell's own strings UTF-8."""
    envelope = _decode_envelope(await _run_command(tmp_path, "Write-Output '中文探针'", None))
    assert envelope["exit_code"] == 0
    assert envelope["stdout"].strip() == "中文探针"
    assert envelope["encoding_note"] is None


async def test_python_child_output_arrives_as_utf8(tmp_path: Path, monkeypatch):
    """Layer 1: forced PYTHONUTF8 makes python children UTF-8 on pipes.

    The ambient environment is scrubbed first: a developer shell that
    already exports PYTHONUTF8 would mask a regression in the tool's own
    injection (the child would be UTF-8 either way).
    """
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    envelope = _decode_envelope(
        await _run_command(tmp_path, "python -c \"print('中文探针')\"", None)
    )
    assert envelope["exit_code"] == 0
    assert envelope["stdout"].strip() == "中文探针"
    assert envelope["encoding_note"] is None


async def test_chinese_piped_into_native_stdin_round_trips(tmp_path: Path):
    """The preamble covers BOTH PowerShell directions: strings piped into
    a native command's stdin are transcoded with $OutputEncoding, which
    defaults to ASCII and would turn non-ASCII input into question marks."""
    echo_py = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"
    envelope = _decode_envelope(
        await _run_command(tmp_path, f"'中文探针' | python -c \"{echo_py}\"", None)
    )
    assert envelope["exit_code"] == 0
    assert envelope["stdout"].strip() == "中文探针"
    assert envelope["encoding_note"] is None


async def test_shell_child_does_not_inherit_provider_credentials(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("ALKAI_API_KEY", "parent-provider-key")
    monkeypatch.setenv("BOCHA_API_KEY", "parent-search-key")
    envelope = _decode_envelope(
        await _run_command(
            tmp_path,
            "python -c \"import os; print(os.environ.get('ALKAI_API_KEY')); "
            "print(os.environ.get('BOCHA_API_KEY')); print(bool(os.environ.get('PATH')))\"",
            None,
        )
    )
    assert envelope["exit_code"] == 0
    assert envelope["stdout"].splitlines() == ["None", "None", "True"]


async def test_python_children_run_unbuffered(tmp_path: Path):
    """Unbuffered python pipes mean printed output reaches the pipe as it
    is printed - what a timeout kill captures is what was said, not what
    happened to be flushed."""
    envelope = _decode_envelope(
        await _run_command(
            tmp_path, "python -c \"import os; print(os.environ.get('PYTHONUNBUFFERED'))\"", None
        )
    )
    assert envelope["stdout"].strip() == "1"


async def test_gbk_output_decoded_and_disclosed(tmp_path: Path):
    """Layer 3: raw GBK bytes from any program decode with a disclosed note."""
    envelope = _decode_envelope(
        await _run_command(
            tmp_path,
            "python -c \"import sys; sys.stdout.buffer.write('中文探针'.encode('gbk'))\"",
            None,
        )
    )
    assert envelope["stdout"].strip() == "中文探针"
    assert "GBK" in (envelope["encoding_note"] or "")


# ---------------------------------------------------------------------------
# honest reporting
# ---------------------------------------------------------------------------


async def test_nonzero_exit_code_is_reported_as_is(tmp_path: Path):
    envelope = _decode_envelope(await _run_command(tmp_path, "exit 3", None))
    assert envelope["exit_code"] == 3
    assert envelope["timed_out"] is False


async def test_powershell_error_goes_to_stderr_with_rc_one(tmp_path: Path):
    envelope = _decode_envelope(await _run_command(tmp_path, "if (", None))
    assert envelope["exit_code"] == 1
    assert envelope["stdout"].strip() == ""
    assert envelope["stderr"].strip() != ""


async def test_stdout_and_stderr_are_captured_separately(tmp_path: Path):
    envelope = _decode_envelope(
        await _run_command(
            tmp_path,
            "python -c \"print('to-out'); import sys; print('to-err', file=sys.stderr)\"",
            None,
        )
    )
    assert envelope["stdout"].strip() == "to-out"
    assert envelope["stderr"].strip() == "to-err"


async def test_working_directory_is_the_workspace_root(tmp_path: Path):
    envelope = _decode_envelope(await _run_command(tmp_path, "(Get-Location).Path", None))
    assert os.path.normcase(envelope["stdout"].strip()) == os.path.normcase(str(tmp_path))


async def test_output_truncated_head_and_tail(tmp_path: Path):
    total = MAX_OUTPUT_CHARS + 5002  # 'x' * 25000 plus CRLF
    envelope = _decode_envelope(
        await _run_command(tmp_path, f"Write-Output ('x' * {total - 2})", None)
    )
    assert envelope["stdout_truncated"] is True
    omitted = int(re.search(r"\[(\d+) chars truncated\]", envelope["stdout"]).group(1))
    assert omitted == total - MAX_OUTPUT_CHARS  # everything beyond head+tail


async def test_output_at_the_cap_is_not_truncated(tmp_path: Path):
    envelope = _decode_envelope(
        await _run_command(tmp_path, f"Write-Output ('y' * {MAX_OUTPUT_CHARS - 2})", None)
    )
    assert envelope["stdout_truncated"] is False
    assert len(envelope["stdout"]) == MAX_OUTPUT_CHARS


# ---------------------------------------------------------------------------
# timeout: tree kill and partial output
# ---------------------------------------------------------------------------


async def test_timeout_kills_the_tree_and_keeps_flushed_output(tmp_path: Path):
    """A timeout must kill spawned children (not just the shell) and keep
    whatever had already been flushed to the pipe."""
    heartbeat = tmp_path / "heartbeat.txt"
    helper = tmp_path / "_hb.py"
    helper.write_text(
        "import time\n"
        "print('child-flushed', flush=True)\n"
        f"p = r'{heartbeat}'\n"
        "open(p, 'w').write('alive\\n')\n"
        "while True:\n"
        "    time.sleep(0.3)\n"
        "    open(p, 'a').write('tick\\n')\n",
        encoding="utf-8",
    )
    command = "[Console]::Out.Write('flushed-start'); [Console]::Out.Flush(); python _hb.py"
    try:
        # The budget must cover shell startup plus the child's boot and
        # two flushes on a loaded machine, so it stays generous.
        envelope = _decode_envelope(await _run_command(tmp_path, command, 5))
        assert envelope["timed_out"] is True
        assert envelope["exit_code"] is None
        assert "flushed-start" in envelope["stdout"]
        assert "child-flushed" in envelope["stdout"]
        assert "killed" in (envelope["note"] or "")
        # Wait for the heartbeat to exist (child boot) before relying on
        # it, so the tree-kill proof cannot race the child's startup.
        for _ in range(30):
            if heartbeat.exists():
                break
            await asyncio.sleep(0.1)
        # Tree-kill proof: the grandchild python stops touching the file.
        size = heartbeat.stat().st_size
        await asyncio.sleep(1.5)
        assert heartbeat.stat().st_size == size
    finally:
        helper.unlink(missing_ok=True)


async def test_timeout_with_no_pipe_output_discloses_empty_capture(tmp_path: Path):
    """When nothing reached the pipe, stdout is empty and the note still
    states the capture is best-effort - never a pretended completeness."""
    envelope = _decode_envelope(await _run_command(tmp_path, "Start-Sleep -Seconds 30", 3))
    assert envelope["timed_out"] is True
    assert envelope["exit_code"] is None
    assert envelope["stdout"] == ""
    assert envelope["stderr"] == ""
    assert "pipe" in (envelope["note"] or "")


async def test_timeout_reports_what_reached_the_pipe(tmp_path: Path):
    """Output that reached the pipe before the kill is delivered; the note
    always states the capture is best-effort, never fakes completeness."""
    envelope = _decode_envelope(
        await _run_command(tmp_path, "Write-Output 'buffered-visible'; Start-Sleep -Seconds 30", 5)
    )
    assert envelope["timed_out"] is True
    assert envelope["exit_code"] is None
    assert "buffered-visible" in envelope["stdout"]
    assert "pipe" in (envelope["note"] or "")


async def test_orphaned_descendant_cannot_block_the_call_forever(tmp_path: Path):
    """A process orphaned by an exited parent survives the tree kill and
    holds the pipe open; the call must still end within the budget plus
    the capture grace, with the abandonment disclosed."""
    command = (
        "python -c \"import subprocess; "
        "subprocess.Popen(['python','-c','import time; time.sleep(15)']); "
        "print('bg-up', flush=True)\""
    )
    envelope = _decode_envelope(await _run_command(tmp_path, command, 3))
    assert envelope["timed_out"] is True
    assert "abandoned" in (envelope["note"] or "")
    # The whole call ended in bounded time: budget + grace + startup slack.
    assert envelope["duration_s"] < 3 + CAPTURE_GRACE_S + 4


async def test_command_completing_within_budget_is_not_timed_out(tmp_path: Path):
    envelope = _decode_envelope(await _run_command(tmp_path, QUICK, 10))
    assert envelope["timed_out"] is False
    assert envelope["exit_code"] == 0
    assert envelope["stdout"].strip() == "ok"
    assert envelope["encoding_note"] is None  # pure ASCII: the trivial base state


# ---------------------------------------------------------------------------
# argument validation and spawn failure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    ["", "   ", "a\x00b", "x" * (sh.MAX_COMMAND_CHARS + 1)],
)
async def test_invalid_commands_are_rejected(tmp_path: Path, command: str):
    with pytest.raises(ToolException) as e:
        await _run_command(tmp_path, command, None)
    assert _error_of(e)["code"] == "INVALID_ARGUMENT"


@pytest.mark.parametrize("timeout_s", [0, -5, sh.MAX_TIMEOUT_S + 1])
async def test_out_of_range_timeout_is_rejected(tmp_path: Path, timeout_s: int):
    with pytest.raises(ToolException) as e:
        await _run_command(tmp_path, QUICK, timeout_s)
    assert _error_of(e)["code"] == "INVALID_ARGUMENT"


async def test_spawn_failure_is_a_structured_error(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(sh, "SHELL_PATH", "alkaid-no-such-shell.exe")
    with pytest.raises(ToolException) as e:
        await _run_command(tmp_path, QUICK, None)
    assert _error_of(e)["code"] == "SPAWN_ERROR"


# ---------------------------------------------------------------------------
# tool wiring: schema, invocation paths, file-registry exclusion
# ---------------------------------------------------------------------------


def test_tool_schema_and_envelope_split(tmp_path: Path):
    tool = make_run_command_tool(tmp_path)
    assert tool.name == SHELL_TOOL_NAME
    assert tool.handle_tool_error is True  # errors must flow back, not crash ToolNode
    assert "Returns a JSON object" in tool.description
    assert '"error"' in tool.description
    schema = tool.tool_call_schema.model_json_schema()
    for param in ("command", "timeout_s"):
        assert schema["properties"][param].get("description"), f"{param} undescribed"
    assert set(schema.get("required", [])) == {"command"}
    result = tool.invoke(
        {"name": tool.name, "args": {"command": QUICK}, "id": "call_sh", "type": "tool_call"}
    )
    assert isinstance(result, ToolMessage)
    assert result.status == "success"
    assert result.artifact is not None
    assert json.loads(result.content) == result.artifact
    assert result.artifact["stdout"].strip() == "ok"


def test_error_invocation_yields_error_tool_message_without_artifact(tmp_path: Path):
    tool = make_run_command_tool(tmp_path)
    result = tool.invoke(
        {"name": tool.name, "args": {"command": ""}, "id": "call_err", "type": "tool_call"}
    )
    assert result.status == "error"
    assert result.artifact is None
    assert json.loads(result.content)["error"]["code"] == "INVALID_ARGUMENT"


async def test_stderr_truncation_is_per_stream(tmp_path: Path):
    total = MAX_OUTPUT_CHARS + 500
    envelope = _decode_envelope(
        await _run_command(
            tmp_path,
            "python -c \"import sys; sys.stderr.write('e' * " + str(total) + ")\"",
            None,
        )
    )
    assert envelope["stderr_truncated"] is True
    assert re.search(r"\[\d+ chars truncated\]", envelope["stderr"])
    assert envelope["stdout_truncated"] is False


async def test_unusable_working_directory_is_a_structured_spawn_error(tmp_path: Path):
    with pytest.raises(ToolException) as e:
        await _run_command(tmp_path / "no-such-dir", QUICK, None)
    assert _error_of(e)["code"] == "SPAWN_ERROR"


async def test_async_invocation_path_returns_the_same_envelope(tmp_path: Path):
    content, artifact = await make_run_command_tool(tmp_path).coroutine(command=QUICK)
    assert json.loads(content) == artifact
    assert artifact["stdout"].strip() == "ok"


def test_shell_tool_is_absent_from_the_file_registries(tmp_path: Path):
    """The file registries stay file-scoped: the shell tool reaches the
    model only through the agent graph's toolset, where the permission
    gate disciplines it."""
    assert make_run_command_tool(tmp_path).name == SHELL_TOOL_NAME
    names = {t.name for t in [*make_filesystem_tools(tmp_path), *make_file_edit_tools(tmp_path)]}
    assert SHELL_TOOL_NAME not in names
