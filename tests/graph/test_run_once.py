"""Smoke tests for the run_once task runner and CLI (fake model, no provider)."""

import json
import logging
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from alkaid.agent.run_once import main, run_task


class FakeToolCallingModel(FakeMessagesListChatModel):
    """Accepts bind_tools as a no-op and returns itself, like a bound model."""

    def bind_tools(self, tools, **kwargs):  # tools are ignored: the script drives responses
        return self


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "README.md").write_bytes(b"demo workspace readme\n")
    return tmp_path


def test_run_task_success_trace_and_final_state(workspace: Path, caplog):
    model = FakeToolCallingModel(
        responses=[
            AIMessage("", tool_calls=[
                {"name": "read_file", "args": {"path": "README.md"}, "id": "call_1", "type": "tool_call"}
            ]),
            AIMessage("readme summary"),
        ]
    )
    echoed: list[str] = []
    caplog.set_level(logging.INFO)
    outcome = run_task("read the readme", workspace=str(workspace), model=model, echo=echoed.append)

    assert len(outcome["trace"]) == 3
    assert outcome["trace"] == echoed  # echo receives each line as produced
    assert "tool_call read_file" in outcome["trace"][0]
    assert "status=success" in outcome["trace"][1]
    assert outcome["trace"][1].startswith("[2] tools: read_file id=call_1")
    assert "text (14 chars)" in outcome["trace"][2]

    assert len(outcome["messages"]) == 4
    assert outcome["messages"][-1].content == "readme summary"
    assert outcome["duration_s"] >= 0

    # The success path must emit the full event pair (failure emits run.failed).
    event_types = [getattr(r, "event", {}).get("type") for r in caplog.records]
    assert "run.started" in event_types
    assert "run.completed" in event_types


def test_run_task_error_path_surfaces_in_trace(workspace: Path):
    model = FakeToolCallingModel(
        responses=[
            AIMessage("", tool_calls=[
                {"name": "read_file", "args": {"path": "missing.md"}, "id": "call_e", "type": "tool_call"}
            ]),
            AIMessage("it failed"),
        ]
    )
    outcome = run_task("read the missing file", workspace=str(workspace), model=model)
    assert "status=error" in outcome["trace"][1]
    assert "FILE_NOT_FOUND" in outcome["trace"][1]
    assert json.loads(outcome["messages"][2].content)["error"]["code"] == "FILE_NOT_FOUND"


def test_run_task_failure_logs_run_failed_and_reraises(workspace: Path, caplog):
    class ExplodingModel(FakeToolCallingModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise RuntimeError("provider outage")

    caplog.set_level(logging.INFO)
    with pytest.raises(RuntimeError, match="provider outage"):
        run_task("anything", workspace=str(workspace), model=ExplodingModel(responses=[AIMessage("x")]))

    event_types = [getattr(r, "event", {}).get("type") for r in caplog.records]
    assert "run.failed" in event_types
    assert "run.completed" not in event_types
    failed = next(r for r in caplog.records if getattr(r, "event", {}).get("type") == "run.failed")
    assert "RuntimeError" in failed.event["error"]


def _read_file_call(call_id: str, path: str) -> AIMessage:
    return AIMessage(
        "",
        tool_calls=[{"name": "read_file", "args": {"path": path}, "id": call_id, "type": "tool_call"}],
    )


def test_run_task_echoes_edit_diff_into_trace(workspace: Path):
    model = FakeToolCallingModel(
        responses=[
            AIMessage("", tool_calls=[
                {
                    "name": "write_file",
                    "args": {"path": "new.txt", "content": "hello\nworld\n"},
                    "id": "call_w",
                    "type": "tool_call",
                }
            ]),
            AIMessage("created it"),
        ]
    )
    outcome = run_task("create new.txt", workspace=str(workspace), model=model)
    assert (workspace / "new.txt").read_bytes() == b"hello\nworld\n"
    trace_text = "\n".join(outcome["trace"])
    assert "--- a/new.txt" in trace_text
    assert "+++ b/new.txt" in trace_text
    assert "+hello" in trace_text
    # Read-only results must not grow diff lines.
    outcome_read = run_task("read it", workspace=str(workspace), model=FakeToolCallingModel(
        responses=[_read_file_call("call_r", "new.txt"), AIMessage("ok")]
    ))
    read_trace = "\n".join(outcome_read["trace"])
    assert "+++" not in read_trace


def test_main_rejects_missing_workspace(tmp_path: Path, capsys):
    rc = main(["x", "--workspace", str(tmp_path / "nope")])
    assert rc == 2
    assert "does not exist" in capsys.readouterr().err


def test_main_success_with_injected_model(tmp_path: Path, monkeypatch, capsys):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "README.md").write_bytes(b"hello readme\n")
    # Isolate CWD so the run's logs/ directory and any .env lookup stay in tmp.
    monkeypatch.chdir(tmp_path)
    fake = FakeToolCallingModel(
        responses=[_read_file_call("call_1", "README.md"), AIMessage("all done")]
    )
    monkeypatch.setattr("alkaid.agent.run_once.build_chat_model", lambda settings=None: fake)

    rc = main(["read it", "--workspace", str(ws)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "tool_call read_file" in out
    assert "status=success" in out
    assert "all done" in out


def test_main_recursion_blowup_exits_1(tmp_path: Path, monkeypatch, capsys):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "README.md").write_bytes(b"loop fodder\n")
    monkeypatch.chdir(tmp_path)

    # A model that proposes a tool call on every turn loops until the limit.
    # Each turn must return a FRESH AIMessage: replaying one shared object
    # would reuse its id, and add_messages would replace the earlier state
    # entry in place instead of appending, ending the "loop" immediately.
    class LoopingModel(FakeToolCallingModel):
        # FakeMessagesListChatModel is a pydantic model: extra state must be
        # declared as fields, ad-hoc attributes are rejected.
        path: str = ""
        turns: int = 0

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.turns += 1
            message = AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {"path": self.path},
                        "id": f"call_loop_{self.turns}",
                        "type": "tool_call",
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=message)])

    monkeypatch.setattr(
        "alkaid.agent.run_once.build_chat_model",
        lambda settings=None: LoopingModel(responses=[AIMessage("x")], path="README.md"),
    )

    rc = main(["loop forever", "--workspace", str(ws)])
    assert rc == 1
    assert "recursion limit" in capsys.readouterr().err
