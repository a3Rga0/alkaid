"""Graph-level tests driven by a scripted fake model (no provider involved).

The fake replays a fixed list of AIMessages. Its bind_tools is a no-op so
the graph-building code path is identical to the real-model one.
"""

import json
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END

from alkaid.agent.graph import RECURSION_LIMIT, build_agent, route_after_model
from alkaid.agent.prompts import SYSTEM_PROMPT


class FakeToolCallingModel(FakeMessagesListChatModel):
    """Accepts bind_tools as a no-op and returns itself, like a bound model."""

    def bind_tools(self, tools, **kwargs):  # tools are ignored: the script drives responses
        return self


def _call(call_id: str, name: str = "read_file", **args: object) -> dict:
    """A tool-call dict in the shape ToolNode receives; name defaults to
    read_file so read-side tests read as one-liners."""
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "README.md").write_bytes(b"alkaid demo readme\nsecond line\n")
    return tmp_path


def _run(responses: list[AIMessage], workspace: Path, task: str = "go") -> list:
    graph = build_agent(FakeToolCallingModel(responses=responses), workspace)
    result = graph.invoke({"messages": [HumanMessage(content=task)]}, {"recursion_limit": RECURSION_LIMIT})
    return result["messages"]


def test_plain_reply_goes_straight_to_end(workspace: Path):
    messages = _run([AIMessage("OK")], workspace)
    assert len(messages) == 2
    assert isinstance(messages[-1], AIMessage)
    assert messages[-1].content == "OK"
    assert not messages[-1].tool_calls
    assert not [m for m in messages if isinstance(m, ToolMessage)]


def test_tool_call_round_trip_pairs_ids(workspace: Path):
    messages = _run(
        [
            AIMessage("", tool_calls=[_call("call_1", path="README.md")]),
            AIMessage("here is the summary"),
        ],
        workspace,
    )
    assert len(messages) == 4
    proposed, result = messages[1], messages[2]
    assert proposed.tool_calls[0]["id"] == "call_1"
    assert isinstance(result, ToolMessage)
    assert result.tool_call_id == "call_1"
    assert result.status == "success"
    payload = json.loads(result.content)
    assert "demo readme" in payload["content"]
    assert isinstance(messages[3], AIMessage)
    assert messages[3].content == "here is the summary"


def test_failed_read_returns_error_tool_message_and_loop_continues(workspace: Path):
    messages = _run(
        [
            AIMessage("", tool_calls=[_call("call_err", path="missing.md")]),
            AIMessage("the read failed, so I cannot summarize it"),
        ],
        workspace,
    )
    result = messages[2]
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    error = json.loads(result.content)["error"]
    assert error["code"] == "FILE_NOT_FOUND"
    # The model sees the failure and still produces the final answer.
    assert isinstance(messages[3], AIMessage)
    assert messages[3].content == "the read failed, so I cannot summarize it"


def test_path_escape_is_error_not_crash(workspace: Path):
    messages = _run(
        [
            AIMessage("", tool_calls=[_call("call_esc", path="../outside.txt")]),
            AIMessage("rejected"),
        ],
        workspace,
    )
    result = messages[2]
    assert result.status == "error"
    assert json.loads(result.content)["error"]["code"] == "PATH_OUTSIDE_WORKSPACE"


def test_parallel_tool_calls_each_get_their_own_result(workspace: Path):
    messages = _run(
        [
            AIMessage(
                "",
                tool_calls=[
                    _call("call_a", path="README.md"),
                    _call("call_b", path="missing.md"),
                ],
            ),
            AIMessage("mixed results"),
        ],
        workspace,
    )
    tool_messages = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    assert set(tool_messages) == {"call_a", "call_b"}
    assert tool_messages["call_a"].status == "success"
    assert tool_messages["call_b"].status == "error"


def test_windowed_read_args_flow_through(workspace: Path):
    messages = _run(
        [
            AIMessage("", tool_calls=[_call("call_w", path="README.md", offset=2, limit=1)]),
            AIMessage("done"),
        ],
        workspace,
    )
    payload = json.loads(messages[2].content)
    assert payload["content"] == "second line"


def test_router_sends_to_tools_only_for_pending_calls(workspace: Path):
    assert route_after_model({"messages": [HumanMessage("hi"), AIMessage("answer")]}) == END
    with_calls = {"messages": [HumanMessage("hi"), AIMessage("", tool_calls=[_call("c1")])]}
    assert route_after_model(with_calls) == "tools"
    answered = {
        "messages": [
            HumanMessage("hi"),
            AIMessage("", tool_calls=[_call("c1")]),
            ToolMessage(content="{}", tool_call_id="c1"),
        ]
    }
    assert route_after_model(answered) == END


def test_model_receives_system_prompt_every_turn(workspace: Path):
    """The honesty/grounding rules ride on the system prompt; losing them
    must fail loudly, and the fake model ignores its input by design."""
    seen_prompts: list[list] = []

    class RecordingModel(FakeToolCallingModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            seen_prompts.append(list(messages))
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    fake = RecordingModel(
        responses=[
            AIMessage("", tool_calls=[_call("call_p", path="README.md")]),
            AIMessage("done"),
        ]
    )
    graph = build_agent(fake, workspace)
    graph.invoke({"messages": [HumanMessage(content="go")]}, {"recursion_limit": RECURSION_LIMIT})

    assert len(seen_prompts) == 2  # one prompt per model turn
    for prompt in seen_prompts:
        assert isinstance(prompt[0], SystemMessage)
        assert prompt[0].content == SYSTEM_PROMPT
    # The system prompt is prepended, never accumulated into state.
    assert len(seen_prompts[1]) == len(seen_prompts[0]) + 2  # +AI(tool_calls) +ToolMessage


def test_list_files_round_trip_pairs_ids(workspace: Path):
    messages = _run(
        [
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "list_files",
                        "args": {"path": "", "max_depth": 2},
                        "id": "call_l1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage("structure summary"),
        ],
        workspace,
    )
    result = messages[2]
    assert isinstance(result, ToolMessage)
    assert result.status == "success"
    assert result.tool_call_id == "call_l1"
    payload = json.loads(result.content)
    assert payload["path"] == "."
    assert [e["path"] for e in payload["entries"]] == ["README.md"]
    assert isinstance(messages[3], AIMessage)


def test_search_text_round_trip_returns_matches(workspace: Path):
    (workspace / "sub").mkdir()
    (workspace / "sub" / "b.py").write_bytes(b"py needle\n")
    messages = _run(
        [
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "search_text",
                        "args": {"pattern": "needle"},
                        "id": "call_s1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage("found it"),
        ],
        workspace,
    )
    payload = json.loads(messages[2].content)
    assert messages[2].status == "success"
    assert [(m["path"], m["line_number"]) for m in payload["matches"]] == [("sub/b.py", 1)]


def test_mixed_readonly_tools_in_one_batch_pair_ids(workspace: Path):
    (workspace / "other.md").write_bytes(b"zz\n")
    messages = _run(
        [
            AIMessage(
                "",
                tool_calls=[
                    _call("call_r", path="README.md"),
                    {
                        "name": "glob_files",
                        "args": {"pattern": "**/*.md"},
                        "id": "call_g",
                        "type": "tool_call",
                    },
                    _call("call_m", path="missing.md"),
                ],
            ),
            AIMessage("done"),
        ],
        workspace,
    )
    tool_messages = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    assert set(tool_messages) == {"call_r", "call_g", "call_m"}
    assert tool_messages["call_r"].status == "success"
    glob_payload = json.loads(tool_messages["call_g"].content)
    assert set(glob_payload["matches"]) == {"README.md", "other.md"}
    assert tool_messages["call_m"].status == "error"
    assert json.loads(tool_messages["call_m"].content)["error"]["code"] == "FILE_NOT_FOUND"


def test_tool_error_path_flows_back_through_tool_node(workspace: Path):
    """A structured error from any tool must become a ToolMessage
    (not a crash) and the loop must continue."""
    messages = _run(
        [
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "list_files",
                        "args": {"path": "../outside"},
                        "id": "call_le",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage("rejected"),
        ],
        workspace,
    )
    result = messages[2]
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert json.loads(result.content)["error"]["code"] == "PATH_OUTSIDE_WORKSPACE"
    assert isinstance(messages[3], AIMessage)  # the loop survives the failure


def test_write_file_round_trip_creates_file_and_artifact(workspace: Path):
    """A write tool call must execute through ToolNode, land the exact bytes
    on disk, and split its response into ToolMessage content + artifact."""
    messages = _run(
        [
            AIMessage(
                "",
                tool_calls=[
                    _call("call_w1", name="write_file", path="notes.md", content="fresh notes\n")
                ],
            ),
            AIMessage("file written"),
        ],
        workspace,
    )
    result = messages[2]
    assert isinstance(result, ToolMessage)
    assert result.tool_call_id == "call_w1"
    assert result.status == "success"
    assert (workspace / "notes.md").read_bytes() == b"fresh notes\n"
    payload = json.loads(result.content)
    assert payload["action"] == "created"
    assert "+fresh notes" in payload["diff"]
    # The artifact half carries the same envelope for UI-side consumers.
    assert result.artifact == payload


def test_replace_in_file_round_trip_edits_and_verifies(workspace: Path):
    (workspace / "app.py").write_bytes(b"def f():\n    return 1\n")
    messages = _run(
        [
            AIMessage(
                "",
                tool_calls=[
                    _call(
                        "call_r1",
                        name="replace_in_file",
                        path="app.py",
                        old_string="return 1",
                        new_string="return 2",
                    )
                ],
            ),
            AIMessage("patched"),
        ],
        workspace,
    )
    result = messages[2]
    assert result.status == "success"
    assert (workspace / "app.py").read_bytes() == b"def f():\n    return 2\n"
    assert json.loads(result.content)["replacements"] == 1
    assert result.artifact["line_numbers"] == [2]


def test_ambiguous_edit_is_error_and_loop_continues(workspace: Path):
    (workspace / "dup.txt").write_bytes(b"same\nmiddle\nsame\n")
    messages = _run(
        [
            AIMessage(
                "",
                tool_calls=[
                    _call(
                        "call_amb",
                        name="replace_in_file",
                        path="dup.txt",
                        old_string="same",
                        new_string="different",
                    )
                ],
            ),
            AIMessage("the edit was ambiguous, so I did nothing"),
        ],
        workspace,
    )
    result = messages[2]
    assert result.status == "error"
    assert json.loads(result.content)["error"]["code"] == "AMBIGUOUS_MATCH"
    assert (workspace / "dup.txt").read_bytes() == b"same\nmiddle\nsame\n"
    assert result.artifact is None  # failures carry no artifact
    assert isinstance(messages[3], AIMessage)


def test_multi_edit_round_trip_applies_batch(workspace: Path):
    (workspace / "todo.txt").write_bytes(b"buy milk\nwalk dog\n")
    messages = _run(
        [
            AIMessage(
                "",
                tool_calls=[
                    _call(
                        "call_me",
                        name="multi_edit",
                        path="todo.txt",
                        edits=[
                            {"old_string": "milk", "new_string": "oats"},
                            {"old_string": "dog", "new_string": "cat"},
                        ],
                    )
                ],
            ),
            AIMessage("both done"),
        ],
        workspace,
    )
    result = messages[2]
    assert result.status == "success"
    assert (workspace / "todo.txt").read_bytes() == b"buy oats\nwalk cat\n"
    assert result.artifact["edits_applied"] == 2


def test_parallel_same_file_edits_in_one_batch_both_land(workspace: Path):
    """Tool calls proposed in one assistant message execute concurrently;
    the edit tools must serialize their read-modify-write spans so neither
    change is silently lost."""
    markers = "marker0\n" + "\n".join(f"filler{i}" for i in range(1, 20)) + "\nmarker20\n"
    (workspace / "markers.txt").write_bytes(markers.encode("utf-8"))
    messages = _run(
        [
            AIMessage(
                "",
                tool_calls=[
                    _call(
                        "call_p0",
                        name="replace_in_file",
                        path="markers.txt",
                        old_string="marker0",
                        new_string="changed0",
                    ),
                    _call(
                        "call_p20",
                        name="replace_in_file",
                        path="markers.txt",
                        old_string="marker20",
                        new_string="changed20",
                    ),
                ],
            ),
            AIMessage("both applied"),
        ],
        workspace,
    )
    tool_messages = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    assert set(tool_messages) == {"call_p0", "call_p20"}
    assert all(m.status == "success" for m in tool_messages.values())
    final = (workspace / "markers.txt").read_text(encoding="utf-8")
    assert "changed0" in final
    assert "changed20" in final
