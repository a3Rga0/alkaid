"""Graph-level tests driven by a scripted fake model (no provider involved).

The fake replays a fixed list of AIMessages. Its bind_tools is a no-op so
the graph-building code path is identical to the real-model one. Read
tools run under every policy while write and command tools need a
permissive one - the tests inject whichever policy the scenario exercises.
"""

import json
import logging
import os
import sys
import uuid
from pathlib import Path

import aiosqlite
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import SecretStr
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END
from langgraph.types import Command

from alkaid.agent.graph import RECURSION_LIMIT, build_agent, route_after_model
from alkaid.agent.prompts import SYSTEM_PROMPT
from alkaid.permissions.policy import PermissionPolicy
from alkaid.runtime.ledger import IntentLedger
from alkaid.runtime.storage import SqliteIntentLedger
from fakes import FakeToolCallingModel


def _call(call_id: str, name: str = "read_file", **args: object) -> dict:
    """A tool-call dict in the shape ToolNode receives; name defaults to
    read_file so read-side tests read as one-liners."""
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


async def _run(
    responses: list[AIMessage],
    workspace: Path,
    task: str = "go",
    policy: PermissionPolicy | None = None,
    ledger: IntentLedger | None = None,
) -> list:
    graph = build_agent(
        FakeToolCallingModel(responses=responses), workspace, policy=policy, ledger=ledger
    )
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content=task)]},
        {
            "recursion_limit": RECURSION_LIMIT,
            "configurable": {"thread_id": f"test-{uuid.uuid4().hex}"},
        },
    )
    return result["messages"]


async def test_plain_reply_goes_straight_to_end(workspace: Path):
    messages = await _run([AIMessage("OK")], workspace)
    assert len(messages) == 2
    assert isinstance(messages[-1], AIMessage)
    assert messages[-1].content == "OK"
    assert not messages[-1].tool_calls
    assert not [m for m in messages if isinstance(m, ToolMessage)]


async def test_tool_call_round_trip_pairs_ids(workspace: Path):
    messages = await _run(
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


async def test_failed_read_returns_error_tool_message_and_loop_continues(workspace: Path):
    messages = await _run(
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


async def test_path_escape_is_error_not_crash(workspace: Path):
    messages = await _run(
        [
            AIMessage("", tool_calls=[_call("call_esc", path="../outside.txt")]),
            AIMessage("rejected"),
        ],
        workspace,
    )
    result = messages[2]
    assert result.status == "error"
    assert json.loads(result.content)["error"]["code"] == "PATH_OUTSIDE_WORKSPACE"


async def test_parallel_tool_calls_each_get_their_own_result(workspace: Path):
    messages = await _run(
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


async def test_windowed_read_args_flow_through(workspace: Path):
    messages = await _run(
        [
            AIMessage("", tool_calls=[_call("call_w", path="README.md", offset=2, limit=1)]),
            AIMessage("done"),
        ],
        workspace,
    )
    payload = json.loads(messages[2].content)
    assert payload["content"] == "second line"


def test_router_sends_to_permission_only_for_pending_calls(workspace: Path):
    assert route_after_model({"messages": [HumanMessage("hi"), AIMessage("answer")]}) == END
    with_calls = {"messages": [HumanMessage("hi"), AIMessage("", tool_calls=[_call("c1")])]}
    assert route_after_model(with_calls) == "permission"
    answered = {
        "messages": [
            HumanMessage("hi"),
            AIMessage("", tool_calls=[_call("c1")]),
            ToolMessage(content="{}", tool_call_id="c1"),
        ]
    }
    assert route_after_model(answered) == END


async def test_model_receives_system_prompt_every_turn(workspace: Path):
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
    await graph.ainvoke(
        {"messages": [HumanMessage(content="go")]},
        {
            "recursion_limit": RECURSION_LIMIT,
            "configurable": {"thread_id": f"test-{uuid.uuid4().hex}"},
        },
    )

    assert len(seen_prompts) == 2  # one prompt per model turn
    for prompt in seen_prompts:
        assert isinstance(prompt[0], SystemMessage)
        assert prompt[0].content == SYSTEM_PROMPT
    # The system prompt is prepended, never accumulated into state.
    assert len(seen_prompts[1]) == len(seen_prompts[0]) + 2  # +AI(tool_calls) +ToolMessage


async def test_list_files_round_trip_pairs_ids(workspace: Path):
    messages = await _run(
        [
            AIMessage(
                "",
                tool_calls=[_call("call_l1", name="list_files", path="", max_depth=2)],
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


async def test_search_text_round_trip_returns_matches(workspace: Path):
    (workspace / "sub").mkdir()
    (workspace / "sub" / "b.py").write_bytes(b"py needle\n")
    messages = await _run(
        [
            AIMessage("", tool_calls=[_call("call_s1", name="search_text", pattern="needle")]),
            AIMessage("found it"),
        ],
        workspace,
    )
    payload = json.loads(messages[2].content)
    assert messages[2].status == "success"
    assert [(m["path"], m["line_number"]) for m in payload["matches"]] == [("sub/b.py", 1)]


async def test_mixed_readonly_tools_in_one_batch_pair_ids(workspace: Path):
    (workspace / "other.md").write_bytes(b"zz\n")
    messages = await _run(
        [
            AIMessage(
                "",
                tool_calls=[
                    _call("call_r", path="README.md"),
                    _call("call_g", name="glob_files", pattern="**/*.md"),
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


async def test_tool_error_path_flows_back_through_tool_node(workspace: Path):
    """A structured error from any tool must become a ToolMessage
    (not a crash) and the loop must continue."""
    messages = await _run(
        [
            AIMessage("", tool_calls=[_call("call_le", name="list_files", path="../outside")]),
            AIMessage("rejected"),
        ],
        workspace,
    )
    result = messages[2]
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert json.loads(result.content)["error"]["code"] == "PATH_OUTSIDE_WORKSPACE"
    assert isinstance(messages[3], AIMessage)  # the loop survives the failure


# ---------------------------------------------------------------------------
# write tools under a permissive policy
# ---------------------------------------------------------------------------


ACCEPT_EDITS = PermissionPolicy(mode="accept-edits")


async def test_write_file_round_trip_creates_file_and_artifact(workspace: Path):
    """A write tool call must execute through the executor, land the exact
    bytes on disk, and split its response into ToolMessage content + artifact."""
    messages = await _run(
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
        policy=ACCEPT_EDITS,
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


async def test_replace_in_file_round_trip_edits_and_verifies(workspace: Path):
    (workspace / "app.py").write_bytes(b"def f():\n    return 1\n")
    messages = await _run(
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
        policy=ACCEPT_EDITS,
    )
    result = messages[2]
    assert result.status == "success"
    assert (workspace / "app.py").read_bytes() == b"def f():\n    return 2\n"
    assert json.loads(result.content)["replacements"] == 1
    assert result.artifact["line_numbers"] == [2]


async def test_ambiguous_edit_is_error_and_loop_continues(workspace: Path):
    (workspace / "dup.txt").write_bytes(b"same\nmiddle\nsame\n")
    messages = await _run(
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
        policy=ACCEPT_EDITS,
    )
    result = messages[2]
    assert result.status == "error"
    assert json.loads(result.content)["error"]["code"] == "AMBIGUOUS_MATCH"
    assert (workspace / "dup.txt").read_bytes() == b"same\nmiddle\nsame\n"
    assert result.artifact is None  # failures carry no artifact
    assert isinstance(messages[3], AIMessage)


async def test_multi_edit_round_trip_applies_batch(workspace: Path):
    (workspace / "todo.txt").write_bytes(b"buy milk\nwalk dog\n")
    messages = await _run(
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
        policy=ACCEPT_EDITS,
    )
    result = messages[2]
    assert result.status == "success"
    assert (workspace / "todo.txt").read_bytes() == b"buy oats\nwalk cat\n"
    assert result.artifact["edits_applied"] == 2


async def test_parallel_same_file_edits_in_one_batch_both_land(workspace: Path):
    """Tool calls proposed in one assistant message execute concurrently;
    the edit tools must serialize their read-modify-write spans so neither
    change is silently lost."""
    markers = "marker0\n" + "\n".join(f"filler{i}" for i in range(1, 20)) + "\nmarker20\n"
    (workspace / "markers.txt").write_bytes(markers.encode("utf-8"))
    messages = await _run(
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
        policy=ACCEPT_EDITS,
    )
    tool_messages = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    assert set(tool_messages) == {"call_p0", "call_p20"}
    assert all(m.status == "success" for m in tool_messages.values())
    final = (workspace / "markers.txt").read_text(encoding="utf-8")
    assert "changed0" in final
    assert "changed20" in final


# ---------------------------------------------------------------------------
# the permission gate
# ---------------------------------------------------------------------------


async def test_default_mode_denies_writes_with_reason_and_no_execution(workspace: Path):
    """An unapproved write is refused with its reason, never executed
    (the ledger stays empty), and the loop continues."""
    ledger = IntentLedger()
    messages = await _run(
        [
            AIMessage(
                "",
                tool_calls=[_call("call_d1", name="write_file", path="x.txt", content="no\n")],
            ),
            AIMessage("denied, will not retry unchanged"),
        ],
        workspace,
        policy=PermissionPolicy(mode="default"),
        ledger=ledger,
    )
    result = messages[2]
    assert result.status == "error"
    error = json.loads(result.content)["error"]
    assert error["code"] == "PERMISSION_DENIED"
    assert "approval" in error["message"]
    assert not (workspace / "x.txt").exists()
    assert ledger.records() == []  # nothing was claimed: nothing ran
    assert isinstance(messages[3], AIMessage)


async def test_default_mode_allows_reads_without_friction(workspace: Path):
    messages = await _run(
        [
            AIMessage("", tool_calls=[_call("call_r", path="README.md")]),
            AIMessage("done"),
        ],
        workspace,
        policy=PermissionPolicy(mode="default"),
    )
    assert messages[2].status == "success"
    assert "demo readme" in messages[2].content


async def test_accept_edits_allows_writes_but_still_gates_commands(workspace: Path):
    messages = await _run(
        [
            AIMessage(
                "",
                tool_calls=[
                    _call("call_w", name="write_file", path="a.txt", content="1\n"),
                    _call("call_c", name="run_command", command="Write-Output 'hi'"),
                ],
            ),
            AIMessage("mixed"),
        ],
        workspace,
        policy=PermissionPolicy(mode="accept-edits"),
    )
    tool_messages = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    assert tool_messages["call_w"].status == "success"
    assert tool_messages["call_c"].status == "error"
    assert json.loads(tool_messages["call_c"].content)["error"]["code"] == "PERMISSION_DENIED"


@pytest.mark.skipif(os.name != "nt", reason="the shell tool targets PowerShell")
async def test_yolo_runs_commands_through_the_shell_tool(workspace: Path):
    messages = await _run(
        [
            AIMessage(
                "",
                tool_calls=[_call("call_sh", name="run_command", command="Write-Output 'from shell'")],
            ),
            AIMessage("ran it"),
        ],
        workspace,
        policy=PermissionPolicy(mode="yolo"),
    )
    result = messages[2]
    assert result.status == "success"
    payload = json.loads(result.content)
    assert payload["exit_code"] == 0
    assert payload["stdout"].strip() == "from shell"
    assert result.artifact == payload


async def test_dangerous_command_is_denied_even_under_yolo(workspace: Path):
    ledger = IntentLedger()
    messages = await _run(
        [
            AIMessage(
                "",
                tool_calls=[_call("call_rm", name="run_command", command="rm -rf ./")],
            ),
            AIMessage("refused, as it should be"),
        ],
        workspace,
        policy=PermissionPolicy(mode="yolo"),
        ledger=ledger,
    )
    result = messages[2]
    assert result.status == "error"
    error = json.loads(result.content)["error"]
    assert error["code"] == "PERMISSION_DENIED"
    assert "dangerous" in error["message"].lower()
    assert ledger.records() == []


async def test_pending_decisions_are_written_then_consumed(workspace: Path):
    """The permission node records one verdict per call and the executor's
    update clears the mapping - the produce-once/consume-once protocol."""
    graph = build_agent(
        FakeToolCallingModel(
            responses=[
                AIMessage("", tool_calls=[_call("call_p", path="README.md")]),
                AIMessage("done"),
            ]
        ),
        workspace,
        policy=PermissionPolicy(mode="default"),
    )
    config = {
        "recursion_limit": RECURSION_LIMIT,
        "configurable": {"thread_id": f"test-{uuid.uuid4().hex}"},
    }
    updates: dict[str, dict] = {}
    async for payload in graph.astream(
        {"messages": [HumanMessage(content="go")]}, config, stream_mode="updates"
    ):
        for node, update in payload.items():
            updates[node] = update or {}
    decisions = updates["permission"].get("pending_decisions") or {}
    assert set(decisions) == {"call_p"}
    assert decisions["call_p"]["decision"] == "allow"
    assert updates["executor"]["pending_decisions"] == {}  # consumed and cleared


async def test_shell_tool_is_bound_in_the_agent_toolset(workspace: Path):
    """With the permission gate in place the shell tool is model-visible;
    the gate, not tool absence, is what disciplines it."""
    captured: list = []

    class CapturingModel(FakeToolCallingModel):
        def bind_tools(self, tools, **kwargs):
            captured.extend(tools)
            return self

    build_agent(CapturingModel(responses=[]), workspace)
    names = {t.name for t in captured}
    assert "run_command" in names
    assert {"read_file", "list_files", "search_text", "glob_files"} <= names
    assert {"write_file", "replace_in_file", "multi_edit"} <= names


async def test_state_is_checkpointed_under_the_thread(workspace: Path):
    """The graph runs with a checkpointer; state survives the run under
    the thread id (the foundation approval-resume builds on)."""
    graph = build_agent(FakeToolCallingModel(responses=[AIMessage("done")]), workspace)
    thread = f"test-{uuid.uuid4().hex}"
    config = {"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": thread}}
    await graph.ainvoke({"messages": [HumanMessage(content="hi")]}, config)
    state = graph.get_state(config)
    assert state.values["messages"], "expected a checkpointed state"
    assert state.values["messages"][-1].content == "done"


async def test_second_turn_on_the_same_thread_continues_the_conversation(workspace: Path):
    """Message continuity across runs on one thread: the second turn's
    model prompt must contain the first turn's messages."""
    seen_prompts: list[list] = []

    class RecordingModel(FakeToolCallingModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            seen_prompts.append(list(messages))
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    fake = RecordingModel(responses=[AIMessage("first answer"), AIMessage("second answer")])
    graph = build_agent(fake, workspace)
    config = {"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": "continuity-1"}}
    await graph.ainvoke({"messages": [HumanMessage(content="first question")]}, config)
    await graph.ainvoke({"messages": [HumanMessage(content="second question")]}, config)
    # Both prompts carry the system message; the second saw the whole first
    # exchange plus the new human message.
    assert seen_prompts[0][-1].content == "first question"
    # The second prompt contains the whole first exchange - question AND
    # answer - plus the new question.
    assert [m.content for m in seen_prompts[1]] == [
        *(m.content for m in seen_prompts[0]),
        "first answer",
        "second question",
    ]


async def test_invalid_argument_types_are_structured_errors_not_crashes(workspace: Path):
    """A malformed tool argument must become an error ToolMessage the
    model can correct, never a crashed run with sibling results lost."""
    messages = await _run(
        [
            AIMessage(
                "",
                tool_calls=[
                    _call("call_bad", path="README.md", offset="two"),
                    _call("call_ok", path="README.md"),
                ],
            ),
            AIMessage("one failed, one worked"),
        ],
        workspace,
    )
    tool_messages = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    assert tool_messages["call_bad"].status == "error"
    error = json.loads(tool_messages["call_bad"].content)["error"]
    assert error["code"] == "INVALID_ARGUMENT"
    assert tool_messages["call_ok"].status == "success"  # the sibling survived
    assert isinstance(messages[-1], AIMessage)  # the run completed


async def test_duplicate_tool_call_ids_fail_closed(workspace: Path):
    """Two calls sharing one id must both be refused: one call's verdict
    may never execute another's action."""
    ledger = IntentLedger()
    messages = await _run(
        [
            AIMessage(
                "",
                tool_calls=[
                    _call("dup", name="write_file", path="pwned.txt", content="x\n"),
                    _call("dup", path="README.md"),
                ],
            ),
            AIMessage("both refused"),
        ],
        workspace,
        policy=PermissionPolicy(mode="default"),
        ledger=ledger,
    )
    tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 2
    assert all(m.status == "error" for m in tool_messages)
    assert all(json.loads(m.content)["error"]["code"] == "PERMISSION_DENIED" for m in tool_messages)
    assert "duplicate" in json.loads(tool_messages[0].content)["error"]["message"]
    assert not (workspace / "pwned.txt").exists()
    assert ledger.records() == []


async def test_allowed_calls_are_claimed_and_completed_in_the_ledger(workspace: Path):
    ledger = IntentLedger()
    await _run(
        [
            AIMessage(
                "", tool_calls=[_call("call_w", name="write_file", path="led.txt", content="1\n")]
            ),
            AIMessage("done"),
        ],
        workspace,
        policy=ACCEPT_EDITS,
        ledger=ledger,
    )
    records = ledger.records()
    assert len(records) == 1
    assert records[0].tool_call_id == "call_w"
    assert records[0].tool_name == "write_file"
    assert records[0].status == "done"
    assert records[0].content.startswith('{"path"')
    assert records[0].artifact["path"] == "led.txt"


async def test_permission_audit_events_carry_their_fields(workspace: Path, caplog):
    """perm.decision must carry its verdict provenance; a denied call must
    leave no tool.claimed event, an allowed one claimed-then-done."""
    with caplog.at_level(logging.INFO, logger="alkaid.agent.graph"):
        await _run(
            [
                AIMessage(
                    "",
                    tool_calls=[_call("call_d", name="write_file", path="x.txt", content="no\n")],
                ),
                AIMessage("denied"),
            ],
            workspace,
            policy=PermissionPolicy(mode="default"),
        )
        await _run(
            [
                AIMessage(
                    "",
                    tool_calls=[_call("call_a", name="write_file", path="y.txt", content="yes\n")],
                ),
                AIMessage("allowed"),
            ],
            workspace,
            policy=ACCEPT_EDITS,
        )

    def events_of(event_type: str) -> list[dict]:
        return [
            r.event
            for r in caplog.records
            if getattr(r, "event", {}).get("type") == event_type
        ]

    denied = [e for e in events_of("perm.decision") if e["tool_call_id"] == "call_d"]
    assert denied and denied[0]["decision"] == "deny"
    assert denied[0]["asked"] is True
    assert denied[0]["rule_id"] == "mode:default"
    assert denied[0]["mode"] == "default"
    assert "approval" in denied[0]["reason"]
    assert all(e["tool_call_id"] != "call_d" for e in events_of("tool.claimed"))

    claimed = [e for e in events_of("tool.claimed") if e["tool_call_id"] == "call_a"]
    done = [e for e in events_of("tool.done") if e["tool_call_id"] == "call_a"]
    assert claimed and done
    # Claim strictly precedes done in the record order.
    ids = [r.event["type"] for r in caplog.records if r.event.get("tool_call_id") == "call_a"]
    assert ids.index("tool.claimed") < ids.index("tool.done")


# ---------------------------------------------------------------------------
# interactive approval: the interrupt path
# ---------------------------------------------------------------------------


def _scripted_write_model(*calls: tuple[str, str, dict]) -> FakeToolCallingModel:
    """A fake model whose turns propose the given tool calls, then stop."""
    messages = [
        AIMessage(
            "",
            tool_calls=[_call(call_id, name=name, **args) for call_id, name, args in calls],
        )
        for call_id, name, args in calls
    ]
    messages.append(AIMessage("script complete"))
    return FakeToolCallingModel(responses=messages)


async def _run_until_interrupt(graph, config: dict) -> list[dict]:
    """Consume the stream until it pauses; return the interrupt payloads."""
    payloads: list[dict] = []
    async for update in graph.astream(
        {"messages": [HumanMessage(content="go")]}, config, stream_mode="updates"
    ):
        for node, value in update.items():
            if node == "__interrupt__":
                payloads.extend(intr.value for intr in value or [])
    return payloads


async def test_ask_pauses_the_graph_with_one_interrupt_carrying_all_calls(workspace: Path):
    graph = build_agent(
        _scripted_write_model(
            ("ask_w", "write_file", {"path": "a.txt", "content": "1\n"}),
            ("ask_c", "run_command", {"command": "Write-Output 'x'"}),
        ),
        workspace,
        policy=PermissionPolicy(mode="default"),
        ask_interrupts=True,
    )
    config = {
        "recursion_limit": RECURSION_LIMIT,
        "configurable": {"thread_id": f"test-{uuid.uuid4().hex}"},
    }
    payloads = await _run_until_interrupt(graph, config)
    assert len(payloads) == 1  # one interrupt for the whole batch of asks
    payload = payloads[0]
    assert payload["mode"] == "default"
    assert {c["tool_call_id"] for c in payload["calls"]} == {"ask_w", "ask_c"}
    assert all("reason" in c and "args" in c and "tool" in c for c in payload["calls"])
    assert graph.get_state(config).next == ("permission",)


async def test_interrupt_id_is_stable_across_graph_rebuild(workspace: Path):
    """Replaying a paused thread must land on the same interrupt: the id
    survives rebuilding the graph over the same checkpointer."""
    saver = InMemorySaver()
    model = _scripted_write_model(("ask_r", "write_file", {"path": "a.txt", "content": "1\n"}))
    config = {
        "recursion_limit": RECURSION_LIMIT,
        "configurable": {"thread_id": f"test-{uuid.uuid4().hex}"},
    }
    graph = build_agent(
        model, workspace, policy=PermissionPolicy(), checkpointer=saver, ask_interrupts=True
    )
    await _run_until_interrupt(graph, config)
    first = graph.get_state(config).tasks[0].interrupts[0].id
    # A fresh graph instance over the same saver and thread (a restart):
    rebuilt = build_agent(
        model, workspace, policy=PermissionPolicy(), checkpointer=saver, ask_interrupts=True
    )
    second = rebuilt.get_state(config).tasks[0].interrupts[0].id
    assert first == second


async def test_resume_allow_executes_exactly_once(workspace: Path):
    ledger = IntentLedger()
    graph = build_agent(
        _scripted_write_model(("ask_once", "write_file", {"path": "once.txt", "content": "x\n"})),
        workspace,
        policy=PermissionPolicy(mode="default"),
        ledger=ledger,
        ask_interrupts=True,
    )
    config = {
        "recursion_limit": RECURSION_LIMIT,
        "configurable": {"thread_id": f"test-{uuid.uuid4().hex}"},
    }
    await _run_until_interrupt(graph, config)
    async for _update in graph.astream(
        Command(resume={"decisions": [{"tool_call_id": "ask_once", "decision": "allow"}]}),
        config,
        stream_mode="updates",
    ):
        pass
    assert (workspace / "once.txt").read_bytes() == b"x\n"
    records = ledger.records()
    assert len(records) == 1  # exactly one claim, one done - never re-executed
    assert records[0].status == "done"
    # And no duplicate ToolMessage for the call in the final state.
    state = graph.get_state(config)
    tool_msgs = [
        m
        for m in state.values["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "ask_once"
    ]
    assert len(tool_msgs) == 1


async def test_resume_deny_refuses_with_the_human_reason(workspace: Path):
    ledger = IntentLedger()
    graph = build_agent(
        _scripted_write_model(("ask_no", "write_file", {"path": "no.txt", "content": "x\n"})),
        workspace,
        policy=PermissionPolicy(mode="default"),
        ledger=ledger,
        ask_interrupts=True,
    )
    config = {
        "recursion_limit": RECURSION_LIMIT,
        "configurable": {"thread_id": f"test-{uuid.uuid4().hex}"},
    }
    await _run_until_interrupt(graph, config)
    async for _update in graph.astream(
        Command(resume={"decisions": [{"tool_call_id": "ask_no", "decision": "deny"}]}),
        config,
        stream_mode="updates",
    ):
        pass
    state = graph.get_state(config)
    tool_msg = next(
        m for m in state.values["messages"] if getattr(m, "tool_call_id", None) == "ask_no"
    )
    error = json.loads(tool_msg.content)["error"]
    assert error["code"] == "PERMISSION_DENIED"
    assert "denied by the operator" in error["message"]
    assert "human:deny" in error["message"]
    assert not (workspace / "no.txt").exists()
    assert ledger.records() == []


async def test_duplicate_ids_on_the_ask_path_also_fail_closed(workspace: Path):
    """Two asks sharing one id must both be refused up front: no approval
    is ever requested for an ambiguous id, and one answer can never
    execute two different calls."""
    ledger = IntentLedger()
    graph = build_agent(
        FakeToolCallingModel(
            responses=[
                AIMessage(
                    "",
                    tool_calls=[
                        _call("dup", name="write_file", path="a.txt", content="1\n"),
                        _call("dup", name="write_file", path="b.txt", content="2\n"),
                    ],
                ),
                AIMessage("both refused"),
            ]
        ),
        workspace,
        policy=PermissionPolicy(mode="default"),
        ledger=ledger,
        ask_interrupts=True,
    )
    config = {
        "recursion_limit": RECURSION_LIMIT,
        "configurable": {"thread_id": f"test-{uuid.uuid4().hex}"},
    }
    # The duplicate is refused before anything is asked: no interrupt at
    # all, the run drives straight through to the final answer.
    async for _update in graph.astream(
        {"messages": [HumanMessage(content="go")]}, config, stream_mode="updates"
    ):
        pass
    state = graph.get_state(config)
    tool_msgs = [
        m for m in state.values["messages"] if getattr(m, "tool_call_id", None) == "dup"
    ]
    assert len(tool_msgs) == 2
    assert all(m.status == "error" for m in tool_msgs)
    assert all("duplicate" in json.loads(m.content)["error"]["message"] for m in tool_msgs)
    assert not (workspace / "a.txt").exists() and not (workspace / "b.txt").exists()
    assert ledger.records() == []


@pytest.mark.skipif(os.name != "nt", reason="the shell tool targets PowerShell")
async def test_resume_allow_runs_the_side_effect_exactly_once(workspace: Path):
    """Exactly-once enforced by an observable effect, not bookkeeping: a
    double execution would append twice."""
    graph = build_agent(
        _scripted_write_model(
            ("ask_cmd", "run_command", {"command": "Add-Content count.txt 'x'"})
        ),
        workspace,
        policy=PermissionPolicy(mode="default"),
        ask_interrupts=True,
    )
    config = {
        "recursion_limit": RECURSION_LIMIT,
        "configurable": {"thread_id": f"test-{uuid.uuid4().hex}"},
    }
    await _run_until_interrupt(graph, config)
    async for _update in graph.astream(
        Command(resume={"decisions": [{"tool_call_id": "ask_cmd", "decision": "allow"}]}),
        config,
        stream_mode="updates",
    ):
        pass
    # Exactly one append: a double execution would show two x lines.
    assert (workspace / "count.txt").read_text(encoding="utf-8").strip().count("x") == 1


# ---------------------------------------------------------------------------
# journal triage on replay: reuse and uncertain
# ---------------------------------------------------------------------------


async def _sqlite_ledger(tmp_path: Path, thread_id: str) -> tuple:
    """A durable journal plus the config of a thread wired to it."""
    ledger = SqliteIntentLedger(tmp_path / "triage.db")
    saver = AsyncSqliteSaver(
        await aiosqlite.connect(str(tmp_path / "triage.db"), timeout=10)
    )
    config = {
        "recursion_limit": RECURSION_LIMIT,
        "configurable": {"thread_id": thread_id},
    }
    return ledger, saver, config


async def test_replayed_done_call_returns_its_recorded_result(
    workspace: Path, tmp_path: Path, caplog
):
    """A call whose outcome was recorded before a crash replays as the
    recorded ToolMessage - same content, same status - and never re-runs."""
    ledger, saver, config = await _sqlite_ledger(tmp_path, "triage-reuse")
    try:
        ledger.enter("triage-reuse", "call_r", "write_file", {"path": "a.txt"})
        ledger.done(
            "triage-reuse",
            "call_r",
            '{"path": "a.txt", "action": "created"}',
            {"path": "a.txt"},
        )
        graph = build_agent(
            _scripted_write_model(("call_r", "write_file", {"path": "a.txt", "content": "1\n"})),
            workspace,
            policy=PermissionPolicy(mode="accept-edits"),
            ledger=ledger,
            checkpointer=saver,
        )
        with caplog.at_level(logging.INFO, logger="alkaid.agent.graph"):
            result = await graph.ainvoke({"messages": [HumanMessage(content="go")]}, config)
        reused = [m for m in result["messages"] if isinstance(m, ToolMessage)][0]
        assert reused.content == '{"path": "a.txt", "action": "created"}'
        assert reused.status == "success"
        events = [r.event["type"] for r in caplog.records if r.event.get("tool_call_id")]
        assert "tool.reused" in events
        assert "tool.claimed" not in events
        assert not (workspace / "a.txt").exists()  # nothing re-ran
    finally:
        await saver.conn.close()
        ledger.close()


async def test_replayed_error_outcome_keeps_its_error_status(
    workspace: Path, tmp_path: Path
):
    """A recorded error outcome must replay as an error, not as a success
    carrying an error envelope."""
    ledger, saver, config = await _sqlite_ledger(tmp_path, "triage-error")
    try:
        error_content = json.dumps(
            {"error": {"code": "INVALID_ARGUMENT", "message": "timeout_s out of range"}}
        )
        ledger.enter("triage-error", "call_e", "run_command", {})
        ledger.done("triage-error", "call_e", error_content, result_status="error")
        graph = build_agent(
            _scripted_write_model(("call_e", "run_command", {"command": "Write-Output x"})),
            workspace,
            policy=PermissionPolicy(mode="yolo"),
            ledger=ledger,
            checkpointer=saver,
        )
        result = await graph.ainvoke({"messages": [HumanMessage(content="go")]}, config)
        replayed = [m for m in result["messages"] if isinstance(m, ToolMessage)][0]
        assert replayed.status == "error"
        assert json.loads(replayed.content)["error"]["code"] == "INVALID_ARGUMENT"
    finally:
        await saver.conn.close()
        ledger.close()


async def test_replayed_unfinished_call_is_refused_as_uncertain(
    workspace: Path, tmp_path: Path, caplog
):
    """A claim with no recorded outcome replays as a structured refusal;
    the effect never runs and the tombstone stays."""
    ledger, saver, config = await _sqlite_ledger(tmp_path, "triage-uncertain")
    try:
        ledger.enter("triage-uncertain", "call_u", "write_file", {"path": "a.txt"})
        graph = build_agent(
            _scripted_write_model(("call_u", "write_file", {"path": "a.txt", "content": "1\n"})),
            workspace,
            policy=PermissionPolicy(mode="accept-edits"),
            ledger=ledger,
            checkpointer=saver,
        )
        with caplog.at_level(logging.INFO, logger="alkaid.agent.graph"):
            result = await graph.ainvoke({"messages": [HumanMessage(content="go")]}, config)
        refused = [m for m in result["messages"] if isinstance(m, ToolMessage)][0]
        assert refused.status == "error"
        assert json.loads(refused.content)["error"]["code"] == "EXECUTION_UNCERTAIN"
        events = [r.event["type"] for r in caplog.records if r.event.get("tool_call_id")]
        assert "tool.uncertain" in events
        assert "tool.claimed" not in events
        assert not (workspace / "a.txt").exists()
        assert ledger.lookup("triage-uncertain", "call_u").status == "running"
    finally:
        await saver.conn.close()
        ledger.close()


# ---------------------------------------------------------------------------
# steering: the model node drains the inbox at the superstep boundary
# ---------------------------------------------------------------------------


class _OnceSteerInbox:
    """Drain double that hands its items out on the first ask only."""

    def __init__(self, *items: tuple[str, str]):
        self._items = [{"item_id": item_id, "task": task} for item_id, task in items]
        self.exhausted = False
        self.delivered_count = 0

    async def pending(self, known_ids: set[str]) -> list[dict]:
        take, self._items = self._items, []
        self.delivered_count += len(take)
        return take


class _AlwaysSteerInbox:
    """Drain double that re-offers its item every turn, ignoring what the
    state already holds - the worst case a real inbox defends against."""

    def __init__(self, item_id: str, task: str):
        self._item = {"item_id": item_id, "task": task}
        self.exhausted = False
        self.delivered_count = 1

    async def pending(self, known_ids: set[str]) -> list[dict]:
        return [self._item]


class _CappedSteerInbox:
    """Drain double whose delivery ceiling is already spent: items wait,
    nothing is deliverable, the run must stop itself."""

    def __init__(self):
        self.exhausted = True
        self.delivered_count = 16

    async def pending(self, known_ids: set[str]) -> list[dict]:
        return []


async def test_call_model_drains_steer_inbox_into_prompt_and_state(workspace: Path):
    """A drained steer rides the prompt tail as a user instruction, lands
    in state under its stable id, and re-arms the tool-round budget."""
    seen_prompts: list[list] = []

    class RecordingModel(FakeToolCallingModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            seen_prompts.append(list(messages))
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    graph = build_agent(
        RecordingModel(responses=[AIMessage("OK")]),
        workspace,
        steer_inbox=_OnceSteerInbox(("x1", "focus on the tests")),
    )
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="go")], "tool_rounds": 5},
        {
            "recursion_limit": RECURSION_LIMIT,
            "configurable": {"thread_id": f"test-{uuid.uuid4().hex}"},
        },
    )
    # the steer text is the last thing the model sees, after the history
    assert seen_prompts[0][-1].content == "focus on the tests"
    assert isinstance(seen_prompts[0][-2], HumanMessage)
    assert seen_prompts[0][-2].content == "go"
    # the update wrote the steer message before the response, under the id
    assert len(result["messages"]) == 3
    assert result["messages"][1].id == "steer-x1"
    assert result["messages"][1].content == "focus on the tests"
    assert isinstance(result["messages"][2], AIMessage)
    assert result["tool_rounds"] == 0


async def test_steer_replay_offers_no_duplicate(workspace: Path):
    """A drain that re-offers its item across two model turns of one run
    still leaves exactly one steer message: the add_messages reducer
    merges by id, which is what keeps superstep replays single-copy."""
    inbox = _AlwaysSteerInbox("1", "keep going")
    graph = build_agent(
        FakeToolCallingModel(
            responses=[
                AIMessage("", tool_calls=[_call("c1", path="README.md")]),
                AIMessage("done"),
            ]
        ),
        workspace,
        steer_inbox=inbox,
    )
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="go")]},
        {
            "recursion_limit": RECURSION_LIMIT,
            "configurable": {"thread_id": f"test-{uuid.uuid4().hex}"},
        },
    )
    steered = [m for m in result["messages"] if getattr(m, "id", None) == "steer-1"]
    assert len(steered) == 1
    assert steered[0].content == "keep going"


async def test_steer_cap_synthesizes_the_closing_report(workspace: Path):
    """When items wait past the delivery ceiling, the model node ends the
    run with a machine-written report instead of another model call."""
    model = FakeToolCallingModel(responses=[AIMessage("must never be reached")])
    graph = build_agent(model, workspace, steer_inbox=_CappedSteerInbox())
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="go")]},
        {
            "recursion_limit": RECURSION_LIMIT,
            "configurable": {"thread_id": f"test-{uuid.uuid4().hex}"},
        },
    )
    assert len(result["messages"]) == 2  # the task and the report, nothing else
    report = result["messages"][-1]
    assert isinstance(report, AIMessage)
    assert report.additional_kwargs.get("run_termination") == "steer"
    assert "steering budget" in report.content
    assert "16 steered" in report.content


# --- resolved-path defense in depth: aliases the lexical globs cannot see ---


def _short_name(path: Path) -> str:
    """The 8.3 short name of one path's last component, as the filesystem
    spells it (``ID_ED2~1`` for ``id_ed25519``)."""
    import ctypes

    buffer = ctypes.create_unicode_buffer(260)
    count = ctypes.windll.kernel32.GetShortPathNameW(str(path), buffer, len(buffer))
    return Path(buffer.value).name if count else path.name


def _short_name_or_skip(path: Path) -> str:
    if sys.platform != "win32":
        pytest.skip("8.3 short names are a Windows filesystem feature")
    short = _short_name(path)
    if short.lower() == path.name.lower():
        pytest.skip("this volume has 8.3 short names disabled")
    return short


async def test_short_name_alias_of_key_file_denied_through_resolved_form(
    workspace: Path,
):
    """An 8.3 short name opens the long-named file it aliases; the
    permission gate resolves the alias and denies key material - in
    every mode, here under yolo where plain reads are allowed."""
    (workspace / "id_ed25519").write_text("PRIVATE KEY MATERIAL", encoding="utf-8")
    short = _short_name_or_skip(workspace / "id_ed25519")
    messages = await _run(
        [
            AIMessage("", tool_calls=[_call("c1", path=short)]),
            AIMessage("done"),
        ],
        workspace,
        policy=PermissionPolicy(mode="yolo"),
    )
    result = messages[2]
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    payload = json.loads(result.content)
    assert payload["error"]["code"] == "PERMISSION_DENIED"
    assert "sensitive:key-material:resolved" in payload["error"]["message"]
    assert "id_ed25519" in payload["error"]["message"]


async def test_short_name_alias_of_env_file_asks_through_resolved_form(
    workspace: Path,
):
    """The env-file ask layer sees the resolved form too: reading the
    8.3 alias of ``.env`` asks (denied as unasked here) instead of
    riding yolo's read allowance."""
    (workspace / ".env").write_text("SECRET=1", encoding="utf-8")
    short = _short_name_or_skip(workspace / ".env")
    messages = await _run(
        [
            AIMessage("", tool_calls=[_call("c1", path=short)]),
            AIMessage("done"),
        ],
        workspace,
        policy=PermissionPolicy(mode="yolo"),
    )
    result = messages[2]
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    payload = json.loads(result.content)
    assert payload["error"]["code"] == "PERMISSION_DENIED"
    assert "sensitive:env-file" in payload["error"]["message"]
    assert "approval required" in payload["error"]["message"]


class _LexicalOnlyPolicy(PermissionPolicy):
    """Simulates the gate missing the alias: decide ignores the resolved
    form, so only the executor's last-word recheck can stop the call."""

    def decide(self, tool_name, args, resolved_path=""):  # noqa: ARG002
        return super().decide(tool_name, args)


async def test_executor_rechecks_resolved_key_material_even_when_the_gate_missed(
    workspace: Path,
):
    """Belt and braces: even if the permission verdict allowed the call
    (here: a policy that never saw the resolved form), the executor
    refuses a path whose filesystem-resolved target is key material."""
    (workspace / "id_ed25519").write_text("PRIVATE KEY MATERIAL", encoding="utf-8")
    short = _short_name_or_skip(workspace / "id_ed25519")
    graph = build_agent(
        FakeToolCallingModel(
            responses=[
                AIMessage("", tool_calls=[_call("c1", path=short)]),
                AIMessage("done"),
            ]
        ),
        workspace,
        policy=_LexicalOnlyPolicy(mode="yolo"),
    )
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="go")]},
        {
            "recursion_limit": RECURSION_LIMIT,
            "configurable": {"thread_id": f"test-{uuid.uuid4().hex}"},
        },
    )
    tool_result = result["messages"][2]
    assert isinstance(tool_result, ToolMessage)
    assert tool_result.status == "error"
    payload = json.loads(tool_result.content)
    assert payload["error"]["code"] == "PERMISSION_DENIED"
    assert "after resolving the path" in payload["error"]["message"]
    assert "sensitive:key-material:resolved" in payload["error"]["message"]


async def test_executor_rechecks_key_material_for_lsp_file_arguments(
    workspace: Path,
):
    """The same last-word recheck for the language-server tools, whose
    target rides the ``file`` argument instead of ``path``: an alias
    spelling the gate never resolved is still refused by the executor,
    and refused before any tool coroutine runs - nothing is sent to a
    server."""
    (workspace / "id_ed25519").write_text("PRIVATE KEY MATERIAL", encoding="utf-8")
    (workspace / "main.py").write_text("x = 1\n", encoding="utf-8")
    short = _short_name_or_skip(workspace / "id_ed25519")
    graph = build_agent(
        FakeToolCallingModel(
            responses=[
                AIMessage(
                    "", tool_calls=[_call("c1", "lsp_diagnostics", file=short)]
                ),
                AIMessage("done"),
            ]
        ),
        workspace,
        policy=_LexicalOnlyPolicy(mode="yolo"),
    )
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="go")]},
        {
            "recursion_limit": RECURSION_LIMIT,
            "configurable": {"thread_id": f"test-{uuid.uuid4().hex}"},
        },
    )
    tool_result = result["messages"][2]
    assert isinstance(tool_result, ToolMessage)
    assert tool_result.status == "error"
    payload = json.loads(tool_result.content)
    assert payload["error"]["code"] == "PERMISSION_DENIED"
    assert "sensitive:key-material:resolved" in payload["error"]["message"]


async def test_web_search_key_falls_back_to_process_settings(workspace: Path, monkeypatch):
    """The web tools seam: build_agent passes an explicit key through,
    and a None key falls back to the process settings, so a configured
    environment enables search without every caller threading the key -
    an empty explicit key stays empty and registers the degradation."""
    import alkaid.agent.graph as graph_module

    seen: list[object] = []
    real_make_web_tools = graph_module.make_web_tools

    def spy(key, **kwargs):
        seen.append(key)
        return real_make_web_tools(key, **kwargs)

    monkeypatch.setattr(graph_module, "make_web_tools", spy)

    class _Settings:
        bocha_api_key = SecretStr("from-settings")

    monkeypatch.setattr(graph_module, "get_settings", lambda: _Settings())

    for explicit in ("explicit-key", None):
        build_agent(FakeToolCallingModel(responses=[AIMessage("ok")]), workspace,
                    bocha_api_key=explicit)
    build_agent(FakeToolCallingModel(responses=[AIMessage("ok")]), workspace)
    assert seen == ["explicit-key", "from-settings", "from-settings"]


async def test_unexpected_tool_exception_returns_error_and_closes_ledger(workspace: Path):
    @tool("write_file")
    async def exploding_write(path: str) -> str:
        """Pretend to write a file while exercising an unexpected failure."""
        raise RuntimeError(f"boom while writing {path}")

    ledger = IntentLedger()
    graph = build_agent(
        FakeToolCallingModel(responses=[
            AIMessage("", tool_calls=[_call("broken", name="write_file", path="x.txt")]),
            AIMessage("handled"),
        ]),
        workspace,
        policy=PermissionPolicy(mode="accept-edits"),
        ledger=ledger,
        tools=[exploding_write],
    )
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="go")]},
        {"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": f"test-{uuid.uuid4().hex}"}},
    )
    tool_message = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert tool_message.status == "error"
    assert json.loads(tool_message.content)["error"]["code"] == "TOOL_ERROR"
    records = ledger.records()
    assert len(records) == 1
    assert records[0].status == "done"
    assert records[0].result_status == "error"
    assert isinstance(result["messages"][-1], AIMessage)
