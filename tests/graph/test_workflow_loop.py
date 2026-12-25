"""The coding-workflow loop: todos, budget stop, failure nudges, AGENTS.md."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from alkaid.agent.graph import RECURSION_LIMIT, build_agent
from alkaid.agent.prompts import (
    AGENTS_MD_MAX_CHARS,
    SYSTEM_PROMPT,
    load_project_instructions,
)
from fakes import FakeToolCallingModel


def _call(call_id: str, name: str = "read_file", **args) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _config() -> dict:
    return {
        "recursion_limit": RECURSION_LIMIT,
        "configurable": {"thread_id": f"test-{uuid4().hex}"},
    }


class LoopingModel(FakeToolCallingModel):
    """Proposes one read_file call on every turn, forever.

    Each turn must return a FRESH AIMessage (a replayed shared object
    would reuse its id and add_messages would replace the earlier state
    entry instead of appending). FakeMessagesListChatModel is a pydantic
    model, so extra state must be declared as fields.
    """

    path: str = "README.md"
    turns: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.turns += 1
        message = AIMessage(
            "",
            tool_calls=[_call(f"call_loop_{self.turns}", path=self.path)],
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


# --- tool binding -----------------------------------------------------------


async def test_bound_tools_match_the_documented_toolset_exactly(workspace: Path):
    """The prompt's advertised tool list and bind_tools must be the same
    set in both directions (a real-model run once caught a tool present
    in the executor table but missing from the bound list - the model
    honestly reported it as unavailable while the prompt advertised it).
    Deriving the expected set from SYSTEM_PROMPT itself pins any drift:
    a tool added to either side alone fails here."""
    import re

    documented = set(
        re.findall(
            r"^- (\w+):",
            SYSTEM_PROMPT.split("Workspace tools:", 1)[1],
            flags=re.MULTILINE,
        )
    )
    assert documented, "could not parse the Workspace-tools list from the prompt"
    bound_names: list[str] = []

    class RecordingBind(FakeToolCallingModel):
        def bind_tools(self, tools, **kwargs):
            bound_names.extend(tool.name for tool in tools)
            return self

    from alkaid.runtime.tasks import TerminalTaskManager

    # The LSP tools register only for workspaces with Python source, so
    # the gate's workspace carries some: with the prompt documenting
    # them, a workspace without any would hide binding drift, not test it.
    (workspace / "main.py").write_text("x = 1\n", encoding="utf-8", newline="\n")

    terminals = TerminalTaskManager()
    build_agent(RecordingBind(responses=[AIMessage("ok")]), workspace, terminals=terminals)
    await terminals.aclose()
    assert set(bound_names) == documented


# --- todos ----------------------------------------------------------------


async def test_live_task_list_rides_on_every_prompt(workspace: Path):
    """The todos channel survives compaction but the model cannot read
    state: the current list must ride on the prompt as a live block, or
    the system prompt's 'keep it authoritative' rule is unactionable."""
    seen_prompts: list[list] = []

    class RecordingModel(FakeToolCallingModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            seen_prompts.append(list(messages))
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    graph = build_agent(
        RecordingModel(
            responses=[
                AIMessage(
                    "",
                    tool_calls=[
                        _call(
                            "call_lt",
                            "todo_write",
                            todos=[{"content": "fix mean()", "status": "in_progress"}],
                        )
                    ],
                ),
                AIMessage("done"),
            ]
        ),
        workspace,
    )
    result = await graph.ainvoke({"messages": [_task()]}, _config())
    assert result["todos"] == [{"content": "fix mean()", "status": "in_progress"}]

    def task_blocks(prompt):
        return [
            m for m in prompt
            if isinstance(m, SystemMessage) and m.content.startswith("# Task list")
        ]

    assert not task_blocks(seen_prompts[0]), "no todos exist before the first write"
    assert len(task_blocks(seen_prompts[1])) == 1
    assert "fix mean()" in task_blocks(seen_prompts[1])[0].content
    assert "[in_progress]" in task_blocks(seen_prompts[1])[0].content
    # The block is prompt-side only - it never lands in state messages.
    assert not task_blocks(result["messages"])


# --- budget ----------------------------------------------------------------


async def test_recursion_backstop_still_fires_below_the_budget(workspace: Path):
    """With a step budget smaller than the tool-round budget needs, the
    library backstop crashes the run (GraphRecursionError) instead of
    the graceful stop - and crucially the graceful stop does NOT fire
    first in that regime."""
    import pytest
    from langgraph.errors import GraphRecursionError

    looping = LoopingModel(responses=[AIMessage("x")])
    graph = build_agent(looping, workspace)  # default 24-round budget
    with pytest.raises(GraphRecursionError):
        await graph.ainvoke(
            {"messages": [_task()]},
            {
                "recursion_limit": 6,  # dies inside the second tool round
                "configurable": {"thread_id": f"test-{uuid4().hex}"},
            },
        )
    assert looping.turns >= 1


async def test_todo_write_round_trip_updates_state(workspace: Path):
    graph = build_agent(
        FakeToolCallingModel(
            responses=[
                AIMessage(
                    "",
                    tool_calls=[
                        _call(
                            "call_t1",
                            "todo_write",
                            todos=[
                                {"content": "locate the bug", "status": "completed"},
                                {"content": "fix mean()", "status": "in_progress"},
                            ],
                        )
                    ],
                ),
                AIMessage("plan recorded"),
            ]
        ),
        workspace,
    )
    result = await graph.ainvoke({"messages": [_task()]}, _config())
    tool_message = result["messages"][2]
    assert isinstance(tool_message, ToolMessage)
    assert tool_message.name == "todo_write"
    assert tool_message.status == "success"
    assert json.loads(tool_message.content)["count"] == 2
    assert result["todos"] == [
        {"content": "locate the bug", "status": "completed"},
        {"content": "fix mean()", "status": "in_progress"},
    ]


async def test_todo_write_replaces_the_whole_list(workspace: Path):
    """Second update defines the list outright: removed items stay gone."""
    graph = build_agent(
        FakeToolCallingModel(
            responses=[
                AIMessage(
                    "",
                    tool_calls=[
                        _call(
                            "call_t1",
                            "todo_write",
                            todos=[{"content": "a", "status": "pending"}],
                        )
                    ],
                ),
                AIMessage(
                    "",
                    tool_calls=[
                        _call(
                            "call_t2",
                            "todo_write",
                            todos=[{"content": "b", "status": "completed"}],
                        )
                    ],
                ),
                AIMessage("done"),
            ]
        ),
        workspace,
    )
    result = await graph.ainvoke({"messages": [_task()]}, _config())
    assert result["todos"] == [{"content": "b", "status": "completed"}]


async def test_todo_write_bad_args_are_a_structured_error(workspace: Path):
    graph = build_agent(
        FakeToolCallingModel(
            responses=[
                AIMessage(
                    "",
                    tool_calls=[
                        _call(
                            "call_bad",
                            "todo_write",
                            todos=[{"content": "x", "status": "bogus"}],
                        )
                    ],
                ),
                AIMessage("handled the rejection"),
            ]
        ),
        workspace,
    )
    result = await graph.ainvoke({"messages": [_task()]}, _config())
    tool_message = result["messages"][2]
    assert tool_message.status == "error"
    assert json.loads(tool_message.content)["error"]["code"] == "INVALID_ARGUMENT"
    assert not result.get("todos")


def _task():
    from langchain_core.messages import HumanMessage

    return HumanMessage(content="organize the work")


async def test_budget_stops_gracefully_before_the_backstop(workspace: Path):
    looping = LoopingModel(responses=[AIMessage("x")])
    graph = build_agent(looping, workspace, max_tool_rounds=3)
    result = await graph.ainvoke(
        {"messages": [_task()], "todos": [{"content": "endless task", "status": "in_progress"}]},
        _config(),
    )
    # Exactly the budget's rounds ran, then the synthesized report ended
    # the run - no GraphRecursionError, no extra model turn.
    assert looping.turns == 3
    report = result["messages"][-1]
    assert isinstance(report, AIMessage)
    assert report.additional_kwargs.get("run_termination") == "budget"
    assert "3 rounds" in report.content
    assert "[in_progress] endless task" in report.content
    assert result["tool_rounds"] == 3


async def test_budget_counter_resets_on_a_new_user_turn(workspace: Path):
    """A fresh user message re-arms the budget; without the reset the
    second turn would stop immediately on the carried-over count."""
    from langchain_core.messages import HumanMessage
    from langgraph.checkpoint.memory import InMemorySaver

    saver = InMemorySaver()
    config = _config()
    looping = LoopingModel(responses=[AIMessage("x")])

    def build():
        return build_agent(looping, workspace, max_tool_rounds=2, checkpointer=saver)

    await build().ainvoke({"messages": [HumanMessage(content="first")]}, config)
    assert looping.turns == 2
    await build().ainvoke({"messages": [HumanMessage(content="second")]}, config)
    # The second turn ran its own full budget instead of stopping on the
    # stale count (which would have allowed no further tool round).
    assert looping.turns == 4
    snapshot = build().get_state(config)
    assert snapshot.values["tool_rounds"] == 2


# --- repeated-error nudge ----------------------------------------------------


async def test_three_identical_failures_inject_a_change_of_approach_note(
    workspace: Path,
):
    # Write tools need an allowing mode to reach their own tool errors
    # (default mode refuses them before execution).
    from alkaid.permissions.policy import PermissionPolicy

    graph = build_agent(
        FakeToolCallingModel(
            responses=[
                AIMessage("", tool_calls=[_call("e1", "replace_in_file", path="README.md", old_string="not present", new_string="b")]),
                AIMessage("", tool_calls=[_call("e2", "replace_in_file", path="README.md", old_string="not present", new_string="b")]),
                AIMessage("", tool_calls=[_call("e3", "replace_in_file", path="README.md", old_string="not present", new_string="b")]),
                AIMessage("I will change approach"),
            ]
        ),
        workspace,
        policy=PermissionPolicy(mode="yolo"),
    )
    result = await graph.ainvoke({"messages": [_task()]}, _config())
    notes = [m for m in result["messages"] if isinstance(m, SystemMessage)]
    assert len(notes) == 1
    assert "replace_in_file" in notes[0].content
    assert "STRING_NOT_FOUND" in notes[0].content
    assert result["messages"][-1].content == "I will change approach"


async def test_interleaved_success_does_not_trip_the_nudge(workspace: Path):
    graph = build_agent(
        FakeToolCallingModel(
            responses=[
                AIMessage("", tool_calls=[_call("f1", path="missing.md")]),
                AIMessage("", tool_calls=[_call("s1", path="README.md")]),
                AIMessage("", tool_calls=[_call("f2", path="missing.md")]),
                AIMessage("done"),
            ]
        ),
        workspace,
    )
    result = await graph.ainvoke({"messages": [_task()]}, _config())
    assert not [m for m in result["messages"] if isinstance(m, SystemMessage)]


# --- AGENTS.md injection ------------------------------------------------------


def test_load_project_instructions_missing_truncated_and_decoded(tmp_path: Path):
    assert load_project_instructions(tmp_path) is None
    (tmp_path / "AGENTS.md").write_bytes(
        "# Rules\nUse tabs. Curly braces { } are literal here.\n".encode()
    )
    block = load_project_instructions(tmp_path)
    assert block is not None
    assert block.startswith("# Project instructions: AGENTS.md")
    assert "Use tabs" in block
    # Byte cap discloses the truncation in the header.
    (tmp_path / "AGENTS.md").write_text("x" * (AGENTS_MD_MAX_CHARS + 10), encoding="utf-8")
    big = load_project_instructions(tmp_path)
    assert "truncated" in big.splitlines()[2]
    # A BOM decodes cleanly without landing in the text.
    (tmp_path / "AGENTS.md").write_bytes(b"\xef\xbb\xbf# BOM rules\n")
    assert "# BOM rules" in load_project_instructions(tmp_path)


async def test_agents_md_rides_between_system_prompt_and_history(workspace: Path):
    (workspace / "AGENTS.md").write_bytes(b"# House style\nAlways run pytest -q here.\n")
    seen_prompts: list[list] = []

    class RecordingModel(FakeToolCallingModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            seen_prompts.append(list(messages))
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    graph = build_agent(
        RecordingModel(
            responses=[
                AIMessage("", tool_calls=[_call("call_a", path="README.md")]),
                AIMessage("done"),
            ]
        ),
        workspace,
    )
    await graph.ainvoke({"messages": [_task()]}, _config())
    assert len(seen_prompts) == 2
    for prompt in seen_prompts:
        # Fixed order: system prompt -> AGENTS.md block -> history.
        assert isinstance(prompt[0], SystemMessage)
        assert prompt[0].content == SYSTEM_PROMPT
        assert isinstance(prompt[1], SystemMessage)
        assert prompt[1].content.startswith("# Project instructions: AGENTS.md")
        assert "Always run pytest -q here." in prompt[1].content


async def test_no_agents_md_leaves_the_prompt_shape_untouched(workspace: Path):
    seen_prompts: list[list] = []

    class RecordingModel(FakeToolCallingModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            seen_prompts.append(list(messages))
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    graph = build_agent(
        RecordingModel(
            responses=[
                AIMessage("", tool_calls=[_call("call_b", path="README.md")]),
                AIMessage("done"),
            ]
        ),
        workspace,
    )
    await graph.ainvoke({"messages": [_task()]}, _config())
    for prompt in seen_prompts:
        assert isinstance(prompt[0], SystemMessage)
        assert prompt[0].content == SYSTEM_PROMPT
        assert "Project instructions" not in prompt[1].content  # prompt[1] is history


# --- git views through the graph ----------------------------------------------


async def test_git_status_round_trip_through_the_graph(tmp_path: Path):
    import shutil
    import subprocess

    if shutil.which("git") is None:
        import pytest

        pytest.skip("git executable not on PATH")
    repo = tmp_path / "repo"
    repo.mkdir()
    for argv in (["init", "-q"], ["config", "user.email", "p@p"], ["config", "user.name", "p"]):
        subprocess.run(["git", *argv], cwd=str(repo), capture_output=True, timeout=30)
    (repo / "README.md").write_bytes(b"alkaid demo readme\nsecond line\n")
    (repo / "tracked.txt").write_bytes(b"v1\n")
    subprocess.run(
        ["git", "-c", "user.email=p@p", "-c", "user.name=p", "add", "."],
        cwd=str(repo), capture_output=True, timeout=30,
    )
    subprocess.run(
        ["git", "-c", "user.email=p@p", "-c", "user.name=p", "commit", "-q", "-m", "init"],
        cwd=str(repo), capture_output=True, timeout=30,
    )
    (repo / "tracked.txt").write_bytes(b"v2 dirty\n")

    graph = build_agent(
        FakeToolCallingModel(
            responses=[
                AIMessage("", tool_calls=[_call("call_g", "git_status")]),
                AIMessage("working tree summarized"),
            ]
        ),
        repo,
    )
    result = await graph.ainvoke({"messages": [_task()]}, _config())
    tool_message = result["messages"][2]
    assert tool_message.status == "success"
    payload = json.loads(tool_message.content)
    assert payload["changed_files"] == 1
    assert payload["entries"][0]["path"] == "tracked.txt"
