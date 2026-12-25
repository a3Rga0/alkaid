"""Graph-level tests: the task dispatch tool mounted on the main graph.

The main graph proposes a task call like any other tool; these tests pin
the round trip (envelope returns as the call's ToolMessage, the intent
journal claims and closes it like the workspace side effect it pays
for), the custom payload contract (progress carries cumulative spend and
a capped goal), and the crash replay rules: an unfinished claim refuses
with EXECUTION_UNCERTAIN, a recorded one returns stamped history, and
neither ever wakes the subagent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from alkaid.agent.graph import RECURSION_LIMIT, build_agent
from alkaid.agent.subagent import SUBAGENT_TOOL_NAME, make_task_tool
from alkaid.runtime.ledger import ClaimOutcome, IntentLedger
from alkaid.runtime.storage import SqliteIntentLedger
from fakes import FakeToolCallingModel


def _task_call(call_id: str, description: str = "survey the readme") -> dict:
    return {
        "name": SUBAGENT_TOOL_NAME,
        "args": {"description": description},
        "id": call_id,
        "type": "tool_call",
    }


class CountingModel(FakeToolCallingModel):
    """Scripted fake that counts its calls, subgraph liveness in tests."""

    calls: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        return super()._generate(messages, stop, run_manager, **kwargs)


class _UnfinishedClaimLedger:
    """Ledger stub answering every enter as a claim a crash left open."""

    def __init__(self) -> None:
        self.entered: list[str] = []

    def enter(self, thread_id, tool_call_id, tool_name, args) -> ClaimOutcome:
        self.entered.append(tool_call_id)
        return ClaimOutcome(action="uncertain")

    def done(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("an uncertain call must never complete or re-run")


async def _drive(graph, thread_id: str) -> list:
    return (
        await graph.ainvoke(
            {"messages": [HumanMessage(content="dispatch the research")]},
            {"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": thread_id}},
        )
    )["messages"]


async def test_main_graph_task_roundtrip(workspace: Path):
    sub_model = CountingModel(
        responses=[AIMessage("The readme opens with 'alkaid demo readme' (README.md:1).")]
    )
    main_model = FakeToolCallingModel(
        responses=[
            AIMessage("", tool_calls=[_task_call("call_task_1")]),
            AIMessage("research done"),
        ]
    )
    ledger = IntentLedger()
    graph = build_agent(
        main_model,
        workspace,
        ledger=ledger,
        extra_tools=[make_task_tool(sub_model, workspace)],
    )
    messages = await _drive(graph, "t-sub-roundtrip")
    tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert tool_messages[0].tool_call_id == "call_task_1"
    assert tool_messages[0].status == "success"
    envelope = json.loads(tool_messages[0].content)
    assert envelope["status"] == "completed"
    assert "README.md:1" in envelope["conclusion"]
    # the dispatch is journal-accounted like the paid side effect it is:
    # claimed before the subagent runs, closed with its envelope after
    record = ledger.lookup("t-sub-roundtrip", "call_task_1")
    assert record is not None and record.status == "done"
    assert record.content == tool_messages[0].content
    assert sub_model.calls == 1


async def test_unfinished_claim_refuses_without_rerunning_subagent(workspace: Path):
    sub_model = CountingModel(responses=[AIMessage("must never be produced")])
    main_model = FakeToolCallingModel(
        responses=[
            AIMessage("", tool_calls=[_task_call("call_task_crash")]),
            AIMessage("noted the uncertainty"),
        ]
    )
    ledger = _UnfinishedClaimLedger()
    graph = build_agent(
        main_model,
        workspace,
        ledger=ledger,  # type: ignore[arg-type] - a stub is the point here
        extra_tools=[make_task_tool(sub_model, workspace)],
    )
    messages = await _drive(graph, "t-sub-uncertain")
    tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert tool_messages[0].status == "error"
    assert "EXECUTION_UNCERTAIN" in tool_messages[0].content
    assert ledger.entered == ["call_task_crash"]
    assert sub_model.calls == 0


async def test_reused_conclusion_is_stamped_as_replayed(workspace: Path):
    """A crash-recovered run that re-executes a recorded task call gets
    the stored envelope back stamped ``replayed``: the conclusion is a
    snapshot of the crashed run, not fresh research, and the subagent
    never wakes to refresh it."""
    thread = "t-sub-replay"
    recorded = json.dumps(
        {
            "subagent_id": "subagent-recorded",
            "status": "completed",
            "conclusion": "README.md:1 says 'alkaid demo readme'",
            "conclusion_truncated": False,
            "rounds_used": 1,
            "files_consulted": ["README.md"],
            "files_consulted_truncated": False,
            "duration_s": 1.5,
            "usage": {"input_tokens": 5, "output_tokens": 5, "total_tokens": 10},
        }
    )
    ledger = SqliteIntentLedger(workspace / "ledger.db")
    try:
        ledger.enter(thread, "call_task_replay", SUBAGENT_TOOL_NAME, {})
        ledger.done(thread, "call_task_replay", recorded)
        sub_model = CountingModel(responses=[AIMessage("must never be produced")])
        main_model = FakeToolCallingModel(
            responses=[
                AIMessage("", tool_calls=[_task_call("call_task_replay")]),
                AIMessage("noted the replay stamp"),
            ]
        )
        graph = build_agent(
            main_model,
            workspace,
            ledger=ledger,
            extra_tools=[make_task_tool(sub_model, workspace)],
        )
        messages = await _drive(graph, thread)
        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_messages) == 1
        assert tool_messages[0].status == "success"
        payload = json.loads(tool_messages[0].content)
        assert payload["replayed"] is True
        assert "snapshot" in payload["note"]
        assert payload["conclusion"] == "README.md:1 says 'alkaid demo readme'"
        assert payload["status"] == "completed"  # the record's fact, kept
        assert sub_model.calls == 0  # history answered, nothing re-ran
    finally:
        ledger.close()


async def test_progress_payload_carries_spend_and_capped_goal(workspace: Path):
    """Each round's progress payload carries the subagent's cumulative
    spend - the figure a consumer folds into its budget gate in flight -
    and caps the goal text, while the completion payload keeps the goal
    in full."""
    long_goal = "g" * 260
    sub_model = FakeToolCallingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {"path": "README.md"},
                        "id": "sub_r1",
                        "type": "tool_call",
                    }
                ],
                usage_metadata={"input_tokens": 30, "output_tokens": 10, "total_tokens": 40},
            ),
            AIMessage(
                "read it",
                usage_metadata={"input_tokens": 20, "output_tokens": 5, "total_tokens": 25},
            ),
        ]
    )
    main_model = FakeToolCallingModel(
        responses=[
            AIMessage("", tool_calls=[_task_call("call_task_prog", long_goal)]),
            AIMessage("research done"),
        ]
    )
    graph = build_agent(
        main_model,
        workspace,
        extra_tools=[make_task_tool(sub_model, workspace)],
    )
    payloads: list[dict] = []
    async for part in graph.astream(
        {"messages": [HumanMessage(content="dispatch the research")]},
        {
            "recursion_limit": RECURSION_LIMIT,
            "configurable": {"thread_id": "t-sub-progress"},
        },
        stream_mode=["custom"],
        version="v2",
    ):
        if isinstance(part["data"], dict):
            payloads.append(part["data"])
    kinds = [p["kind"] for p in payloads]
    assert kinds == ["subagent.progress", "subagent.completed"]
    progress, completed = payloads
    assert len(progress["goal"]) == 200  # capped for per-round storage
    assert completed["goal"] == long_goal  # the terminal fact is complete
    assert progress["usage_total"]["total_tokens"] == 40  # round-1 spend
    assert completed["usage"]["total_tokens"] == 65  # both model turns
