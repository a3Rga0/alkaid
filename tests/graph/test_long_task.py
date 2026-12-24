"""Long-task acceptance: scripted runs of 30+ tool rounds, three in a row.

Fake-model driven (no real tokens): each round proposes a real read of
the workspace README, the executor runs it, and the loop continues until
the scripted finale. Three consecutive runs must complete with every
tool output successful - no unrecovered errors, no budget exhaustion.
A runner-level companion run repeats the loop through the full event
protocol at the default budget and checks the run-scoped usage totals.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.store.memory import InMemoryStore

from alkaid.agent.events import EventStore
from alkaid.agent.graph import RECURSION_LIMIT, build_agent
from alkaid.agent.memory import USER_NAMESPACE
from alkaid.agent.runner import RunRunner
from alkaid.permissions.policy import PermissionPolicy
from tests.graph.fakes import FakeToolCallingModel

GRAPH_ROUNDS = 30
RUNNER_ROUNDS = 23
PER_TURN_USAGE = {"input_tokens": 100, "output_tokens": 5, "total_tokens": 105}


def _call(cid: str, name: str, args: dict) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": cid, "type": "tool_call"}],
        usage_metadata=dict(PER_TURN_USAGE),
    )


def _scripted_responses(rounds: int, run_index: int) -> list[AIMessage]:
    responses: list[AIMessage] = []
    for i in range(rounds):
        if i == 0 and run_index == 0:
            responses.append(_call(f"m{run_index}-{i}", "memory_save", {
                "scope": "user", "key": f"long-run-{run_index}", "content": "长任务验收标记",
            }))
        else:
            responses.append(_call(f"c{run_index}-{i}", "read_file", {"path": "README.md"}))
    responses.append(AIMessage(content="long task complete", usage_metadata=dict(PER_TURN_USAGE)))
    return responses


async def test_three_consecutive_long_runs_complete(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "README.md").write_text("payload\n", encoding="utf-8")
    store = InMemoryStore()

    for run_index in range(3):
        graph = build_agent(
            FakeToolCallingModel(responses=_scripted_responses(GRAPH_ROUNDS, run_index)),
            ws,
            policy=PermissionPolicy(mode="yolo"),
            store=store,
            # One round of headroom over the script so the scripted finale
            # is reached: at rounds == budget the graceful budget stop
            # replaces the model's own closing message.
            max_tool_rounds=31,
        )
        config = {
            "configurable": {"thread_id": f"long-{run_index}"},
            "recursion_limit": RECURSION_LIMIT,
        }
        result = await graph.ainvoke({"messages": [HumanMessage(f"long task {run_index}")]}, config)

        messages = result["messages"]
        finals = [m for m in messages if isinstance(m, AIMessage) and not m.tool_calls]
        assert finals and finals[-1].content == "long task complete"
        tool_outputs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_outputs) == GRAPH_ROUNDS
        assert all(t.status != "error" for t in tool_outputs), (
            f"run {run_index}: a tool call failed unrecovered"
        )

    # The memory saved in run 0 survives into the shared store afterwards.
    assert await store.aget(USER_NAMESPACE, "long-run-0") is not None


async def test_runner_level_long_run_reports_usage(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "README.md").write_text("payload\n", encoding="utf-8")
    db = str(tmp_path / "long.db")

    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "runner-level long task",
            thread_id="long-runner",
            model=FakeToolCallingModel(responses=_scripted_responses(RUNNER_ROUNDS, 1)),
            permission_mode="yolo",
            workspace=str(ws),
            approval_wait=False,
        )
        await handle.task
        row = runner.run_row(handle.run_id)
        assert row["status"] == "completed"
    finally:
        await runner.aclose()

    events = EventStore(db)
    try:
        history = events.events_for_run(handle.run_id)
    finally:
        events.close()
    outputs = [e for e in history if e["type"] == "tool.output"]
    assert len(outputs) == RUNNER_ROUNDS
    assert all(e["status"] == "success" for e in outputs)
    completed = [e for e in history if e["type"] == "run.completed"][0]
    # Every scripted turn carried the same usage: (rounds + finale) turns,
    # run-scoped - earlier runs cannot leak in because there are none, and
    # later ones will be checked against this same arithmetic.
    turns = RUNNER_ROUNDS + 1
    assert completed["usage"]["input_tokens"] == PER_TURN_USAGE["input_tokens"] * turns
    assert completed["usage"]["total_tokens"] == PER_TURN_USAGE["total_tokens"] * turns
