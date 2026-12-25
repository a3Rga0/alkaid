"""The spend-budget soft stop: a ceiling crossed mid-run ends it at a
turn boundary with the synthesized report - completed, never crashed,
and never a mid-turn kill."""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage, AIMessageChunk

from alkaid.agent.events import EventStore, RunCompleted
from alkaid.agent.model import FallbackChatModel, ModelRuntimeLog
from alkaid.agent.runner import RunRunner
from alkaid.permissions.policy import PermissionPolicy
from fakes import StreamingFakeModel, streamed_turn


def _call(call_id: str, name: str, **args: object) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _usage_turn(
    usage: dict, message_id: str, tool_calls: list[dict] | None = None, text: str = ""
) -> list[AIMessageChunk]:
    """One streamed turn whose final chunk also carries the usage block
    (the provider shape: usage rides the last delta, after the text)."""
    chunks = streamed_turn(
        text=text, tool_calls=tool_calls, message_id=message_id
    )
    return chunks[:-1] + [
        chunks[-1].model_copy(update={"usage_metadata": usage})
    ]


def _seed_thread_spend(db, thread_id: str, total_tokens: int) -> None:
    """Prior spend: one completed run's persisted usage."""
    store = EventStore(db)
    try:
        store.create_run(f"{thread_id}@seed", thread_id, "seed")
        store.append(
            RunCompleted(
                run_id=f"{thread_id}@seed",
                thread_id=thread_id,
                message_count=1,
                duration_s=1.0,
                final_text="seed",
                usage={
                    "input_tokens": total_tokens - 10,
                    "output_tokens": 10,
                    "total_tokens": total_tokens,
                },
            )
        )
        store.set_run_status(f"{thread_id}@seed", "completed")
    finally:
        store.close()


async def test_budget_soft_stops_at_the_turn_boundary(
    workspace: Path, tmp_path: Path
):
    """The ceiling sits between the thread's round-1 spend (prior 150 +
    live 400 = 550) and the unbounded round-2 spend: the stop fires after
    round one, with the report as the second - and final - AI message."""
    db = tmp_path / "budget.db"
    _seed_thread_spend(db, "t-budget", total_tokens=150)
    model = StreamingFakeModel(
        turns=[
            _usage_turn(
                {"input_tokens": 300, "output_tokens": 100, "total_tokens": 400},
                "m1",
                tool_calls=[_call("c1", "read_file", path="README.md")],
            ),
            _usage_turn(
                {"input_tokens": 200, "output_tokens": 100, "total_tokens": 300},
                "m2",
                text="never reached",
            ),
        ]
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "stay within budget",
            model=model,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-budget",
            budget={"max_total_tokens": 500, "max_cost_usd": None},
        )
        outcome = await runner.wait(handle.run_id)

        messages = outcome["messages"]
        ai_rounds = [m for m in messages if isinstance(m, AIMessage)]
        assert len(ai_rounds) == 2  # the tool proposal and the report
        report = ai_rounds[-1]
        assert "token/cost budget" in str(report.content)
        assert report.additional_kwargs.get("run_termination") == "budget"
        assert "never reached" not in str(messages)

        events = runner.replay_thread("t-budget")
        completed = [
            e
            for e in events
            if e["type"] == "run.completed" and e["run_id"] == handle.run_id
        ][0]
        assert completed["final_text"] == report.content
        # the report states the numbers it stopped on
        assert "550" in completed["final_text"]  # prior 150 + live 400
        row = runner.run_row(handle.run_id)
        assert row["status"] == "completed"
    finally:
        await runner.aclose()


async def test_budget_without_overspend_runs_to_completion(
    workspace: Path, tmp_path: Path
):
    db = tmp_path / "budget-ok.db"
    model = StreamingFakeModel(
        turns=[
            _usage_turn(
                {"input_tokens": 300, "output_tokens": 100, "total_tokens": 400},
                "m1",
                tool_calls=[_call("c1", "read_file", path="README.md")],
            ),
            _usage_turn(
                {"input_tokens": 200, "output_tokens": 100, "total_tokens": 300},
                "m2",
                text="all done",
            ),
        ]
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "plenty of budget",
            model=model,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-ok",
            budget={"max_total_tokens": 100_000, "max_cost_usd": None},
        )
        outcome = await runner.wait(handle.run_id)
        texts = [str(getattr(m, "content", "")) for m in outcome["messages"]]
        assert any("all done" in text for text in texts)
        assert not any("token/cost budget" in text for text in texts)
    finally:
        await runner.aclose()


async def test_cost_ceiling_soft_stops_via_priced_wrapper(
    workspace: Path, tmp_path: Path
):
    """The cost axis reads the wrapper's live cost: 0.5M input tokens at
    $11/M is $5.50, past a $5 ceiling."""
    db = tmp_path / "budget-cost.db"
    wrapper = FallbackChatModel(
        delegates=[
            StreamingFakeModel(
                turns=[
                    _usage_turn(
                        {
                            "input_tokens": 500_000,
                            "output_tokens": 0,
                            "total_tokens": 500_000,
                        },
                        "m1",
                        tool_calls=[_call("c1", "read_file", path="README.md")],
                    )
                ]
            )
        ],
        labels=["only"],
        input_prices=[11.0],
        output_prices=[0.0],
        runtime_log=ModelRuntimeLog(),
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "costly turn",
            model=wrapper,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-cost-stop",
            budget={"max_total_tokens": None, "max_cost_usd": 5.0},
        )
        outcome = await runner.wait(handle.run_id)
        report = outcome["messages"][-1]
        assert isinstance(report, AIMessage)
        assert "token/cost budget" in str(report.content)
        assert "5.0 USD" in str(report.content)
    finally:
        await runner.aclose()


async def test_raised_budget_next_run_of_thread_not_stopped_by_stale_flag(
    workspace: Path, tmp_path: Path
):
    """The soft stop latches ``budget_exceeded`` into the checkpoint; the
    next run of the same thread clears the latch on its fresh user turn
    and executes its tool rounds instead of ending at the first turn
    boundary with a stale fake completion (messages stopping at a
    ToolMessage)."""
    db = tmp_path / "budget-relatch.db"
    _seed_thread_spend(db, "t-relatch", total_tokens=150)
    model = StreamingFakeModel(
        turns=[
            # run one: one round of 400 tokens, then the soft stop
            _usage_turn(
                {"input_tokens": 300, "output_tokens": 100, "total_tokens": 400},
                "m1",
                tool_calls=[_call("c1", "read_file", path="README.md")],
            ),
            # run two (budget raised to 50,000): three full rounds
            _usage_turn(
                {"input_tokens": 200, "output_tokens": 100, "total_tokens": 300},
                "m2",
                tool_calls=[_call("c2", "read_file", path="README.md")],
            ),
            _usage_turn(
                {"input_tokens": 200, "output_tokens": 100, "total_tokens": 300},
                "m3",
                tool_calls=[_call("c3", "read_file", path="README.md")],
            ),
            _usage_turn(
                {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
                "m4",
                text="finished for real",
            ),
        ]
    )
    runner = RunRunner(db)
    try:
        first = await runner.start_run(
            "tight budget run",
            model=model,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-relatch",
            budget={"max_total_tokens": 500, "max_cost_usd": None},
        )
        await runner.wait(first.run_id)
        assert runner.run_row(first.run_id)["status"] == "completed"

        second = await runner.start_run(
            "budget was raised",
            model=model,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-relatch",
            budget={"max_total_tokens": 50_000, "max_cost_usd": None},
        )
        outcome = await runner.wait(second.run_id)
        assert "finished for real" in str(outcome["messages"][-1].content)

        events = runner.replay_thread("t-relatch")
        completed = [
            e
            for e in events
            if e["type"] == "run.completed" and e["run_id"] == second.run_id
        ][0]
        assert completed["final_text"] == "finished for real"
        assert "token/cost budget" not in completed["final_text"]
        tool_outputs = [
            e for e in events if e["type"] == "tool.output" and e["run_id"] == second.run_id
        ]
        assert len(tool_outputs) == 2  # every scripted round ran, none cut short
        assert runner.run_row(second.run_id)["status"] == "completed"
    finally:
        await runner.aclose()
