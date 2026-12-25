"""Compaction behavior: fabricated over-limit histories through the graph.

The structural contract under test: after manage_context compacts, every
tool_call still has its ToolMessage, no orphan results remain, the
original task message stays anchored at the head, and the todos channel
is untouched. Pure-function tests cover the fixpoint and write-back
shape; graph tests prove the same through real state transitions.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from alkaid.agent.context import compact_history, pairing_violations
from alkaid.agent.graph import RECURSION_LIMIT, build_agent
from fakes import FakeToolCallingModel


def _call(call_id: str, name: str = "read_file", **args) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _history(rounds: int, filler: int = 400) -> list:
    """A coding-loop-shaped history: one task message plus tool rounds."""
    msgs = [HumanMessage(content="fix the reserved bug and verify with pytest", id="task-0")]
    for i in range(rounds):
        msgs.append(
            AIMessage(
                "",
                tool_calls=[_call(f"c-{i}", path=f"src/module_{i}.py")],
                id=f"ai-{i}",
            )
        )
        msgs.append(
            ToolMessage(
                content="x" * filler,
                tool_call_id=f"c-{i}",
                name="read_file",
                status="success",
                id=f"tm-{i}",
            )
        )
    return msgs


def _config() -> dict:
    return {
        "recursion_limit": RECURSION_LIMIT,
        "configurable": {"thread_id": f"test-{uuid4().hex}"},
    }


def test_compact_history_keeps_pairs_anchors_task_and_shrinks():
    history = _history(30)
    kept, removals = compact_history(history, max_tokens=800)
    assert 0 < len(kept) < len(history)
    assert removals, "an over-budget history must actually shrink"
    assert pairing_violations(kept) == []
    assert kept[0].id == "task-0"
    # Write-back shape: removals are exactly the dropped ids.
    kept_ids = {m.id for m in kept}
    assert {r.id for r in removals} == {m.id for m in history} - kept_ids


def test_compact_history_is_idempotent_at_the_fixpoint():
    history = _history(30)
    kept, _ = compact_history(history, max_tokens=800)
    for _ in range(3):
        kept, removals = compact_history(kept, max_tokens=800)
        if not removals:
            break
    assert not removals, "re-compaction must converge to a stable list"
    assert kept[0].id == "task-0"


def test_oversized_trailing_result_degrades_compaction_not_memory():
    """A single tool result larger than the whole budget must not wipe
    the working context: the latest exchange survives (overshooting the
    soft target), or the model would amnesia the round it just finished
    and re-propose it forever."""
    from alkaid.agent.context import estimate_history_tokens

    history = _history(3, filler=100)
    history.append(
        AIMessage("", tool_calls=[_call("c-big", path="huge.txt")], id="ai-big")
    )
    history.append(
        ToolMessage(
            content="y" * 400_000,  # ~100k approximate tokens, far over target
            tool_call_id="c-big",
            name="read_file",
            status="success",
            id="tm-big",
        )
    )
    kept, removals = compact_history(history, max_tokens=2_000)
    assert estimate_history_tokens(history) > 2_000  # the regime is real
    kept_ids = {m.id for m in kept}
    assert "task-0" in kept_ids
    assert "ai-big" in kept_ids and "tm-big" in kept_ids
    assert pairing_violations(kept) == []
    assert removals, "the over-budget prefix must still be dropped"


def test_multi_tool_batch_cut_is_all_or_nothing():
    """When the cut lands inside a batch's results, the repair drops the
    whole orphaned side - never a partial batch (kept proposal with
    missing results, or kept results without their proposal)."""
    # One AIMessage proposing three parallel reads; its three results
    # follow contiguously. A tight budget makes the cut slice the batch.
    batch_ai = AIMessage(
        "",
        tool_calls=[
            _call("b-1", path="a.py"),
            _call("b-2", path="b.py"),
            _call("b-3", path="c.py"),
        ],
        id="ai-batch",
    )
    batch_tms = [
        ToolMessage(content="z" * 300, tool_call_id=f"b-{i}", name="read_file",
                    status="success", id=f"tm-b{i}")
        for i in (1, 2, 3)
    ]
    history = [
        *_history(2, filler=200),
        batch_ai,
        *batch_tms,
    ]
    kept, removals = compact_history(history, max_tokens=450)
    kept_ids = {m.id for m in kept}
    assert pairing_violations(kept) == []
    # Either the whole batch survived, or none of it did.
    batch_present = "ai-batch" in kept_ids
    assert batch_present == ("tm-b1" in kept_ids)
    assert batch_present == ("tm-b3" in kept_ids)
    assert kept[0].id == "task-0"


def test_compact_history_anchors_delivered_steer_messages():
    """Every delivered steer (the ``steer-`` id prefix) survives the cut
    like the task message does: once the run has acted on a steered
    instruction, dropping it would make the queue consider the row
    undelivered and re-inject it - and each injection re-arms the
    tool-round budget, so the loop cannot end on its own. The scenario
    uses a trailing result oversized for the whole budget, the one cut
    that drops everything but the trailing exchange and the anchors."""
    steer_ids = [f"steer-q-{i}" for i in range(3)]
    history = _history(6, filler=300)
    for index, steer_id in enumerate(steer_ids):
        history.append(
            HumanMessage(content=f"adjustment {index}", id=steer_id)
        )
        history.append(
            AIMessage(
                "",
                tool_calls=[_call(f"c-s{index}", path=f"src/s{index}.py")],
                id=f"ai-s{index}",
            )
        )
        history.append(
            ToolMessage(
                content="r" * 300,
                tool_call_id=f"c-s{index}",
                name="read_file",
                status="success",
                id=f"tm-s{index}",
            )
        )
    # the oversized trailing exchange: without anchoring, the cut below
    # keeps only it (plus the task), dropping every steer message
    history.append(
        AIMessage(
            "", tool_calls=[_call("c-big", path="huge.txt")], id="ai-big"
        )
    )
    history.append(
        ToolMessage(
            content="y" * 4_000,
            tool_call_id="c-big",
            name="read_file",
            status="success",
            id="tm-big",
        )
    )
    kept, removals = compact_history(history, max_tokens=500)
    kept_ids = {m.id for m in kept}
    assert removals, "the over-budget prefix must actually shrink"
    assert kept[0].id == "task-0"
    for steer_id in steer_ids:
        assert steer_id in kept_ids
        message = next(m for m in kept if m.id == steer_id)
        assert isinstance(message, HumanMessage)
    assert "ai-big" in kept_ids and "tm-big" in kept_ids
    assert pairing_violations(kept) == []
    # the anchors stay bounded by the steer ceiling, so convergence holds
    for _ in range(3):
        kept, removals = compact_history(kept, max_tokens=500)
        if not removals:
            break
    assert not removals
    assert {m.id for m in kept} >= {*steer_ids, "task-0"}


async def test_calibrated_trigger_compacts_cjk_history(workspace: Path):
    """A Chinese history the raw heuristic places below the threshold but
    the calibrated estimate places above it: the usage-scaled trigger
    compacts (pairs intact, task anchored) while the unscaled estimate
    alone would let the same history through."""
    from langchain_core.messages import SystemMessage

    from alkaid.agent.context import estimate_history_tokens
    from alkaid.agent.prompts import SYSTEM_PROMPT

    filler = 400  # Chinese chars; the heuristic counts 4 per token
    msgs = [HumanMessage(content="修复保留字的 bug 并用 pytest 验证", id="task-0")]
    for i in range(5):
        msgs.append(
            AIMessage(
                "",
                tool_calls=[_call(f"c-{i}", path=f"src/模块_{i}.py")],
                id=f"ai-{i}",
            )
        )
        msgs.append(
            ToolMessage(
                content="中" * filler,
                tool_call_id=f"c-{i}",
                name="read_file",
                status="success",
                id=f"tm-{i}",
            )
        )

    # The regime the test name promises, verified rather than assumed:
    # raw below the threshold, raw times the calibration ratio above it.
    threshold, target = 2_500, 1_000
    ratio = 2.0
    approx = estimate_history_tokens([SystemMessage(content=SYSTEM_PROMPT), *msgs])
    assert approx <= threshold
    assert approx * ratio > threshold

    def build(calibration):
        return build_agent(
            FakeToolCallingModel(
                responses=[
                    AIMessage("", tool_calls=[_call("live-1", path="README.md")]),
                    AIMessage("压缩后完成"),
                ]
            ),
            workspace,
            context_threshold_tokens=threshold,
            context_target_tokens=target,
            context_calibration=calibration,
        )

    # Control: without calibration the same history stays under the bar
    # (proposal + result + final reply, nothing dropped).
    plain = await build(None).ainvoke({"messages": list(msgs)}, _config())
    assert len(plain["messages"]) == len(msgs) + 3

    calibrated = await build(lambda estimated, prefix: ratio).ainvoke(
        {"messages": list(msgs)}, _config()
    )
    messages = calibrated["messages"]
    assert len(messages) < len(msgs)
    assert isinstance(messages[0], HumanMessage) and messages[0].id == "task-0"
    assert pairing_violations(messages) == []
    assert messages[-1].content == "压缩后完成"


async def test_todos_and_counter_survive_a_saver_rebuild(workspace: Path):
    """The new channels persist through a real SQLite saver: a graph
    rebuilt from the same database sees the todos, the round counter,
    and a compacted, still-valid history."""
    import aiosqlite
    from langchain_core.messages import HumanMessage
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    db = workspace.parent / "m6_rebuild.db"
    saver = AsyncSqliteSaver(await aiosqlite.connect(str(db), timeout=10))
    config = _config()

    def build(responses):
        return build_agent(
            FakeToolCallingModel(responses=responses),
            workspace,
            context_threshold_tokens=2_000,
            context_target_tokens=800,
            checkpointer=saver,
        )

    seeded = [{"content": "locate", "status": "completed"},
              {"content": "fix mean()", "status": "in_progress"}]
    first = await build(
        [
            AIMessage(
                "",
                tool_calls=[_call("r-1", "todo_write", todos=seeded)],
            ),
            AIMessage("", tool_calls=[_call("r-2", path="README.md")]),
            AIMessage("done"),
        ]
    ).ainvoke({"messages": _history(30)}, config)
    assert first["todos"] == seeded

    # A fresh graph over the same thread restores every channel.
    snapshot = await build([]).aget_state(config)
    assert snapshot.values["todos"] == seeded
    assert snapshot.values["tool_rounds"] == 2
    assert pairing_violations(snapshot.values["messages"]) == []
    assert isinstance(snapshot.values["messages"][0], HumanMessage)

    second = await build([AIMessage("resumed")]).ainvoke(
        {"messages": [HumanMessage(content="continue")]}, config
    )
    assert second["todos"] == seeded
    assert pairing_violations(second["messages"]) == []
    await saver.conn.close()


async def test_graph_compaction_preserves_pairs_todos_and_task(workspace: Path):
    """Fabricated over-limit history + small threshold: after the run the
    conversation is smaller, pairs are complete, the task message leads,
    and the todos channel survived untouched."""
    graph = build_agent(
        FakeToolCallingModel(
            responses=[
                AIMessage("", tool_calls=[_call("live-1", path="README.md")]),
                AIMessage("done after compaction"),
            ]
        ),
        workspace,
        context_threshold_tokens=2_000,
        context_target_tokens=800,
    )
    seeded_todos = [
        {"content": "locate the bug", "status": "completed"},
        {"content": "fix mean()", "status": "in_progress"},
    ]
    result = await graph.ainvoke(
        {"messages": _history(30), "todos": seeded_todos}, _config()
    )
    messages = result["messages"]
    # Compaction happened: far fewer messages than the 61 we seeded.
    assert len(messages) < 25
    assert isinstance(messages[0], HumanMessage) and messages[0].id == "task-0"
    assert pairing_violations(messages) == []
    # The todos channel is compaction-independent by construction.
    assert result["todos"] == seeded_todos
    assert messages[-1].content == "done after compaction"


async def test_compacted_thread_continues_and_stays_valid(workspace: Path):
    """A second turn on a compacted thread compacts no further (already
    below threshold) and keeps the conversation legal."""
    saver = InMemorySaver()
    config = _config()

    def build(responses):
        return build_agent(
            FakeToolCallingModel(responses=responses),
            workspace,
            context_threshold_tokens=2_000,
            context_target_tokens=800,
            checkpointer=saver,
        )

    first = await build(
        [
            AIMessage("", tool_calls=[_call("t1-a", path="README.md")]),
            AIMessage("first turn done"),
        ]
    ).ainvoke({"messages": _history(30), "todos": []}, config)
    size_after_first = len(first["messages"])

    second = await build(
        [AIMessage("second turn done")]
    ).ainvoke({"messages": [HumanMessage(content="and now?")]}, config)
    messages = second["messages"]
    assert pairing_violations(messages) == []
    assert isinstance(messages[0], HumanMessage) and messages[0].id == "task-0"
    # The second turn only appended (no compaction trigger at this size).
    assert len(messages) == size_after_first + 2


async def test_calibration_receives_the_prefix_the_model_actually_saw(workspace: Path):
    """The ratio denominator excludes tool results appended after the last
    usage report: a large result grows the full estimate without dragging
    the calibration ratio toward its clamp floor."""
    seen: list[tuple[int, int]] = []

    def spy(full: int, prefix: int) -> float | None:
        seen.append((full, prefix))
        return None

    msgs = [HumanMessage(content="task", id="task-0")]
    (workspace / "big.txt").write_text("x" * 40_000, encoding="utf-8")
    agent = build_agent(
        FakeToolCallingModel(
            responses=[
                AIMessage("", tool_calls=[_call("live-1", path="big.txt")]),
                AIMessage("done"),
            ]
        ),
        workspace,
        context_calibration=spy,
    )
    await agent.ainvoke({"messages": msgs}, _config())
    assert seen, "the context gate must consult calibration"
    full, prefix = seen[-1]
    # The 40k-char tool result (~10k heuristic tokens) arrived AFTER the
    # AI message whose input report the ratio calibrates against: it rides
    # the full estimate but not the prefix.
    assert full - prefix >= 9_000
    assert prefix > 0
