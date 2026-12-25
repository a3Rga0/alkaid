"""Fallback switching end to end: a FallbackChatModel injected into a
real run through the runner, asserted at the event-protocol boundary -
the model.switched event, the zero-duplicate stream, and the priced
cost on the terminal event."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessageChunk

from alkaid.agent.model import FallbackChatModel, ModelRuntimeLog
from alkaid.agent.runner import RunRunner
from alkaid.permissions.policy import PermissionPolicy
from fakes import (
    MidStreamBreakModel,
    RaisingFakeModel,
    StreamingFakeModel,
    provider_error,
    streamed_turn,
)


def _call(call_id: str, name: str, **args: object) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _of(events: list[dict], etype: str) -> list[dict]:
    return [e for e in events if e["type"] == etype]


def _usage_turn(
    text: str, usage: dict, message_id: str = "u1"
) -> list[AIMessageChunk]:
    """One streamed turn whose final chunk also carries the usage block
    (the provider shape: usage rides the last delta, after the text)."""
    chunks = streamed_turn(text=text, message_id=message_id)
    return chunks[:-1] + [
        chunks[-1].model_copy(update={"usage_metadata": usage})
    ]


async def test_switch_before_first_token_streams_the_backup_exactly_once(
    workspace: Path, tmp_path: Path
):
    """A stream-head rate limit switches to the backup inside the same
    model call: the run completes, the switch event names the backup,
    and the concatenated deltas equal the backup's full text - the
    historic duplicate-delta path cannot have fired."""
    db = tmp_path / "switch.db"
    primary = RaisingFakeModel(errors=[provider_error("rate limit hit")])
    backup = StreamingFakeModel(turns=[streamed_turn(text="backup says hello")])
    wrapper = FallbackChatModel(
        delegates=[primary, backup],
        labels=["primary", "backup"],
        input_prices=[1.0, 1.0],
        output_prices=[1.0, 1.0],
        runtime_log=ModelRuntimeLog(),
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "say it",
            model=wrapper,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-switch",
        )
        outcome = await runner.wait(handle.run_id)
        assert outcome["messages"], "the run produced no messages"

        events = runner.replay_thread("t-switch")
        switches = _of(events, "model.switched")
        assert len(switches) == 1
        assert switches[0]["from_profile"] == "primary"
        assert switches[0]["to_profile"] == "backup"
        assert switches[0]["reason"] == "rate_limited"
        assert switches[0]["attempt"] == 1

        deltas = "".join(
            e["delta_text"] for e in _of(events, "message.delta")
        )
        assert deltas == "backup says hello"  # zero duplicate output

        completed = _of(events, "run.completed")[0]
        assert completed["final_text"] == "backup says hello"
        assert isinstance(completed["model"], str) and completed["model"]
        row = runner.run_row(handle.run_id)
        assert row["status"] == "completed"
        # the dead primary was tried exactly once
        assert primary.calls == 1
    finally:
        await runner.aclose()


async def test_switch_event_lands_before_the_backup_first_delta(
    workspace: Path, tmp_path: Path
):
    """The drain runs at the stream-part boundary BEFORE converting the
    part, so the switch card precedes the backup's first delta on the
    thread timeline."""
    db = tmp_path / "order.db"
    wrapper = FallbackChatModel(
        delegates=[
            RaisingFakeModel(errors=[provider_error("429")]),
            StreamingFakeModel(turns=[streamed_turn(text="ordered")]),
        ],
        labels=["p", "b"],
        input_prices=[None, None],
        output_prices=[None, None],
        runtime_log=ModelRuntimeLog(),
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "order check",
            model=wrapper,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-order",
        )
        await runner.wait(handle.run_id)
        events = runner.replay_thread("t-order")
        types = [e["type"] for e in events]
        assert "model.switched" in types
        switch_at = types.index("model.switched")
        first_delta = next(
            i for i, e in enumerate(events) if e["type"] == "message.delta" and e["delta_text"]
        )
        assert switch_at < first_delta
    finally:
        await runner.aclose()


async def test_priced_switch_reports_exact_cost_and_usage(
    workspace: Path, tmp_path: Path
):
    db = tmp_path / "cost.db"

    # The primary serves run one, then refuses (out of script): run two
    # switches to the backup, so each run's cost prices its own mix.
    class _OneShotThenRefuse(StreamingFakeModel):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            if not self.turns:
                raise provider_error("rate limited again")
            return super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs)

    primary = _OneShotThenRefuse(turns=[_usage_turn("first", {
        "input_tokens": 500_000, "output_tokens": 0, "total_tokens": 500_000
    })])
    backup = StreamingFakeModel(turns=[_usage_turn("second", {
        "input_tokens": 250_000, "output_tokens": 0, "total_tokens": 250_000
    })])

    def fresh_wrapper() -> FallbackChatModel:
        """One wrapper per run, exactly as the server builds them."""
        return FallbackChatModel(
            delegates=[primary, backup],
            labels=["primary", "backup"],
            input_prices=[11.0, 1.0],
            output_prices=[0.0, 0.0],
            runtime_log=ModelRuntimeLog(),
        )

    runner = RunRunner(db)
    try:
        first = await runner.start_run(
            "run one",
            model=fresh_wrapper(),
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-cost",
        )
        await runner.wait(first.run_id)
        second = await runner.start_run(
            "run two",
            model=fresh_wrapper(),
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-cost",
        )
        await runner.wait(second.run_id)
        events = runner.replay_thread("t-cost")
        switches = _of(events, "model.switched")
        assert len(switches) == 1 and switches[0]["to_profile"] == "backup"
        completions = _of(events, "run.completed")
        # run one: 0.5M * $11 = 5.5 exactly
        assert completions[0]["cost_usd"] == pytest.approx(5.5)
        assert completions[0]["usage"]["total_tokens"] == 500_000
        # run two: 0.25M * $1 = 0.25 (backup only)
        assert completions[1]["cost_usd"] == pytest.approx(0.25)
    finally:
        await runner.aclose()


async def test_auth_failure_fails_the_run_without_switching(
    workspace: Path, tmp_path: Path
):
    import httpx
    import openai

    db = tmp_path / "auth.db"
    request = httpx.Request("POST", "http://testserver/v1/chat/completions")
    auth_error = openai.AuthenticationError(
        "bad key", response=httpx.Response(401, request=request), body=None
    )
    wrapper = FallbackChatModel(
        delegates=[
            RaisingFakeModel(errors=[auth_error]),
            StreamingFakeModel(turns=[streamed_turn(text="never")]),
        ],
        labels=["p", "b"],
        input_prices=[None, None],
        output_prices=[None, None],
        runtime_log=ModelRuntimeLog(),
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "will fail",
            model=wrapper,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-auth",
        )
        with pytest.raises(openai.AuthenticationError):
            await runner.wait(handle.run_id)
        events = runner.replay_thread("t-auth")
        assert _of(events, "model.switched") == []
        failed = _of(events, "run.failed")
        assert len(failed) == 1
        assert failed[0]["category"] == "auth"
        assert isinstance(failed[0]["model"], str) and failed[0]["model"]
        row = runner.run_row(handle.run_id)
        assert row["status"] == "failed"
    finally:
        await runner.aclose()


async def test_midstream_break_retries_on_the_backup_and_completes(
    workspace: Path, tmp_path: Path
):
    """A stream that dies after partial output still advances the chain;
    the node-level retry resumes on the backup inside the same run, so
    the run completes with the backup's full text. The dead primary's
    partial prefix may repeat in the delta stream - the documented
    mid-stream duplicate-delta exemption, asserted here as presence of
    both texts rather than absence of duplicates."""
    db = tmp_path / "midstream.db"
    primary = MidStreamBreakModel(turns=[streamed_turn(text="partial an")])
    backup = StreamingFakeModel(turns=[streamed_turn(text="recovered in full")])
    wrapper = FallbackChatModel(
        delegates=[primary, backup],
        labels=["primary", "backup"],
        input_prices=[None, None],
        output_prices=[None, None],
        runtime_log=ModelRuntimeLog(),
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "break mid-stream",
            model=wrapper,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-mid",
        )
        outcome = await runner.wait(handle.run_id)
        assert outcome["messages"], "the run produced no messages"

        events = runner.replay_thread("t-mid")
        switches = _of(events, "model.switched")
        assert len(switches) == 1
        assert switches[0]["from_profile"] == "primary"
        assert switches[0]["to_profile"] == "backup"
        completed = _of(events, "run.completed")[0]
        assert completed["final_text"] == "recovered in full"
        assert runner.run_row(handle.run_id)["status"] == "completed"
        deltas = "".join(e["delta_text"] for e in _of(events, "message.delta"))
        assert "partial an" in deltas
        assert "recovered in full" in deltas
    finally:
        await runner.aclose()


async def test_failed_run_still_reports_its_model_switch(
    workspace: Path, tmp_path: Path
):
    """When the retry on the backup dies too, the run fails - but the
    switch the first failure recorded still reaches the event stream,
    landing ahead of the run.failed event instead of dying with the
    stream that never delivered another part."""
    import openai

    db = tmp_path / "failed-switch.db"
    primary = MidStreamBreakModel(turns=[streamed_turn(text="partial")])
    backup = RaisingFakeModel(errors=[provider_error("backup refuses too")])
    wrapper = FallbackChatModel(
        delegates=[primary, backup],
        labels=["p", "b"],
        input_prices=[None, None],
        output_prices=[None, None],
        runtime_log=ModelRuntimeLog(),
    )
    runner = RunRunner(db)
    try:
        handle = await runner.start_run(
            "fail after switching",
            model=wrapper,
            policy=PermissionPolicy(mode="yolo"),
            workspace=str(workspace),
            thread_id="t-fail",
        )
        with pytest.raises(openai.RateLimitError):
            await runner.wait(handle.run_id)
        events = runner.replay_thread("t-fail")
        switches = _of(events, "model.switched")
        assert len(switches) == 1
        failed = _of(events, "run.failed")
        assert len(failed) == 1
        types = [e["type"] for e in events]
        assert types.index("model.switched") < types.index("run.failed")
        assert runner.run_row(handle.run_id)["status"] == "failed"
    finally:
        await runner.aclose()
