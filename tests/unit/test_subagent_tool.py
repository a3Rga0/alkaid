"""Unit tests for the read-only subagent task tool.

The scripted fakes drive the restricted graph the tool compiles: the
conclusion envelope's statuses (completed, budget_stopped via rounds or
the shared spend probe, timeout, error), the structural read-only
guarantee, the whitelist rejection, and the concurrency cap.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult

from alkaid.agent import subagent as subagent_module
from alkaid.agent.subagent import (
    SUBAGENT_TOOL_CATALOG,
    SUBAGENT_TOOL_NAME,
    annotate_replayed_conclusion,
    make_task_tool,
)


def _call(description: str, **extra: Any) -> dict:
    """One task tool-call dict in the shape ToolMessage dispatch uses."""
    return {
        "name": SUBAGENT_TOOL_NAME,
        "args": {"description": description, **extra},
        "id": "call_sub",
        "type": "tool_call",
    }


async def _envelope(tool, call: dict) -> dict:
    """Invoke one task call and parse its ToolMessage content as JSON."""
    result = await tool.ainvoke(call)
    return json.loads(result.content)


def _read(call_id: str, path: str) -> dict:
    """One read_file proposal for a subagent's scripted model."""
    return {"name": "read_file", "args": {"path": path}, "id": call_id, "type": "tool_call"}


class RecordingModel(FakeMessagesListChatModel):
    """Scripted fake that also remembers every prompt it answered."""

    seen: list[list[BaseMessage]] = []

    def bind_tools(self, tools, **kwargs):  # the script drives responses
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen.append(list(messages))
        return super()._generate(messages, stop, run_manager, **kwargs)


class HangingModel(BaseChatModel):
    """Never yields a chunk: exercises the wall-clock timeout path."""

    @property
    def _llm_type(self) -> str:
        return "hanging"

    def bind_tools(self, tools, **kwargs):  # no tools matter to a hang
        return self

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        await asyncio.get_running_loop().create_future()
        yield ChatGenerationChunk(message=AIMessageChunk(content="never"))

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise AssertionError("a hanging model is only ever streamed")


class GatedModel(BaseChatModel):
    """Streams one final reply only after the test opens the gate.

    The shared tracker counts concurrent model calls so the semaphore
    cap is observable: while the gate is closed, every subagent inside
    the cap is parked in its model call.
    """

    tracker: Any  # shared by reference: pydantic must not copy the counters
    gate: Any

    @property
    def _llm_type(self) -> str:
        return "gated"

    def bind_tools(self, tools, **kwargs):  # the gate drives responses
        return self

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        self.tracker["active"] += 1
        self.tracker["max"] = max(self.tracker["max"], self.tracker["active"])
        try:
            await asyncio.wait_for(self.gate.wait(), timeout=10.0)
        finally:
            self.tracker["active"] -= 1
        yield ChatGenerationChunk(message=AIMessageChunk(content="gate open, done"))

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise AssertionError("a gated model is only ever streamed")


def _write_workspace(tmp_path) -> None:
    (tmp_path / "notes.txt").write_text("line one\nanswer here\n", encoding="utf-8")


async def test_conclusion_envelope(tmp_path):
    _write_workspace(tmp_path)
    model = RecordingModel(
        responses=[
            AIMessage("", tool_calls=[_read("sub_1", "notes.txt")]),
            AIMessage(
                "The answer is at notes.txt:2.",
                usage_metadata={"input_tokens": 20, "output_tokens": 4, "total_tokens": 24},
            ),
        ],
        seen=[],
    )
    tool = make_task_tool(model, tmp_path)
    envelope = await _envelope(tool, _call("find where the answer lives"))
    assert envelope["status"] == "completed"
    assert "notes.txt:2" in envelope["conclusion"]
    assert envelope["rounds_used"] == 1
    assert envelope["usage"]["total_tokens"] == 24
    assert "notes.txt" in envelope["files_consulted"]
    assert envelope["subagent_id"].startswith("subagent-")
    assert envelope["conclusion_truncated"] is False
    assert envelope["files_consulted_truncated"] is False


async def test_sensitive_key_denied_inside_subagent(tmp_path):
    """Read-only does not mean read-anything: the key-material deny layer
    the permission engine enforces in every mode holds inside a subagent
    too, and the refused read never lands in files_consulted."""
    (tmp_path / ".ssh").mkdir()
    (tmp_path / ".ssh" / "id_rsa").write_text("PRIVATE", encoding="utf-8")
    model = RecordingModel(
        responses=[
            AIMessage("", tool_calls=[_read("sub_k", ".ssh/id_rsa")]),
            AIMessage("key material is off limits; nothing read"),
        ],
        seen=[],
    )
    tool = make_task_tool(model, tmp_path)
    envelope = await _envelope(tool, _call("read the deploy key"))
    assert envelope["status"] == "completed"
    assert envelope["files_consulted"] == []
    assert any(
        "sensitive:key-material" in str(getattr(m, "content", ""))
        for prompt in model.seen[1:]
        for m in prompt
    )


async def test_read_only_enforcement(tmp_path):
    model = RecordingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"path": "x.txt", "content": "no"},
                        "id": "sub_w",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage("cannot write here; reporting instead"),
        ],
        seen=[],
    )
    tool = make_task_tool(model, tmp_path)
    envelope = await _envelope(tool, _call("try to write a file"))
    assert envelope["status"] == "completed"
    assert not (tmp_path / "x.txt").exists()
    # the refusal reached the subagent's own model as a structured error
    assert any(
        "PERMISSION_DENIED" in str(getattr(m, "content", ""))
        for prompt in model.seen[1:]
        for m in prompt
    )
    # the restricted toolset cannot express a write or command tool at all
    assert set(SUBAGENT_TOOL_CATALOG) == {
        "read_file",
        "list_files",
        "search_text",
        "glob_files",
        "git_status",
        "git_diff",
    }


async def test_round_budget_stops_subagent(tmp_path):
    _write_workspace(tmp_path)
    model = RecordingModel(
        responses=[
            AIMessage("", tool_calls=[_read(f"sub_{i}", "notes.txt")]) for i in range(3)
        ],
        seen=[],
    )
    tool = make_task_tool(model, tmp_path)
    envelope = await _envelope(tool, _call("keep reading", max_rounds=3))
    assert envelope["status"] == "budget_stopped"
    assert envelope["rounds_used"] == 3
    assert "tool-round budget" in envelope["conclusion"]


async def test_spend_budget_check_stops_subagent(tmp_path):
    _write_workspace(tmp_path)
    model = RecordingModel(
        responses=[
            AIMessage("", tool_calls=[_read("sub_1", "notes.txt")]),
            AIMessage("interim report"),
        ],
        seen=[],
    )

    def _spent() -> dict:
        return {
            "run_usage": {"input_tokens": 5, "output_tokens": 5, "total_tokens": 10},
            "thread_total_tokens": 100,
            "thread_total_cost_usd": None,
            "max_total_tokens": 100,
            "max_cost_usd": None,
        }

    tool = make_task_tool(model, tmp_path, budget_check=_spent)
    envelope = await _envelope(tool, _call("read once"))
    assert envelope["status"] == "budget_stopped"
    assert envelope["rounds_used"] == 1
    assert "token/cost budget" in envelope["conclusion"]


async def test_timeout_returns_timeout_envelope(tmp_path, monkeypatch):
    monkeypatch.setattr(subagent_module, "TASK_TIMEOUT_S", 0.1)
    tool = make_task_tool(HangingModel(), tmp_path)
    envelope = await _envelope(tool, _call("hang forever"))
    assert envelope["status"] == "timeout"
    assert envelope["rounds_used"] == 0
    assert "wall clock" in envelope["conclusion"]


async def test_tools_whitelist_rejects_write_web_and_empty(tmp_path):
    tool = make_task_tool(RecordingModel(responses=[], seen=[]), tmp_path)
    for bad in (["write_file"], ["web_search"], ["run_command"], ["task"], []):
        payload = await _envelope(tool, _call("survey", tools=bad))
        assert payload["error"]["code"] == "INVALID_ARGUMENT", bad


async def test_semaphore_caps_concurrency_at_two(tmp_path):
    tracker = {"active": 0, "max": 0}
    gate = asyncio.Event()
    tool = make_task_tool(GatedModel(tracker=tracker, gate=gate), tmp_path)

    async def _dispatch(index: int) -> dict:
        return await _envelope(tool, _call(f"goal {index}"))

    tasks = [asyncio.create_task(_dispatch(index)) for index in range(4)]
    for _ in range(500):  # up to five seconds for the first wave to park
        if tracker["max"] >= 2:
            break
        await asyncio.sleep(0.01)
    gate.set()
    envelopes = await asyncio.gather(*tasks)
    assert tracker["max"] == 2
    assert [e["status"] for e in envelopes] == ["completed"] * 4


async def test_wide_batch_degrades_within_one_ceiling(tmp_path, monkeypatch):
    """A batch wider than the semaphore cap still returns one envelope
    per call inside a single wall-clock ceiling: the timeout wraps the
    semaphore, so each dispatch's budget starts immediately and queued
    subagents come back as timeout envelopes instead of stacking whole
    ceilings of queue time past the executor node's own attempt limit
    (with the semaphore outside, five gated calls would need three waves
    and trip this assertion)."""
    monkeypatch.setattr(subagent_module, "TASK_TIMEOUT_S", 0.5)
    tracker = {"active": 0, "max": 0}
    gate = asyncio.Event()  # never opened: every entrant parks until cut
    tool = make_task_tool(GatedModel(tracker=tracker, gate=gate), tmp_path)

    async def _dispatch(index: int) -> dict:
        return await _envelope(tool, _call(f"goal {index}"))

    started = time.perf_counter()
    envelopes = await asyncio.gather(*(_dispatch(index) for index in range(5)))
    elapsed = time.perf_counter() - started
    assert tracker["max"] == 2  # the cap still holds inside the ceiling
    assert [e["status"] for e in envelopes] == ["timeout"] * 5
    assert "wall clock" in envelopes[-1]["conclusion"]
    # one ceiling's worth of wall clock, not ceil(5/2) of them (1.5s)
    assert elapsed < 2 * subagent_module.TASK_TIMEOUT_S


def test_annotate_replayed_conclusion_stamps_history():
    """The replay stamp marks a recorded conclusion as a snapshot of the
    crashed run and leaves everything that is not a conclusion envelope
    untouched."""
    recorded = json.dumps(
        {
            "subagent_id": "subagent-x",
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
    stamped = json.loads(annotate_replayed_conclusion(recorded))
    assert stamped["replayed"] is True
    assert "snapshot" in stamped["note"]
    assert stamped["conclusion"] == "README.md:1 says 'alkaid demo readme'"
    assert stamped["status"] == "completed"  # the record's own facts stay
    # error envelopes and unparseable content pass through unchanged:
    # annotation must never invent a result
    error_payload = json.dumps({"error": {"code": "INVALID_ARGUMENT"}})
    assert annotate_replayed_conclusion(error_payload) == error_payload
    assert annotate_replayed_conclusion("not json") == "not json"
