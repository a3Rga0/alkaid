"""Graph-level tests for the terminal task tools (scripted model, real processes).

The model proposes task_start -> task_output -> task_stop by reading the
live conversation (the task_id the previous result reported is the one
the next call targets), the permission gate rules on each proposal, and
the executor's intent journal decides what a replay may do: an unfinished
claim is refused as uncertain with no process spawned, a recorded outcome
is reused verbatim with no re-run.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from alkaid.agent.graph import RECURSION_LIMIT, build_agent
from alkaid.permissions.policy import PermissionPolicy
from alkaid.runtime.storage import SqliteIntentLedger, TerminalTaskStore
from alkaid.runtime.tasks import TerminalTaskManager
from fakes import FakeToolCallingModel

pytestmark = pytest.mark.skipif(os.name != "nt", reason="terminal tasks target PowerShell")

LONG_RUNNING = "Write-Output 'hi'; Start-Sleep -Seconds 25"
START_ARGS = {"command": LONG_RUNNING, "name": "demo"}


class TaskScriptModel(FakeToolCallingModel):
    """Drives start -> output -> stop by inspecting the conversation.

    Each turn looks at the last message, so the script needs no
    foreknowledge of the uuid the manager hands out: the task_start
    result's task_id is parsed and targeted by the next call.
    """

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        last = messages[-1]
        if isinstance(last, HumanMessage):
            return self._tool_call("call_s", "task_start", START_ARGS)
        if isinstance(last, ToolMessage) and last.status == "success":
            if last.name == "task_start":
                task_id = json.loads(last.content)["task_id"]
                return self._tool_call(
                    "call_o", "task_output", {"task_id": task_id, "stream": "combined"}
                )
            if last.name == "task_output":
                task_id = json.loads(last.content)["task_id"]
                return self._tool_call("call_x", "task_stop", {"task_id": task_id})
        # a task_stop result, any error, or anything unexpected ends the run
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage("terminal task cycle complete"))]
        )

    @staticmethod
    def _tool_call(call_id: str, name: str, args: dict) -> ChatResult:
        call = {"name": name, "args": args, "id": call_id, "type": "tool_call"}
        return ChatResult(generations=[ChatGeneration(message=AIMessage("", tool_calls=[call]))])


def _config(thread: str) -> dict:
    return {
        "recursion_limit": RECURSION_LIMIT,
        "configurable": {"thread_id": thread},
    }


async def test_start_output_stop_round_trip(workspace: Path, tmp_path: Path):
    """Under yolo the three calls succeed and the row ends stopped."""
    db = tmp_path / "graph-tasks.db"
    manager = TerminalTaskManager(TerminalTaskStore(db))
    ledger = SqliteIntentLedger(tmp_path / "ledger.db")
    try:
        graph = build_agent(
            TaskScriptModel(responses=[]),
            workspace,
            policy=PermissionPolicy(mode="yolo"),
            ledger=ledger,
            terminals=manager,
        )
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="run the demo task")]},
            _config(f"t-term-{uuid.uuid4().hex}"),
        )
        tool_messages = {
            m.tool_call_id: m for m in result["messages"] if isinstance(m, ToolMessage)
        }
        assert set(tool_messages) == {"call_s", "call_o", "call_x"}
        assert all(m.status == "success" for m in tool_messages.values())

        start_payload = json.loads(tool_messages["call_s"].content)
        task_id = start_payload["task_id"]
        assert start_payload["status"] == "running"
        assert start_payload["command"] == LONG_RUNNING

        output_payload = json.loads(tool_messages["call_o"].content)
        assert output_payload["task_id"] == task_id
        assert isinstance(output_payload["output"], str)

        stop_payload = json.loads(tool_messages["call_x"].content)
        assert stop_payload["status"] == "stopped"

        row = manager.snapshot(task_id)
        assert row is not None and row.status == "stopped"
        verify = TerminalTaskStore(db)
        try:
            persisted = verify.get(task_id)
            assert persisted is not None and persisted.status == "stopped"
        finally:
            verify.close()
    finally:
        await manager.aclose()
        ledger.close()


async def test_preclaimed_start_is_refused_as_uncertain_and_never_spawns(
    workspace: Path, tmp_path: Path
):
    """A journal row still running (a crashed predecessor's claim) makes
    the replay an honest refusal: no new process, no store row."""
    db = tmp_path / "uncertain-tasks.db"
    manager = TerminalTaskManager(TerminalTaskStore(db))
    ledger = SqliteIntentLedger(tmp_path / "ledger.db")
    try:
        thread = f"t-unc-{uuid.uuid4().hex}"
        ledger.enter(thread, "call_s", "task_start", START_ARGS)  # claim, no outcome
        model = FakeToolCallingModel(
            responses=[
                AIMessage(
                    "",
                    tool_calls=[
                        {"name": "task_start", "args": START_ARGS, "id": "call_s", "type": "tool_call"}
                    ],
                ),
                AIMessage("the start was uncertain, I will not retry it"),
            ]
        )
        graph = build_agent(
            model, workspace, policy=PermissionPolicy(mode="yolo"), ledger=ledger, terminals=manager
        )
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="run it")]}, _config(thread)
        )
        tool_message = next(
            m for m in result["messages"] if isinstance(m, ToolMessage)
        )
        assert tool_message.tool_call_id == "call_s"
        assert tool_message.status == "error"
        assert "EXECUTION_UNCERTAIN" in tool_message.content

        assert manager.list_tasks(str(Path(workspace).resolve())) == []
        verify = TerminalTaskStore(db)
        try:
            assert verify.list_all() == []  # nothing was spawned
        finally:
            verify.close()
    finally:
        await manager.aclose()
        ledger.close()


async def test_recorded_start_is_reused_without_respawning(workspace: Path, tmp_path: Path):
    """A journal row with a recorded outcome replays it, stamped as history:
    the same facts return with "replayed": true (the recorded status
    describes the past, not a live observation) and no second process
    appears."""
    db = tmp_path / "reuse-tasks.db"
    manager = TerminalTaskManager(TerminalTaskStore(db))
    ledger = SqliteIntentLedger(tmp_path / "ledger.db")
    try:
        thread = f"t-reuse-{uuid.uuid4().hex}"
        recorded = json.dumps(
            {
                "task_id": "previously-started",
                "name": "demo",
                "command": LONG_RUNNING,
                "pid": 1234,
                "status": "running",
                "started_at": 1000.0,
            }
        )
        ledger.enter(thread, "call_s", "task_start", START_ARGS)
        ledger.done(thread, "call_s", recorded)
        model = FakeToolCallingModel(
            responses=[
                AIMessage(
                    "",
                    tool_calls=[
                        {"name": "task_start", "args": START_ARGS, "id": "call_s", "type": "tool_call"}
                    ],
                ),
                AIMessage("the task was already started earlier"),
            ]
        )
        graph = build_agent(
            model, workspace, policy=PermissionPolicy(mode="yolo"), ledger=ledger, terminals=manager
        )
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="run it")]}, _config(thread)
        )
        tool_message = next(
            m for m in result["messages"] if isinstance(m, ToolMessage)
        )
        assert tool_message.tool_call_id == "call_s"
        assert tool_message.status == "success"
        payload = json.loads(tool_message.content)
        assert payload["task_id"] == "previously-started"  # the recorded facts
        assert payload["status"] == "running"
        assert payload["replayed"] is True  # ...but disclosed as history
        assert "task_list" in payload["note"]

        assert manager.list_tasks(str(Path(workspace).resolve())) == []
        verify = TerminalTaskStore(db)
        try:
            assert verify.list_all() == []  # the spawn count did not grow
        finally:
            verify.close()
    finally:
        await manager.aclose()
        ledger.close()
