"""Child-process driver for persistence tests.

Spawned as a fresh interpreter by the crash-recovery and thread-persistence
tests, so behavior under a real process boundary (and a hard kill) can be
asserted. Every phase runs the real agent graph against the given workspace
and session database; machine-readable facts land on stdout as KEY=value
lines, and the final message list is dumped to ``<workspace>/outcome.json``
for the spawning test to assert on.

Phases:

  crash  - run until the executor journal reaches --crash-point, then
           ``os._exit(1)`` (a hard kill: no unwinding, no closes)
  ask    - run until the approval interrupt and exit cleanly WITHOUT
           answering (the "process ended while approval was pending" shape)
  resume - a new process answers a pending approval with "allow" for every
           asked call and runs the thread to completion
  replay - a new process replays an unfinished (crashed) run with no input
           and records what the journal decided for each call
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import aiosqlite
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from alkaid.agent.graph import build_agent
from alkaid.permissions.policy import PermissionPolicy
from alkaid.runtime.storage import SqliteIntentLedger


class FakeBound(FakeMessagesListChatModel):
    """Accepts bind_tools as a no-op returning itself, like a bound model."""

    def bind_tools(self, tools, **kwargs):  # tools ignored: the script drives replies
        return self


def _call(call_id: str, name: str, **args: object) -> dict:
    """One scripted tool_call in the shape the executor consumes."""
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


class CrashLedger(SqliteIntentLedger):
    """The durable journal with a hard-kill injection at one protocol point.

    ``call_id`` limits the injection to one call of a batch; None means
    the first call that reaches the point.
    """

    def __init__(self, db_path: str, point: str, call_id: str | None) -> None:
        super().__init__(db_path)
        self.point = point
        self.call_id = call_id

    def _matches(self, tool_call_id: str) -> bool:
        return self.call_id is None or tool_call_id == self.call_id

    def _die(self) -> None:
        sys.stdout.flush()
        os._exit(1)

    def enter(self, thread_id: str, tool_call_id: str, tool_name: str, args: dict):
        if self.point == "before_enter" and self._matches(tool_call_id):
            self._die()
        outcome = super().enter(thread_id, tool_call_id, tool_name, args)
        if self.point == "after_enter" and self._matches(tool_call_id):
            self._die()
        return outcome

    def done(
        self,
        thread_id: str,
        tool_call_id: str,
        content,
        artifact=None,
        result_status: str = "success",
    ) -> None:
        super().done(thread_id, tool_call_id, content, artifact, result_status)
        if self.point == "after_done" and self._matches(tool_call_id):
            self._die()


async def _build(db: str, workspace: str, ledger: SqliteIntentLedger, ask: bool, model):
    saver = AsyncSqliteSaver(await aiosqlite.connect(db, timeout=10))
    mode = "default" if ask else "yolo"
    graph = build_agent(
        model,
        workspace,
        policy=PermissionPolicy(mode=mode),
        checkpointer=saver,
        ledger=ledger,
        ask_interrupts=ask,
    )
    return graph, saver


async def _write_outcome(graph, config: dict, workspace: str) -> None:
    """Dump the final message list for the spawning test to assert on."""
    snap = await graph.aget_state(config)
    dumped: list[dict] = []
    for msg in snap.values.get("messages", []):
        entry: dict = {"type": type(msg).__name__}
        for key in ("name", "tool_call_id", "status"):
            if getattr(msg, key, None) is not None:
                entry[key] = getattr(msg, key)
        if isinstance(msg, ToolMessage):
            entry["content"] = msg.content
        dumped.append(entry)
    (Path(workspace) / "outcome.json").write_text(
        json.dumps({"next": list(snap.next), "messages": dumped}, ensure_ascii=False),
        encoding="utf-8",
    )


async def _run_stream(graph, resume_input, config: dict) -> list[dict]:
    """Consume one astream pass; return the interrupt payloads it raised."""
    interrupted: list[dict] = []
    async for _node_or_payload in graph.astream(
        resume_input, config, stream_mode="updates", durability="sync"
    ):
        for node, update in _node_or_payload.items():
            if node == "__interrupt__":
                for intr in update or []:
                    if isinstance(getattr(intr, "value", None), dict):
                        interrupted.append(intr.value)
    return interrupted


async def _phase_crash(args: argparse.Namespace) -> None:
    config = {"recursion_limit": 40, "configurable": {"thread_id": args.thread}}
    ledger = CrashLedger(args.db, args.crash_point, args.crash_call)
    if args.crash_call is not None:
        # Both calls append first and sleep afterwards: each append lands
        # early and deterministically, while neither tool result returns
        # before the injected crash (call_a's sleep ends first, so its done
        # row commits while call_b is still sleeping - the mixed done /
        # running state the crash leaves behind is then fully ordered).
        # Separate files: two PowerShell processes appending to one file
        # can collide on the write lock, which would make the observable
        # itself racy.
        calls = [
            _call(
                "call_a",
                name="run_command",
                command="Add-Content -Path out-a.txt -Value a-line; Start-Sleep -Seconds 1",
            ),
            _call(
                "call_b",
                name="run_command",
                command="Add-Content -Path out-b.txt -Value b-line; Start-Sleep -Seconds 3",
            ),
        ]
    else:
        calls = [
            _call("call_c", name="run_command", command="Add-Content -Path out.txt -Value effect")
        ]
    model = FakeBound(responses=[AIMessage("", tool_calls=calls)])
    graph, saver = await _build(args.db, args.workspace, ledger, ask=False, model=model)
    await _run_stream(graph, {"messages": [HumanMessage(content="go")]}, config)
    await saver.conn.close()
    print("CRASH_MISSED=1")  # reachable only when the injection did not fire


async def _phase_ask(args: argparse.Namespace) -> None:
    config = {"recursion_limit": 40, "configurable": {"thread_id": args.thread}}
    ledger = SqliteIntentLedger(args.db)
    model = FakeBound(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    _call(
                        "call_w",
                        name="write_file",
                        path="approved.txt",
                        content="approved line\n",
                    )
                ],
            )
        ]
    )
    graph, saver = await _build(args.db, args.workspace, ledger, ask=True, model=model)
    payloads = await _run_stream(
        graph, {"messages": [HumanMessage(content="please write")]}, config
    )
    snap = await graph.aget_state(config)
    ids = [intr.id for task in snap.tasks for intr in task.interrupts]
    calls = [c["tool_call_id"] for p in payloads for c in p.get("calls", [])]
    print(f"INTERRUPT_ID={ids[0] if ids else ''}")
    print(f"PENDING_CALLS={','.join(calls)}")
    await saver.conn.close()


async def _phase_resume(args: argparse.Namespace) -> None:
    config = {"recursion_limit": 40, "configurable": {"thread_id": args.thread}}
    if args.crash_point is not None:
        ledger = CrashLedger(args.db, args.crash_point, args.crash_call)
    else:
        ledger = SqliteIntentLedger(args.db)
    model = FakeBound(responses=[AIMessage("resumed and finished")])
    graph, saver = await _build(args.db, args.workspace, ledger, ask=True, model=model)
    snap = await graph.aget_state(config)
    ids = [intr.id for task in snap.tasks for intr in task.interrupts]
    print(f"INTERRUPT_ID={ids[0] if ids else ''}")
    asked = [
        c["tool_call_id"]
        for intr in snap.interrupts
        if isinstance(intr.value, dict)
        for c in intr.value.get("calls", [])
    ]
    decisions = [
        {"tool_call_id": call_id, "decision": "allow", "remember": False}
        for call_id in asked
    ]
    await _run_stream(graph, Command(resume={"decisions": decisions}), config)
    await _write_outcome(graph, config, args.workspace)
    await saver.conn.close()


async def _phase_replay(args: argparse.Namespace) -> None:
    # No input at all: the pending node re-executes and the journal decides
    # what may run again.
    config = {"recursion_limit": 40, "configurable": {"thread_id": args.thread}}
    ledger = SqliteIntentLedger(args.db)
    model = FakeBound(responses=[AIMessage("resumed and finished")])
    graph, saver = await _build(args.db, args.workspace, ledger, ask=False, model=model)
    await _run_stream(graph, None, config)
    await _write_outcome(graph, config, args.workspace)
    await saver.conn.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase", required=True, choices=["crash", "ask", "resume", "replay"]
    )
    parser.add_argument("--db", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--thread", required=True)
    parser.add_argument(
        "--crash-point",
        default=None,
        choices=["before_enter", "after_enter", "after_done"],
    )
    parser.add_argument("--crash-call", default=None)
    args = parser.parse_args()
    phases = {
        "crash": _phase_crash,
        "ask": _phase_ask,
        "resume": _phase_resume,
        "replay": _phase_replay,
    }
    asyncio.run(phases[args.phase](args))


if __name__ == "__main__":
    main()
