"""Run a single task through the agent graph from the command line.

Usage::

    uv run python -m alkaid.agent.run_once "Read README.md and summarize it"

The graph is streamed one update per superstep; each step prints a trace
line (node name, proposed tool calls with ids, tool results with status,
message count so far) and is also written as a structured JSON event to a
log file under logs/. Successful file edits echo their unified diff into
the trace. The final assistant message is printed at the end.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sqlite3
import sys
import time
from collections.abc import Callable
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from alkaid.agent.graph import RECURSION_LIMIT, build_agent
from alkaid.agent.model import build_chat_model
from alkaid.agent.todo import TODO_TOOL_NAME
from alkaid.config import get_settings
from alkaid.permissions.policy import PermissionMode, PermissionPolicy
from alkaid.runlog import ev, setup_logging
from alkaid.runtime.storage import (
    BridgeSqliteSaver,
    SqliteIntentLedger,
    ThreadRegistry,
)
from alkaid.tools.file_edit import FILE_EDIT_TOOL_NAMES

log = logging.getLogger("alkaid.run_once")


class WorkspaceMismatchError(ValueError):
    """A thread was resumed inside a workspace other than its own.

    Subclasses ValueError so callers that only care about "the run was
    refused" can keep catching that, while the CLI boundary can single
    this refusal out as a usage error instead of a run failure.
    """


def _log_approval_resumed(decisions: list[dict]) -> None:
    """Emit the approval.resumed audit event for one answered batch."""
    ev(
        log,
        "approval.resumed",
        decisions=[
            {
                "tool_call_id": d.get("tool_call_id"),
                "decision": d.get("decision"),
                "remember": bool(d.get("remember")),
            }
            for d in decisions
            if isinstance(d, dict)
        ],
    )


def _content_text(content: object) -> str:
    """Best-effort plain text from message content.

    Content is a str for simple replies; providers may send a list of
    content blocks;
    join their text parts instead of printing a Python repr.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        ]
        if parts:
            return "".join(parts)
    return str(content)


def _diff_lines(content: str) -> list[str]:
    """Diff lines from a successful edit-tool envelope, if any parse cleanly."""
    try:
        payload = json.loads(content)
    except (TypeError, ValueError):
        return []
    if not isinstance(payload, dict) or not payload.get("diff"):
        return []
    return list(payload["diff"].split("\n"))


def _trace_lines(node: str, messages: list[BaseMessage]) -> list[str]:
    """Human-readable trace lines for one superstep update.

    Successful file edits additionally echo the unified diff from their
    result envelope, one trace line per diff line, so a terminal run shows
    exactly what changed on disk. Compaction removals are summarized as
    one line (they are bookkeeping, not conversation), the budget-stop
    report and the task list get readable one-liners of their own.
    """
    lines: list[str] = []
    dropped = 0
    for msg in messages:
        if isinstance(msg, RemoveMessage):
            dropped += 1
            continue
        if isinstance(msg, AIMessage):
            if msg.tool_calls:
                for call in msg.tool_calls:
                    args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
                    lines.append(f"{node}: tool_call {call['name']}({args}) id={call['id']}")
            elif msg.additional_kwargs.get("run_termination") == "budget":
                lines.append(
                    f"{node}: budget stop report ({len(_content_text(msg.content))} chars)"
                )
            else:
                lines.append(f"{node}: text ({len(_content_text(msg.content))} chars)")
        elif isinstance(msg, ToolMessage):
            content = _content_text(msg.content)
            if msg.status == "error":
                lines.append(
                    f"{node}: {msg.name} id={msg.tool_call_id} status=error error={content[:120]}"
                )
            else:
                summary = f"status={msg.status} ({len(content)} chars)"
                if msg.name == TODO_TOOL_NAME:
                    try:
                        todos = json.loads(content).get("todos") or []
                    except ValueError:
                        todos = []
                    statuses = ", ".join(str(t.get("status", "?")) for t in todos)
                    summary = f"status=success todos={len(todos)} [{statuses}]"
                lines.append(f"{node}: {msg.name} id={msg.tool_call_id} {summary}")
                if msg.name in FILE_EDIT_TOOL_NAMES:
                    lines.extend(_diff_lines(content))
        elif isinstance(msg, SystemMessage):
            lines.append(f"{node}: system note ({len(_content_text(msg.content))} chars)")
        else:
            lines.append(f"{node}: {type(msg).__name__}")
    if dropped:
        lines.append(f"{node}: compacted history (dropped {dropped} messages)")
    return lines


async def run_task(
    task: str,
    workspace: str | None = None,
    model: BaseChatModel | None = None,
    recursion_limit: int = RECURSION_LIMIT,
    echo: Callable[[str], None] | None = None,
    permission_mode: PermissionMode = "default",
    policy: PermissionPolicy | None = None,
    thread_id: str | None = None,
    approval_prompt: Callable[[list[dict]], list[dict]] | None = None,
    db_path: str | Path | None = None,
) -> dict:
    """Run one task to completion and return {messages, trace, duration_s}.

    The final state comes from the last "values" chunk of the stream.
    ``echo`` (if given) receives each trace line as it is produced. The
    permission mode selects how boldly tools may run; an explicit
    ``policy`` overrides it (tests inject theirs that way). The graph is
    checkpointed under ``thread_id`` (generated when omitted). When
    ``approval_prompt`` is given, a call that needs approval pauses the
    graph with one interrupt; the prompt receives the interrupt payloads
    and returns one decision per asked call, and the run resumes. Without
    it, approval-needing calls are refused with a reason.

    ``db_path`` switches the run from in-memory to durable: checkpoints,
    the intent journal, and the session registry all live in that SQLite
    file, so the thread survives process restarts. The run then resumes
    whatever state the thread is in before submitting the task - a
    pending approval is answered first, an unfinished (crashed) run is
    replayed first - and refuses to resume a thread that belongs to a
    different workspace.
    """
    settings = get_settings()
    root = workspace or settings.workspace
    chat_model = model if model is not None else build_chat_model(settings)
    effective_policy = policy if policy is not None else PermissionPolicy.from_file(permission_mode)
    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1_000_000:06d}"
    config = {
        "recursion_limit": recursion_limit,
        "configurable": {"thread_id": thread_id or f"run_once-{stamp}"},
    }
    tid = config["configurable"]["thread_id"]

    registry: ThreadRegistry | None = None
    ledger: SqliteIntentLedger | None = None
    saver: BridgeSqliteSaver | None = None
    if db_path is not None:
        registry = ThreadRegistry(db_path)
        ledger = SqliteIntentLedger(db_path)
        saver = BridgeSqliteSaver(
            sqlite3.connect(str(db_path), check_same_thread=False)
        )

    trace: list[str] = []
    message_count = 0
    final_state: dict | None = None
    started = time.perf_counter()

    # Log the model actually in use, not the configured one: a caller may
    # inject a test double whose id differs from settings.
    model_id = getattr(chat_model, "model_name", None) or settings.model
    ev(
        log,
        "run.started",
        task=task,
        workspace=str(root),
        model=model_id,
        permission_mode=effective_policy.mode,
        thread_id=tid,
        db=str(db_path) if db_path is not None else None,
    )
    try:
        if registry is not None:
            workspace_key = str(Path(root).resolve())
            stored_workspace = registry.workspace_for(tid)
            if stored_workspace is not None and os.path.normcase(stored_workspace) != (
                os.path.normcase(workspace_key)
            ):
                raise WorkspaceMismatchError(
                    f"thread {tid!r} belongs to workspace {stored_workspace!r}; refusing "
                    f"to resume it inside workspace {workspace_key!r} - use the "
                    "original workspace or a fresh --thread id"
                )
            registry.register(
                tid,
                title=task.strip()[:80] or "(untitled task)",
                workspace=workspace_key,
            )
        graph = build_agent(
            chat_model,
            root,
            policy=effective_policy,
            ledger=ledger,
            checkpointer=saver,
            ask_interrupts=approval_prompt is not None,
        )

        # Decide what this process feeds the thread first: a pending
        # approval, the replay of an unfinished run, or the task itself.
        # Reads go through the checkpointer's sync path, which works for
        # every saver implementation.
        snapshot = graph.get_state(config)
        pending_approval = [
            intr
            for intr in snapshot.interrupts
            if isinstance(getattr(intr, "value", None), dict)
        ]
        task_input: dict = {"messages": [HumanMessage(content=task)]}
        inputs: list[dict | Command | None] = []
        if pending_approval and approval_prompt is not None:
            decisions = approval_prompt([intr.value for intr in pending_approval])
            _log_approval_resumed(decisions)
            inputs.append(Command(resume={"decisions": decisions}))
            inputs.append(task_input)
            ev(log, "run.resume", reason="approval_pending", thread_id=tid)
        elif pending_approval or snapshot.next:
            # No interactive approver, so the paused permission node
            # replays under the current policy: default-mode asks are
            # refused (nobody can answer), while a more permissive mode
            # may allow them on replay. A half-finished run replays its
            # interrupted node, where the journal decides what may
            # re-execute. Either way the task follows as the next turn.
            inputs.append(None)
            inputs.append(task_input)
            reason = "approval_pending_unanswered" if pending_approval else "unfinished_run"
            ev(log, "run.resume", reason=reason, thread_id=tid)
        else:
            inputs.append(task_input)

        approval_rounds = 0
        while inputs:
            resume_input = inputs.pop(0)
            interrupted: list[dict] = []
            # durability="sync" persists each superstep before the next
            # one starts, so a crash mid-node replays exactly that node
            # instead of losing the step to a background save.
            stream = graph.astream(
                resume_input, config, stream_mode=["updates", "values"], durability="sync"
            )
            async for mode, payload in stream:
                if mode == "values":
                    final_state = payload
                    continue
                for node, update in payload.items():
                    if node == "__interrupt__":
                        # The update is the interrupt objects themselves;
                        # each carries the approval payload as its value.
                        for intr in update or []:
                            if isinstance(getattr(intr, "value", None), dict):
                                interrupted.append(intr.value)
                        continue
                    new_messages = (update or {}).get("messages", [])
                    # Compaction removals are bookkeeping, not conversation:
                    # they get a trace summary line, not message numbers.
                    message_count += sum(
                        1 for m in new_messages if not isinstance(m, RemoveMessage)
                    )
                    step_lines = _trace_lines(node, new_messages)
                    for line in step_lines:
                        numbered = f"[{message_count}] {line}"
                        trace.append(numbered)
                        if echo is not None:
                            echo(numbered)
                    ev(
                        log,
                        "graph.update",
                        node=node,
                        message_count=message_count,
                        summary="; ".join(step_lines),
                    )
            if not interrupted or approval_prompt is None:
                continue
            # Each resume re-anchors the library's per-call step budget,
            # so the loop itself carries the run-wide bound: a model that
            # keeps re-proposing what an approver keeps denying must end,
            # not spin forever.
            approval_rounds += 1
            if approval_rounds > recursion_limit:
                raise GraphRecursionError(
                    f"approval rounds exceeded {recursion_limit}: the run was interrupted for "
                    "approval more times than the step budget allows"
                )
            decisions = approval_prompt(interrupted)
            _log_approval_resumed(decisions)
            inputs.insert(0, Command(resume={"decisions": decisions}))
        if registry is not None:
            registry.touch(tid)
    except Exception as e:
        duration = round(time.perf_counter() - started, 3)
        ev(
            log,
            "run.failed",
            error=f"{type(e).__name__}: {e}",
            message_count=message_count,
            duration_s=duration,
        )
        raise
    finally:
        if saver is not None:
            saver.close()
        if ledger is not None:
            ledger.close()
        if registry is not None:
            registry.close()
    duration = round(time.perf_counter() - started, 3)
    ev(log, "run.completed", message_count=message_count, duration_s=duration)

    messages = (final_state or {}).get("messages", [])
    return {"messages": messages, "trace": trace, "duration_s": duration}


def _terminal_approval(payloads: list[dict]) -> list[dict]:
    """Ask the human at the terminal, one decision per pending call.

    Enter and anything unrecognized default to deny: an unclear answer
    never becomes approval, and a closed stdin fails closed the same way
    instead of crashing the run.
    """
    calls = [call for payload in payloads for call in payload.get("calls", [])]
    decisions: list[dict] = []
    stdin_open = True
    for index, call in enumerate(calls, start=1):
        args = ", ".join(f"{k}={v!r}" for k, v in (call.get("args") or {}).items())
        print(f"\napproval needed ({index}/{len(calls)}): {call.get('tool')}({args})")
        print(f"  reason: {call.get('reason')}")
        if not stdin_open:
            decisions.append({"tool_call_id": call.get("tool_call_id"), "decision": "deny"})
            continue
        try:
            choice = input("[a]llow / [A]lways allow / [d]eny (anything else denies): ").strip()
        except EOFError:
            print("  stdin closed; denying the rest")
            stdin_open = False
            decisions.append({"tool_call_id": call.get("tool_call_id"), "decision": "deny"})
            continue
        if choice in ("a", "A"):
            remember = choice == "A"
            decisions.append(
                {
                    "tool_call_id": call.get("tool_call_id"),
                    "decision": "allow",
                    "remember": remember,
                }
            )
            print(f"  recorded: {'always allow' if remember else 'allow'}")
        else:
            decisions.append({"tool_call_id": call.get("tool_call_id"), "decision": "deny"})
            print("  recorded: deny")
    return decisions


def main(argv: list[str] | None = None) -> int:
    """CLI entry: parse arguments, install logging, run the task, exit.

    Exit codes: 0 success, 1 run failure, 2 usage error (bad workspace or
    database path).
    """
    # Windows: redirected stdout can default to the locale codec (e.g. gbk),
    # which cannot encode arbitrary model output; force UTF-8 with replacement
    # so printing the trace never crashes after the run has finished.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Run one task through the Alkaid agent graph.")
    parser.add_argument("task", help="Natural-language task for the agent.")
    parser.add_argument(
        "--workspace",
        default=None,
        help="Workspace root for file tools (default: ALKAI_WORKSPACE from settings).",
    )
    parser.add_argument(
        "--permission-mode",
        choices=["default", "accept-edits", "yolo"],
        default="default",
        help="How boldly tools may run: default asks approval for edits and "
        "commands, accept-edits allows file edits, and yolo allows everything "
        "except the shapes the dangerous-command guardrail refuses in every mode.",
    )
    parser.add_argument(
        "--yes-all",
        action="store_true",
        help="Alias for --permission-mode yolo (takes precedence when both are given).",
    )
    parser.add_argument(
        "--thread",
        default=None,
        help="Conversation thread id; threads persist across processes in "
        "the session database, so reusing an id continues that conversation "
        "(resuming a pending approval or an unfinished run if needed). Run "
        "one conversation at a time: concurrent runs on the same thread "
        "are not supported.",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="SQLite file for checkpoints, the intent journal, and the "
        "session registry (default: ALKAI_DB_PATH from settings).",
    )
    args = parser.parse_args(argv)

    try:
        root = Path(args.workspace or get_settings().workspace)
    except Exception as e:  # noqa: BLE001 - CLI boundary: report, don't traceback
        print(f"error: cannot load settings: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    if not root.is_dir():
        print(f"error: workspace {root} does not exist", file=sys.stderr)
        return 2
    db_path = args.db or get_settings().db_path
    if str(db_path) == ":memory:":
        # Three separate stores would each get a private empty database;
        # persistence that survives nothing is not what --db promises.
        print(
            "error: --db :memory: cannot back persistence - name a file path",
            file=sys.stderr,
        )
        return 2

    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1_000_000:06d}"
    logfile = Path("logs") / f"run_once-{stamp}.jsonl"
    setup_logging(logfile)
    # Third-party libraries emit INFO chatter (httpx request lines, client
    # notices) that has no place between this run's structured events.
    for noisy in ("httpx", "httpx2", "httpcore", "openai", "langchain", "langchain_openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # A terminal that cannot answer must not be asked: without a TTY the
    # run keeps the refuse-on-ask behavior instead of hanging on input.
    approval = _terminal_approval if sys.stdin.isatty() else None

    try:
        outcome = asyncio.run(
            run_task(
                args.task,
                workspace=str(root),
                echo=print,
                permission_mode="yolo" if args.yes_all else args.permission_mode,
                thread_id=args.thread,
                approval_prompt=approval,
                db_path=db_path,
            )
        )
    except GraphRecursionError:
        print(
            f"run aborted: recursion limit reached without a final answer (see {logfile})",
            file=sys.stderr,
        )
        return 1
    except WorkspaceMismatchError as e:
        # A usage-shaped refusal (resuming a thread inside a different
        # workspace): report it as usage guidance, not as a run failure.
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - CLI boundary: report, don't traceback
        print(f"run failed: {type(e).__name__}: {e} (see {logfile})", file=sys.stderr)
        return 1

    print(f"\n--- {len(outcome['trace'])} trace steps, {outcome['duration_s']}s, log: {logfile}")

    final = outcome["messages"][-1] if outcome["messages"] else None
    if isinstance(final, AIMessage):
        print(f"\nassistant:\n{_content_text(final.content).strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
