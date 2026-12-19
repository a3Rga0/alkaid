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
import sys
import time
from collections.abc import Callable
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from alkaid.agent.graph import RECURSION_LIMIT, build_agent
from alkaid.agent.model import build_chat_model
from alkaid.config import get_settings
from alkaid.permissions.policy import PermissionMode, PermissionPolicy
from alkaid.runlog import ev, setup_logging
from alkaid.tools.file_edit import FILE_EDIT_TOOL_NAMES

log = logging.getLogger("alkaid.run_once")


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
    exactly what changed on disk.
    """
    lines: list[str] = []
    for msg in messages:
        if isinstance(msg, AIMessage):
            if msg.tool_calls:
                for call in msg.tool_calls:
                    args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
                    lines.append(f"{node}: tool_call {call['name']}({args}) id={call['id']}")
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
                lines.append(f"{node}: {msg.name} id={msg.tool_call_id} {summary}")
                if msg.name in FILE_EDIT_TOOL_NAMES:
                    lines.extend(_diff_lines(content))
        else:
            lines.append(f"{node}: {type(msg).__name__}")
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
    """
    settings = get_settings()
    root = workspace or settings.workspace
    chat_model = model if model is not None else build_chat_model(settings)
    effective_policy = policy if policy is not None else PermissionPolicy.from_file(permission_mode)
    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1_000_000:06d}"
    graph = build_agent(
        chat_model,
        root,
        policy=effective_policy,
        ask_interrupts=approval_prompt is not None,
    )
    config = {
        "recursion_limit": recursion_limit,
        "configurable": {"thread_id": thread_id or f"run_once-{stamp}"},
    }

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
        thread_id=config["configurable"]["thread_id"],
    )
    trace: list[str] = []
    message_count = 0
    final_state: dict | None = None
    started = time.perf_counter()
    try:
        resume_input: dict | Command = {"messages": [HumanMessage(content=task)]}
        approval_rounds = 0
        while True:
            interrupted: list[dict] = []
            stream = graph.astream(resume_input, config, stream_mode=["updates", "values"])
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
                    message_count += len(new_messages)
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
                break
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
            resume_input = Command(resume={"decisions": decisions})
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

    Exit codes: 0 success, 1 run failure, 2 usage error (bad workspace).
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
        help="Checkpoint thread id; checkpoints live in memory for this "
        "process only, so reuse labels the checkpoint within one process.",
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
            )
        )
    except GraphRecursionError:
        print(
            f"run aborted: recursion limit reached without a final answer (see {logfile})",
            file=sys.stderr,
        )
        return 1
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
