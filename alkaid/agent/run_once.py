"""Run a single task through the agent graph from the command line.

Usage::

    uv run python -m alkaid.agent.run_once "Read README.md and summarize it"

The run is driven by the shared runner: the graph is streamed one update
per superstep through the v2 multi-mode protocol and turned into run
events; this entry point renders those as the classic terminal trace
(node name, proposed tool calls with ids, tool results with status,
message count so far) and prints the final assistant message at the end.
Structured JSON events also land in a log file under logs/.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from collections.abc import Callable
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.errors import GraphRecursionError

from alkaid.agent.graph import RECURSION_LIMIT
from alkaid.agent.model import (
    build_chat_model,
    build_chat_model_chain,
    chain_model_limits,
    resolve_model_chain,
)
from alkaid.agent.runner import RunRunner, WorkspaceMismatchError
from alkaid.agent.trace import content_text
from alkaid.config import get_settings
from alkaid.permissions.policy import PermissionMode, PermissionPolicy
from alkaid.runlog import prune_log_dir, setup_logging

__all__ = [
    "WorkspaceMismatchError",
    "run_task",
    "main",
    "content_text",
]

log = logging.getLogger("alkaid.run_once")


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

    ``echo`` (if given) receives each trace line as it is produced. The
    permission mode selects how boldly tools may run; an explicit
    ``policy`` overrides it (tests inject theirs that way). The graph is
    checkpointed under ``thread_id`` (generated when omitted). When
    ``approval_prompt`` is given, a call that needs approval pauses the
    graph with one interrupt; the prompt receives the interrupt payloads
    and returns one decision per asked call, and the run resumes. Without
    it, approval-needing calls are refused with a reason.

    ``db_path`` switches the run from in-memory to durable: checkpoints,
    the intent journal, the session registry, and the run event store all
    live in that SQLite file, so the thread survives process restarts.
    The run then resumes whatever state the thread is in before
    submitting the task - a pending approval is answered first, an
    unfinished (crashed) run is replayed first - and refuses to resume a
    thread that belongs to a different workspace.

    Spend budgets are a server-side guard and are deliberately not
    enforced here: a durable run resolves the same profile chain the
    server would (model, fallback links, prices, and context limits
    alike), but no token or cost ceiling stops a CLI run.
    """
    runner = RunRunner(db_path)
    try:
        # The model resolves in this module's namespace so tests (and any
        # other embedder) keep one seam to inject a double through. A
        # durable run resolves the same profile chain the server would
        # (stored profiles and inline overrides over the environment), so
        # the CLI inherits fallback, pricing, and context limits without
        # its own wiring - a single-entry chain rides the fallback wrapper
        # too, for the runtime log a priced profile needs. An injected
        # model or an in-memory run keeps the plain path.
        chat_model = model
        model_limits = None
        if chat_model is None:
            if db_path is not None:
                from alkaid.runtime.storage import AppSettingsStore, ModelProfileStore

                profile_store = ModelProfileStore(db_path)
                try:
                    credentials = {
                        row["id"]: credentials_row
                        for row in profile_store.list()
                        if (credentials_row := profile_store.credentials(row["id"]))
                        is not None
                    }
                finally:
                    profile_store.close()
                settings_store = AppSettingsStore(db_path)
                try:
                    stored = settings_store.get_all()
                finally:
                    settings_store.close()
                inline = {
                    key: stored[key] for key in ("model", "base_url", "api_key")
                    if key in stored
                }
                chain = resolve_model_chain(
                    credentials, stored.get("model_profile"), get_settings(), inline=inline
                )
                chat_model = build_chat_model_chain(chain, builder=build_chat_model)
                model_limits = chain_model_limits(chain)
            else:
                chat_model = build_chat_model(get_settings())
        handle = await runner.start_run(
            task,
            thread_id=thread_id,
            model=chat_model,
            policy=policy,
            permission_mode=permission_mode,
            approval_prompt=approval_prompt,
            workspace=workspace,
            recursion_limit=recursion_limit,
            model_limits=model_limits,
            echo=echo,
        )
        outcome = await runner.wait(handle.run_id)
        return {
            "messages": outcome["messages"],
            "trace": outcome["trace"],
            "duration_s": outcome["duration_s"],
        }
    finally:
        await runner.aclose()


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
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")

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
        help="SQLite file for checkpoints, the intent journal, the session "
        "registry, and run events (default: ALKAI_DB_PATH from settings).",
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

    stamp_path = Path("logs")
    stamp_path.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1_000_000:06d}"
    logfile = stamp_path / f"run_once-{stamp}.jsonl"
    setup_logging(logfile)
    prune_log_dir(stamp_path)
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
        print(f"\nassistant:\n{content_text(final.content).strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
