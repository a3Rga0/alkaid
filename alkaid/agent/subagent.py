"""Read-only research subagents: the task tool that dispatches them.

One task call compiles a restricted agent graph around the same model the
main run uses and drives it to a conclusion. The restriction is
structural, not judicial: the subgraph's tool table holds only read-only
workspace tools, so writing, commands, memory, the web pair, and the task
tool itself do not exist in it - a proposal to use them is refused by the
executor as an unknown tool, whatever the policy would have said. The
subgraph keeps its state in a fresh in-memory saver that dies with the
call, asks nobody for approval (there is nobody to ask mid-run), and
stops on its own round budget or the shared spend budget.

The return value is a conclusion envelope: the subagent's final answer
(size-capped and truncated-with-disclosure), how many tool rounds it
used, which files it read, and what it spent. Intermediate file contents
never enter the main conversation - that is the point of delegating a
broad survey.

Progress reaches the main graph's stream as custom payloads tagged
``subagent.progress`` / ``subagent.completed``, written through the
stream writer of the graph whose executor node is running the tool. The
writer is captured before the nested stream starts, while the ambient
config still describes the outer graph. Consumers must ignore payload
kinds they do not know, so future payloads cannot break old replays.
Each progress payload carries the subagent's cumulative model spend so
the caller's budget gate sees delegated work while it is still in
flight, at round granularity - the same boundary the gate itself runs
on.

The restricted graph runs under a fresh default-mode permission policy,
not the driving run's: saved user rules and remembered approvals never
enter a subagent (nobody is there to answer an ask mid-run), while the
sensitive key-material layers hold as they do in every mode. The
concurrency semaphore is created per tool instance - the runner builds
one per run - so two simultaneously driven runs may dispatch up to two
subagents each; the cap bounds provider load per run, not per process.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any, Callable, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langgraph.config import get_stream_writer
from pydantic import BaseModel, Field

from alkaid.agent.events import SUBAGENT_COMPLETED, SUBAGENT_PROGRESS
from alkaid.agent.graph import RECURSION_LIMIT, BudgetCheck, build_agent
from alkaid.agent.prompts import SUBAGENT_SYSTEM_PROMPT
from alkaid.agent.trace import content_text
from alkaid.agent.usage import merge_usage
from alkaid.tools._cage import error_payload
from alkaid.tools.filesystem import make_filesystem_tools
from alkaid.tools.git_tools import make_git_tools

SUBAGENT_TOOL_NAME = "task"
"""The model-facing name of the dispatch tool this module builds."""

SUBAGENT_TOOL_CATALOG: tuple[str, ...] = (
    "read_file",
    "list_files",
    "search_text",
    "glob_files",
    "git_status",
    "git_diff",
)
"""Every tool name a subagent may run: the read-only filesystem tools and
the read-only git views. The web pair is deliberately absent - inside an
unattended subagent a web tool would face an approval nobody can answer,
so it is denied by construction and the tool's docstring says so."""

TASK_TIMEOUT_S = 240.0
"""Wall-clock ceiling for one subagent research run, counted from its
dispatch: the timeout wraps the concurrency semaphore, so a queued
subagent's ceiling keeps running down while it waits. Any batch, however
wide, therefore converges within about one ceiling of wall clock - late
entrants return a timeout envelope instead of stacking whole ceilings of
queue time - which keeps a wide batch under the executor node's own
600-second attempt budget. A timeout-cut round can leave the priced and
the counted spend out of step: the interrupted turn's cost reaches the
model's runtime cost log, but its usage_metadata never completes, so the
envelope's usage under-reports by at most one round."""

MAX_ROUNDS_DEFAULT = 8
"""Tool rounds a subagent may spend when the caller does not choose."""

MIN_ROUNDS = 1
MAX_ROUNDS = 12
"""Clamp for the caller-chosen round budget: enough for a real survey,
far under the recursion budget the restricted graph runs with."""

MAX_CONCLUSION_CHARS = 8000
"""The conclusion returns into the main conversation as one tool result;
past this size it is cut and the envelope discloses the cut, so a runaway
report cannot crowd out the conversation it reports into."""

MAX_FILES_REPORTED = 200
"""Cap on the files-consulted list; past it the envelope keeps the first
entries and flags the cut."""

MAX_PROGRESS_GOAL_CHARS = 200
"""Cap on the goal text each progress payload carries. Progress fires
once per tool round and persists forever, so an unbounded goal would
multiply its storage by the round count; the completed payload and the
conclusion envelope keep the full text, so only the live card's mid-run
header ever shows the cut."""

SUBAGENT_CONCURRENCY = 2
"""Subagent runs one task tool instance executes at once. A batch of task
calls still runs concurrently through the executor's gather; the
semaphore bounds how many of them hit the model at the same time, so a
wide batch queues in waves instead of multiplying provider load."""


class _TaskArgs(BaseModel):
    description: str = Field(
        description=(
            "self-contained research goal: the subagent sees only this text, "
            "the project instructions, and the workspace"
        )
    )
    max_rounds: int = Field(
        default=MAX_ROUNDS_DEFAULT,
        description=f"tool-round budget for the subagent, clamped {MIN_ROUNDS}-{MAX_ROUNDS}",
    )
    tools: list[str] = Field(
        default_factory=lambda: list(SUBAGENT_TOOL_CATALOG),
        description=(
            "read-only tools the subagent may use, as a subset of: "
            + ", ".join(SUBAGENT_TOOL_CATALOG)
        ),
    )


def _noop_writer(_payload: dict) -> None:
    """Stand-in for the stream writer outside a graph context."""


def _reported_paths(message: ToolMessage) -> list[str]:
    """Workspace-relative paths one successful read_file result names."""
    try:
        payload = json.loads(cast(str, message.content))
    except (TypeError, ValueError):
        return []
    if not isinstance(payload, dict):
        return []
    path = payload.get("path")
    return [path] if isinstance(path, str) and path else []


def annotate_replayed_conclusion(content: str) -> str:
    """Mark one persisted task conclusion envelope as a crash-replay reuse.

    A recovered run that re-executes a recorded task call gets the stored
    envelope verbatim; its ``status`` and ``conclusion`` describe the
    moment the record was written, which a model could otherwise cite as
    fresh findings. Stamping ``"replayed": true`` (and a note) keeps the
    honesty rule the task_start annotation set: the content is history,
    not a new investigation. Non-envelope or unparseable content passes
    through unchanged - annotation must never invent a result.
    """
    try:
        payload = json.loads(content)
    except (TypeError, ValueError):
        return content
    if not isinstance(payload, dict) or "subagent_id" not in payload:
        return content
    payload["replayed"] = True
    payload.setdefault(
        "note",
        "recorded conclusion replayed after a crash; it is a snapshot from "
        "when the subagent ran, not a fresh investigation - dispatch a new "
        "task if you need current facts",
    )
    return json.dumps(payload, ensure_ascii=False)


def make_task_tool(
    model: BaseChatModel,
    workspace: str | Path,
    *,
    budget_check: BudgetCheck | None = None,
) -> StructuredTool:
    """Build the task tool bound to one model and workspace.

    ``model`` is the same instance (or fallback chain) the main run uses:
    the restricted graph binds its own tools onto it, so a fallback switch
    inside a subagent advances the very chain the run reports, and the
    subagent's spend lands in the same runtime log. ``budget_check`` is
    the caller's spend ceiling probe, shared with the main graph so a
    subagent stops at the same budget line the main run would.
    """
    workspace_path = Path(workspace).resolve()
    catalog: dict[str, Any] = {}
    for tool in (*make_filesystem_tools(workspace_path), *make_git_tools(workspace_path)):
        if tool.name in SUBAGENT_TOOL_CATALOG:
            catalog[tool.name] = tool
    concurrency = asyncio.Semaphore(SUBAGENT_CONCURRENCY)

    async def run_subagent(
        description: str = "",
        max_rounds: int = MAX_ROUNDS_DEFAULT,
        tools: list[str] | None = None,
    ) -> str:
        """Dispatch one read-only research subagent and return its conclusion.

        See the task tool's model-facing description for the argument and
        envelope contract; this body implements the mechanism: validate
        the whitelist, compile the restricted graph, drive it under the
        wall-clock ceiling, and report the conclusion envelope.
        """
        if not description.strip():
            return error_payload(
                "INVALID_ARGUMENT", "description must state the research goal"
            )
        names: list[str] = []
        for name in tools if tools is not None else list(SUBAGENT_TOOL_CATALOG):
            if name not in SUBAGENT_TOOL_CATALOG:
                return error_payload(
                    "INVALID_ARGUMENT",
                    f"tool {name!r} is not available to a subagent; allowed: "
                    + ", ".join(SUBAGENT_TOOL_CATALOG),
                )
            if name not in names:
                names.append(name)
        if not names:
            return error_payload(
                "INVALID_ARGUMENT",
                "tools must name at least one of: " + ", ".join(SUBAGENT_TOOL_CATALOG),
            )
        rounds_cap = max(MIN_ROUNDS, min(MAX_ROUNDS, int(max_rounds)))
        subagent_id = f"subagent-{uuid.uuid4().hex[:12]}"
        started = time.perf_counter()
        # Captured before the nested stream starts: the writer belongs to
        # the outer graph whose executor node is running this tool, and
        # once the nested astream begins the ambient config describes the
        # subgraph instead. Outside a graph runtime (a direct tool call in
        # a test, say) no writer exists and progress simply goes nowhere.
        try:
            writer: Callable[[dict], None] = get_stream_writer()
        except Exception:  # noqa: BLE001 - absence of a writer is not an error
            writer = _noop_writer
        rounds_used = 0
        usage_total: dict | None = None
        files: list[str] = []
        seen_files: set[str] = set()
        files_truncated = False
        final_messages: list[BaseMessage] = []
        status = "error"
        conclusion = ""
        try:
            subgraph = build_agent(
                model,
                workspace_path,
                tools=[catalog[name] for name in names],
                system_prompt=SUBAGENT_SYSTEM_PROMPT,
                max_tool_rounds=rounds_cap,
                budget_check=budget_check,
            )
            # The timeout wraps the semaphore, not the other way round:
            # the ceiling starts at dispatch, so a subagent queued behind
            # the cap returns a timeout envelope the moment its already-
            # spent budget comes up, and a wide batch converges within
            # one ceiling instead of stacking queue time past the
            # executor node's own attempt budget.
            async with asyncio.timeout(TASK_TIMEOUT_S), concurrency:
                config: RunnableConfig = {
                    "recursion_limit": RECURSION_LIMIT,
                    "configurable": {"thread_id": subagent_id},
                }
                async for part in subgraph.astream(
                    {"messages": [HumanMessage(content=description)]},
                    config,
                    stream_mode=["updates", "values"],
                    version="v2",
                    durability="sync",
                ):
                    if part["type"] == "values":
                        messages = part["data"].get("messages")
                        if messages:
                            final_messages = list(messages)
                        continue
                    # Outside the values branch a part carries the
                    # node -> update mapping; the declared union also covers
                    # stream modes this call never requests.
                    for node, update in cast(dict[str, Any], part["data"]).items():
                        if node.startswith("__"):
                            continue
                        batch = (update or {}).get("messages") or []
                        ran_tools = False
                        called: set[str] = set()
                        for message in batch:
                            if isinstance(message, AIMessage):
                                meta = getattr(message, "usage_metadata", None)
                                if isinstance(meta, dict):
                                    usage_total = merge_usage(usage_total, dict(meta))
                            elif isinstance(message, ToolMessage):
                                ran_tools = True
                                called.add(message.name or "?")
                                if (
                                    message.name == "read_file"
                                    and message.status != "error"
                                ):
                                    for path in _reported_paths(message):
                                        if path in seen_files:
                                            continue
                                        seen_files.add(path)
                                        if len(files) < MAX_FILES_REPORTED:
                                            files.append(path)
                                        else:
                                            files_truncated = True
                        if node == "executor" and ran_tools:
                            rounds_used += 1
                            # The spend figure is snapshotted, not referenced:
                            # the accumulator dict keeps mutating as later
                            # turns merge into it, and the consumer of this
                            # payload may read it long after this round.
                            spend_snapshot = (
                                {
                                    key: dict(value) if isinstance(value, dict) else value
                                    for key, value in usage_total.items()
                                }
                                if usage_total is not None
                                else None
                            )
                            writer(
                                {
                                    "kind": SUBAGENT_PROGRESS,
                                    "subagent_id": subagent_id,
                                    "goal": description[:MAX_PROGRESS_GOAL_CHARS],
                                    "round": rounds_used,
                                    "max_rounds": rounds_cap,
                                    "detail": ", ".join(sorted(called)) or "no tools",
                                    # The cumulative spend rides every round so
                                    # the caller's budget gate sees delegated
                                    # work in flight: the payload flows to the
                                    # consumer while this executor node is
                                    # still running, so the subagent's own
                                    # next-round gate reads its spend too.
                                    "usage_total": spend_snapshot,
                                }
                            )
        except TimeoutError:
            status = "timeout"
            conclusion = (
                f"stopped at the {TASK_TIMEOUT_S:g}s wall clock before finishing; "
                f"work completed: {rounds_used} tool round(s)"
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - the envelope reports, never kills the run
            status = "error"
            conclusion = f"the subagent failed: {type(exc).__name__}: {exc}"
        else:
            last_reply = next(
                (m for m in reversed(final_messages) if isinstance(m, AIMessage)), None
            )
            termination = (getattr(last_reply, "additional_kwargs", None) or {}).get(
                "run_termination"
            )
            status = "budget_stopped" if termination == "budget" else "completed"
            conclusion = content_text(last_reply.content) if last_reply else ""
        conclusion_truncated = len(conclusion) > MAX_CONCLUSION_CHARS
        if conclusion_truncated:
            conclusion = conclusion[:MAX_CONCLUSION_CHARS]
        duration_s = round(time.perf_counter() - started, 3)
        envelope = {
            "subagent_id": subagent_id,
            "status": status,
            "conclusion": conclusion,
            "conclusion_truncated": conclusion_truncated,
            "rounds_used": rounds_used,
            "files_consulted": files,
            "files_consulted_truncated": files_truncated,
            "duration_s": duration_s,
            "usage": usage_total,
        }
        writer(
            {
                "kind": SUBAGENT_COMPLETED,
                "subagent_id": subagent_id,
                "goal": description,
                "status": status,
                "rounds_used": rounds_used,
                "duration_s": duration_s,
                "usage": usage_total,
            }
        )
        return json.dumps(envelope, ensure_ascii=False)

    return StructuredTool(
        name=SUBAGENT_TOOL_NAME,
        description=(
            "Dispatch one read-only research subagent to investigate the "
            "workspace and report back a conclusion with file:line anchors. "
            "The subagent sees only your description, the project "
            "instructions, and the workspace; it can read, list, search, "
            "glob, and take the read-only git views, and it cannot modify "
            "files, run commands, browse the web, or spawn further "
            "subagents - so do not ask it to. Several task calls proposed "
            "in one batch run in parallel; keep a batch to three or fewer "
            "so each research gets its full time budget. Returns a JSON "
            "envelope: {\"subagent_id\", \"status\" (completed | "
            "budget_stopped | timeout | error), \"conclusion\", "
            "\"conclusion_truncated\", \"rounds_used\", \"files_consulted\", "
            "\"files_consulted_truncated\", \"duration_s\", \"usage\"} - "
            "plus \"replayed\": true when this is a recorded result "
            "replayed after a crash, in which case the conclusion "
            "describes the past, not a fresh investigation - or "
            "{\"error\": {\"code\", \"message\"}}. Intermediate file "
            "contents stay inside the subagent - only the conclusion "
            "returns, so give it a self-contained goal and read specific "
            "files yourself when you need exact text."
        ),
        args_schema=_TaskArgs,
        coroutine=run_subagent,
    )
