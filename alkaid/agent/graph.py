"""The agent graph: model, permission gate, tool executor, context gate.

Shape::

    START -> model -> (router) -> permission -> executor
                     |                               |
                     v                               v
                    END <--------- manage_context <-+
                                     |
                                     v (budget left)
                                   model

The model node proposes tool calls; the router sends them to the
permission node, which decides each call against the policy and records
the verdicts in ``pending_decisions``; the executor consumes those
verdicts - denials become structured error ToolMessages, allowances are
claimed in the intent journal and executed - and clears the mapping. The
executor never re-derives a permission: decisions a human made
interactively cannot be recomputed from rules, so they travel through
state. It also never re-runs a recorded side effect: a resumed run
re-executes the interrupted node, and the replayed call is answered from
the journal - a completed record returns its stored content, an
unfinished one is refused as uncertain, and only a call with no record
runs.

``manage_context`` sits between the executor and the next model turn -
and only there. It counts completed tool rounds against the budget and
stops the run with a synthesized progress report when the budget is
spent; it compacts oversized history (never while an approval is
pending: interrupts fire in the permission node, and a resume re-enters
that node, so this node cannot run between an ask and its answer); and
it nudges the model off a run of identical failures. Its writes commit
in their own superstep, so a later interrupt cannot roll a compaction
back, and it never interrupts itself.

Every node is async and every tool invocation goes through
``await tool.ainvoke(tool_call_dict)``: sync-backed tools run in the
executor thread pool off the event loop (their await is not cancellable -
a read finishes before cancellation takes effect), while coroutine-backed
tools (the shell) run in the loop and honor their own budgets.

The graph always carries a checkpointer and expects a ``thread_id`` in
``configurable``: resuming an interrupted approval requires persistence,
so every run is checkpointed under its thread.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Protocol, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import ToolException
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import RetryPolicy, TimeoutPolicy, interrupt
from pydantic import ValidationError

from alkaid.agent.context import (
    STEER_MESSAGE_PREFIX,
    budget_report_message,
    compact_history,
    estimate_history_tokens,
    repeat_error_message,
    repeat_error_streak,
    scaled_history_tokens,
    token_budget_message,
)
from alkaid.agent.memory import make_memory_tools
from alkaid.agent.model import is_transient_model_error
from alkaid.agent.prompts import SYSTEM_PROMPT, load_project_instructions, todos_block
from alkaid.agent.state import AgentState
from alkaid.agent.todo import TODO_TOOL_NAME, make_todo_write_tool
from alkaid.config import get_settings
from alkaid.permissions.policy import (
    PATH_TOOL_NAMES,
    SENSITIVE_DENY_RULE_ID,
    STATE_TOOL_NAMES,
    PermissionPolicy,
    path_argument,
    remember_entry_for,
    resolved_key_material_hit,
)
from alkaid.runlog import ev
from alkaid.runtime.ledger import IntentLedger, LedgerProtocol
from alkaid.runtime.tasks import TerminalTaskManager
from alkaid.tools._cage import error_payload, rel_posix, safe_resolve
from alkaid.tools.file_edit import make_file_edit_tools
from alkaid.tools.filesystem import make_filesystem_tools
from alkaid.tools.git_tools import make_git_tools
from alkaid.tools.lsp import make_lsp_tools
from alkaid.tools.shell import make_run_command_tool
from alkaid.tools.tasks import annotate_replayed_start, make_terminal_task_tools
from alkaid.tools.web import make_web_tools

log = logging.getLogger("alkaid.agent.graph")

RECURSION_LIMIT = 140
"""Superstep budget per run. Sized so the graceful tool-round budget
stops first: one tool round costs four supersteps (model, permission,
executor, manage_context), the default 24-round budget therefore needs
about a hundred, and approval replays add a few more. Still far below
the library default (10007) so a runaway loop fails fast. Applied via
the top-level ``recursion_limit`` config key, not inside
``configurable``."""

BudgetCheck = Callable[[], dict | None]
"""Decides at a turn boundary whether the run's spend budget is spent.

The callable closes over the caller's accumulators (this run's live
usage, the thread's prior spend, the live cost). None means "within
budget, continue"; a dict means "stop" and carries what the synthesized
report states: ``run_usage`` (what this run alone spent, the only scope
input/output detail exists for), ``thread_total_tokens`` and
``thread_total_cost_usd`` (the cumulative figures the ceilings compare
against; the cost is None while any part of it is unpriced), and
``max_total_tokens``/``max_cost_usd`` (whichever ceilings are
configured)."""

EXECUTION_UNCERTAIN_MESSAGE = (
    "a previous attempt of this tool call may have run, but its outcome was "
    "never recorded; do not assume success or failure - inspect the current "
    "state first, then propose a fresh tool call if the work is still needed"
)
"""Wording of the structured refusal returned for a call whose journal
record says the effect started but no outcome was ever recorded."""

MAX_STEER_ROUNDS = 16
"""Steering injections one run may deliver. Every injection re-arms the
tool-round budget (a steered turn is a fresh user instruction), so without
a ceiling a steering loop could keep a run alive forever. Past the
ceiling the model node stops delivering, ends the run with a synthesized
report, and the withheld input stays queued for the thread's next run."""

# STEER_MESSAGE_PREFIX is imported from alkaid.agent.context (compaction
# anchors the prefixed messages too) and stays importable from here for
# the runner and the tests.

DEFAULT_MAX_TOOL_ROUNDS = 24
"""The tool-round budget a run is built with when the caller does not
choose one; the runner sizes its steering recursion headroom against
this value."""


class SteerInbox(Protocol):
    """The drain surface the model node reads queued steering through.

    ``pending`` returns the items the calling turn should inject, as dicts
    with ``item_id`` and ``task`` keys, skipping every item whose message
    already sits in the state (the caller passes those ids in
    ``known_ids``) and settling them on the queue side. It is awaitable
    so implementations can run their queue writes off the event loop -
    the drain happens at the superstep boundary, where checkpoint saves
    are most frequent and a synchronous write would stall the loop.
    ``exhausted`` is True when items are still waiting but the run's
    delivery ceiling blocked every one of them - the node then ends the
    run with a synthesized report instead of another model call.
    ``delivered_count`` is how many distinct items this run has
    delivered so far.
    """

    async def pending(self, known_ids: set[str]) -> list[dict[str, str]]: ...

    @property
    def exhausted(self) -> bool: ...

    @property
    def delivered_count(self) -> int: ...

EXECUTOR_RUN_TIMEOUT_S = 600.0
"""Wall-clock ceiling for one executor attempt (a batch of tool calls).
Long shell commands negotiate their own tighter budget inside this
ceiling; the value only stops a node whose tools never return."""

APPROVAL_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "tool_call_id": {"type": "string"},
                    "decision": {"type": "string", "enum": ["allow", "deny"]},
                    "remember": {"type": "boolean"},
                },
                "required": ["tool_call_id", "decision"],
            },
        }
    },
    "required": ["decisions"],
}
"""The resume value an approval prompt returns: one decision per asked
call, with an optional "always allow" marker."""


def route_after_model(state: AgentState) -> Literal["permission", "__end__"]:
    """Continue to the permission gate iff the model proposed tool calls.

    Equivalent to langgraph.prebuilt.tools_condition, kept handwritten for
    explicit control. The router runs only after the model node, where the
    last message is the AIMessage just produced; the executor returns to
    the model through an unconditional edge, so every call batch is
    followed by exactly one model turn. The annotation declares the
    destinations ("__end__" is the value langgraph's END holds) so graph
    introspection can resolve the conditional edge's ends.
    """
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "permission"
    return "__end__"


def _validation_details(e: ValidationError) -> str:
    """Compact one-line digest of a pydantic argument-validation failure."""
    return "; ".join(
        f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()[:3]
    )


def _resolved_rel(root: Path, raw: object) -> str:
    """Best-effort workspace-relative form of one path argument, with
    symlinks, junctions, and 8.3 short names resolved to their real
    targets by the filesystem.

    Resolution is a read-only lookup feeding the sensitive-layer
    recheck: a key file aliased to an innocent spelling (``key`` ->
    ``.ssh/id_rsa``, ``ID_ED2~1`` -> ``id_ed25519``) must be judged by
    what it opens, not by how it is spelled. Empty when resolution
    fails - no verdict ever depends on the guess, and the tool itself
    then reports the structured error.
    """
    if not isinstance(raw, str) or not raw:
        return ""
    try:
        return rel_posix(root, safe_resolve(root, raw))
    except (ToolException, OSError, ValueError):
        return ""


def steer_stop_message(delivered: int, cap: int) -> AIMessage:
    """The synthesized report ending a run that spent its steering budget.

    Deterministic by design, like the tool-budget report it mirrors: the
    report states checked counts rather than asking the model for prose,
    and ``run_termination`` in additional_kwargs marks the message as
    machine-written so consumers can tell it from a model reply.
    """
    return AIMessage(
        content=(
            f"Stopped after the steering budget: {delivered} steered "
            f"adjustments were delivered (limit {cap}). Input steered past "
            "the limit was withheld and stays queued; it will run as its "
            "own task after this one."
        ),
        additional_kwargs={"run_termination": "steer"},
    )


def build_agent(
    model: BaseChatModel,
    workspace: str | Path,
    *,
    policy: PermissionPolicy | None = None,
    ledger: LedgerProtocol | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
    memory_block: str | None = None,
    ask_interrupts: bool = False,
    context_threshold_tokens: int = 20_000,
    context_target_tokens: int = 16_000,
    max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
    executor_run_timeout_s: float = EXECUTOR_RUN_TIMEOUT_S,
    terminals: TerminalTaskManager | None = None,
    task_provenance: tuple[str, str] | None = None,
    steer_inbox: SteerInbox | None = None,
    recursion_limit: int | None = None,
    context_calibration: Callable[[int, int], float | None] | None = None,
    budget_check: BudgetCheck | None = None,
    memory_ttl_days: int | None = None,
    memory_workspace: str | Path | None = None,
    task_record_workspace: str | Path | None = None,
    bocha_api_key: str | None = None,
    tools: list | None = None,
    extra_tools: list | None = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> CompiledStateGraph:
    """Compile the four-node agent graph (model, permission, executor,
    manage_context).

    ``model`` is any chat model; bind_tools is called here. Test doubles may
    implement bind_tools as a no-op returning themselves, which keeps the
    graph code identical between real and scripted-model runs. The toolset
    spans the read-only filesystem tools, the file-editing tools, the
    shell tool, the read-only git views, and the task-list tool; every
    proposed call passes the permission gate first. The web tools
    (web_search and web_fetch) are always registered: web_fetch needs no
    key, and web_search without one degrades to a structured
    unavailability envelope instead of disappearing from the toolset.
    The language-server tools (lsp_definition, lsp_references,
    lsp_diagnostics, lsp_rename) register only where they can run: a
    workspace with Python source and an installed server wheels set gets
    all four, anything else gets none.
    ``bocha_api_key`` is the search backend key; None falls back to the
    process settings (BOCHA_API_KEY / ALKAI_BOCHA_API_KEY or .env), and
    an empty key registers the search tool anyway so the degradation is
    observable.
    ``terminals`` optionally adds the background terminal task tools
    (start, list, output, stop, and loopback port probes) backed by that
    manager; without it no task tool is registered, leaving the base
    toolset plus the always-on web pair.
    ``task_provenance`` is the ``(run_id, thread_id)`` stamped onto tasks
    those tools start, so a background task that outlives its run remains
    attributable after the run's in-memory bookkeeping is gone.
    ``steer_inbox`` optionally drains queued mid-run steering: at the top
    of every model turn the node asks it for undelivered items, appends
    their text to the prompt tail as fresh user instructions, and writes
    them into state under stable ``steer-`` ids (idempotent under
    replay); without an inbox the node behaves exactly as before.
    ``policy`` defaults to the default-mode rule table, ``ledger`` to a
    fresh in-memory intent journal, and ``checkpointer`` to a fresh
    in-memory saver (a ``thread_id`` in ``configurable`` is then required).
    A durable journal/checkpointer pair (the SQLite implementations) makes
    the same graph resumable across process restarts.
    ``ask_interrupts`` decides what the gate does with a call that needs
    approval: pause the graph with one interrupt for the whole batch of
    pending asks (a human answers and the run resumes), or refuse it
    outright with a reason saying how approval could be obtained.

    The three context knobs are per-build overrides of the context-gate
    defaults: compaction triggers when the estimated history exceeds
    ``context_threshold_tokens`` and trims to ``context_target_tokens``
    (both approximate; pairs and the anchored task survive every trim),
    and a run stops gracefully once ``max_tool_rounds`` tool batches have
    completed in the current user turn. ``recursion_limit`` is the step
    budget the tool-round bound is validated against (the module constant
    when omitted), so a caller that raises one keeps them consistent.
    ``context_calibration`` optionally rescales the heuristic token
    estimate against the provider's own reported usage: the runner hands
    in a callable receiving (full estimate, prefix estimate) - the prefix
    is what the model actually saw when it reported its input tokens, so
    the ratio is not distorted by tool results appended after that report
    - and the gate folds the returned ratio into both the trigger and the
    trim budget; None keeps the unscaled estimate. ``budget_check`` optionally guards spend: the context gate
    asks it at every turn boundary, and a non-None answer ends the run
    with the synthesized token-budget report - a soft stop on a round
    boundary, never a mid-turn kill. None keeps the graph exactly as it
    was before the guard existed. ``memory_ttl_days`` optionally bounds
    the memory tools' read paths: items not updated within that many
    days are hidden from search (and from the run-start snapshot, which
    the caller filters separately); None keeps every item visible.
    ``memory_workspace`` optionally keys the memory tools' project tier
    to a root other than ``workspace``: an isolated run executes inside
    a git worktree, but its project memory belongs to the base
    workspace, so reads and writes stay continuous across isolated and
    shared runs of one workspace. None keys the project tier to
    ``workspace`` itself - the behavior before the parameter existed.
    ``task_record_workspace`` applies the same split to the terminal
    task tools' rows: tasks still start with ``workspace`` as their
    working directory, but their records (and so the REST views and
    sweeps keyed on the base workspace) live under the given root. None
    keys them to ``workspace`` itself, the behavior before isolated
    runs could start tasks at all.
    ``tools`` replaces the whole tool table when given - the caller
    assembles the toolset itself (a restricted graph whose table holds
    only read-only tools, say, so nothing else even exists to propose) -
    and ``extra_tools`` appends to whatever table the build settled on
    (the runner mounts the subagent dispatch tool this way). Both default
    to None, which keeps the standard assembly untouched.
    ``system_prompt`` swaps the persona the model node prepends every
    turn; the default keeps the main agent prompt. Compaction's fixed
    overhead estimate follows the same value, so a different prompt still
    counts toward the context budget it competes with.
    """
    effective_recursion_limit = RECURSION_LIMIT if recursion_limit is None else recursion_limit
    workspace_path = Path(workspace).resolve()
    memory_root = (
        Path(memory_workspace).resolve()
        if memory_workspace is not None
        else workspace_path
    )
    if max_tool_rounds < 1:
        raise ValueError(f"max_tool_rounds must be >= 1, got {max_tool_rounds}")
    if 4 * max_tool_rounds + 12 >= effective_recursion_limit:
        # One tool round costs four supersteps (model, permission,
        # executor, manage_context) plus approval-replay headroom; past
        # this bound the recursion backstop would fire before the
        # graceful budget stop, turning a designed graceful ending into
        # a crashed run.
        raise ValueError(
            f"max_tool_rounds={max_tool_rounds} does not fit under "
            f"recursion_limit={effective_recursion_limit} (needs 4 supersteps "
            "per round plus approval headroom); raise the recursion budget or "
            "lower the tool-round budget"
        )
    # The store backing the graph: a caller-supplied one or a per-process
    # in-memory one. Memory tools are registered into it only by the
    # standard assembly below.
    memory_store = store if store is not None else InMemoryStore()
    # A caller-supplied table replaces the standard assembly outright:
    # the point of the override is structural restriction (a graph whose
    # toolset cannot express a side effect), so nothing standard leaks
    # back in around it.
    if tools is not None:
        selected_tools = list(tools)
    else:
        selected_tools = [
            *make_filesystem_tools(workspace_path),
            *make_file_edit_tools(workspace_path),
            make_run_command_tool(workspace_path),
            *make_git_tools(workspace_path),
            make_todo_write_tool(),
        ]
        # Memory is always available; without a durable store it lives in an
        # in-memory one for the process's lifetime - the same deal an
        # in-memory checkpointer gives sessions. The snapshot loaded at run
        # start rides the prompt via memory_block below, and both read paths
        # hide items older than the TTL, when one is configured.
        selected_tools.extend(
            make_memory_tools(memory_store, str(memory_root), memory_ttl_days=memory_ttl_days)
        )
        # Background terminal tasks are optional infrastructure: a graph
        # without a manager keeps exactly the toolset above, which keeps
        # subagents and tests free of processes they never asked to manage.
        if terminals is not None:
            selected_tools.extend(
                make_terminal_task_tools(
                    terminals,
                    workspace_path,
                    record_workspace=task_record_workspace,
                    started_by=task_provenance,
                )
            )
        # The web pair rides every build: web_fetch is key-free, and a
        # keyless web_search still answers with a structured unavailability
        # envelope, so the toolset never changes shape with configuration.
        effective_bocha_key = (
            bocha_api_key if bocha_api_key is not None else get_settings().bocha_api_key.get_secret_value()
        )
        selected_tools.extend(make_web_tools(effective_bocha_key))
        # The language-server toolset degrades to nothing rather than to an
        # error: a workspace without Python source (or an environment whose
        # server wheels are missing) registers no LSP tools at all, so the
        # model's table only ever names tools this build can actually run.
        selected_tools.extend(make_lsp_tools(workspace_path))
    if extra_tools:
        selected_tools.extend(extra_tools)
    tools_by_name = {tool.name: tool for tool in selected_tools}
    effective_policy = policy if policy is not None else PermissionPolicy()
    effective_ledger: LedgerProtocol = ledger if ledger is not None else IntentLedger()
    # Read once per build: instructions are part of the environment the
    # conversation starts in. The block rides on the per-turn prompt (not
    # in state), so compaction and checkpoints never see it.
    agents_md_block = load_project_instructions(workspace_path)
    ev(
        log,
        "context.agents_md",
        present=agents_md_block is not None,
        chars=len(agents_md_block) if agents_md_block else 0,
    )
    ev(
        log,
        "context.memory",
        present=memory_block is not None,
        chars=len(memory_block) if memory_block else 0,
    )

    async def call_model(state: AgentState, config: RunnableConfig) -> dict:
        """One model turn: drain steering, prepend the prompts, respond."""
        # Steering drains at the superstep boundary - before the model
        # call, on state the previous superstep already committed - so no
        # external write can race the checkpoint. Each item rides the
        # prompt tail (after the history) as a fresh user instruction and
        # lands in state under its stable id; the id is what keeps a
        # replayed node from double-injecting the text.
        steer_messages: list[HumanMessage] = []
        if steer_inbox is not None:
            known_ids = {
                message_id
                for message_id in (getattr(m, "id", None) for m in state["messages"])
                if isinstance(message_id, str)
            }
            for item in await steer_inbox.pending(known_ids):
                steer_messages.append(
                    HumanMessage(
                        content=item["task"],
                        id=f"{STEER_MESSAGE_PREFIX}{item['item_id']}",
                    )
                )
            if steer_messages:
                ev(
                    log,
                    "steer.drained",
                    count=len(steer_messages),
                    thread_id=str(config.get("configurable", {})["thread_id"]),
                )
            if steer_inbox.exhausted:
                # Items are waiting but the ceiling blocked them all:
                # stop here, in the same honest synthesized-report style
                # the tool-budget stop uses, instead of burning another
                # model turn the withheld input would contradict.
                ev(
                    log,
                    "run.steer_cap_stopped",
                    delivered=steer_inbox.delivered_count,
                    cap=MAX_STEER_ROUNDS,
                )
                return {
                    "messages": [
                        steer_stop_message(steer_inbox.delivered_count, MAX_STEER_ROUNDS)
                    ]
                }
        # The system prompt is prepended on every model turn instead of
        # living in state, so it can never be trimmed or duplicated later;
        # the memory snapshot, project instructions, and the live task
        # list follow the same discipline, keeping the fixed order system
        # prompt -> memory -> AGENTS.md -> task list -> history.
        prompt: list[BaseMessage] = [SystemMessage(content=system_prompt)]
        if memory_block is not None:
            prompt.append(SystemMessage(content=memory_block))
        if agents_md_block is not None:
            prompt.append(SystemMessage(content=agents_md_block))
        if state.get("todos"):
            prompt.append(SystemMessage(content=todos_block(state["todos"])))
        prompt.extend(state["messages"])
        prompt.extend(steer_messages)
        # The model is consumed as a stream so per-token chunks reach the
        # graph's messages stream mode; the merged result is what a plain
        # invoke would have returned. Non-streaming models degrade to one
        # full message, which the same accumulation handles.
        response = None
        async for chunk in bound_model.astream(prompt, config):
            response = chunk if response is None else response + chunk
        # an empty stream raises inside astream; a model that yields
        # nothing is a provider failure, not a silent empty turn
        update: dict = {"messages": [*steer_messages, response]}
        if steer_messages or (
            state["messages"] and isinstance(state["messages"][-1], HumanMessage)
        ):
            # A fresh user message - the task or a steered instruction -
            # starts a new turn and re-arms both budgets: the tool-round
            # count and the spend-stop latch, which otherwise survives the
            # checkpoint forever and would end every later run of the
            # thread at its first turn boundary with a stale fake
            # completion. Approval resumes never route through this node
            # first, so an interrupted batch keeps its count.
            update["tool_rounds"] = 0
            update["budget_exceeded"] = False
        return update

    async def permission_node(state: AgentState) -> dict:
        """Decide every proposed call; judgment only, no side effects.

        Path-bearing calls are decided on both spellings: the lexical
        path the model wrote and its filesystem-resolved form (symlinks
        and 8.3 short names unfolded), so a sensitive file aliased to an
        innocent name is still caught by the sensitive layers and still
        reaches the approval flow under its real target. Verdicts land
        in pending_decisions for the executor. A call that needs
        approval either pauses the whole graph with one interrupt
        carrying every pending ask (the resumed answers become decisions,
        including "always allow" choices persisted to the permissions
        file), or - when nobody can answer - is recorded as a refusal
        whose reason explains how approval could be obtained. The node
        writes state exactly once at the end and defers its audit events
        to that same completing pass, so a resume replays the node from
        the top without double-logging and the interrupt lands on the
        same call site with the same id.
        """
        # The router only sends a tool-call turn here, so the last message is
        # the assistant's; the cast states that invariant without a check.
        last = cast(AIMessage, state["messages"][-1])
        decisions: dict[str, dict] = dict(state.get("pending_decisions") or {})
        asks: list[dict] = []
        audit: list[dict] = []  # deferred: emitted only in the run that completes the node
        audit_notes: list[dict] = []
        id_counts = Counter(call["id"] for call in last.tool_calls)

        def audit_decision(
            call_id: str,
            tool: str,
            decision: str,
            asked: bool,
            rule_id: str,
            reason: str,
        ) -> None:
            """Queue one perm.decision audit event for the completing pass."""
            audit.append(
                {
                    "tool_call_id": call_id,
                    "tool": tool,
                    "decision": decision,
                    "asked": asked,
                    "rule_id": rule_id,
                    "mode": effective_policy.mode,
                    "reason": reason,
                }
            )

        for call in last.tool_calls:
            call_id = cast(str, call["id"])
            if id_counts[call_id] > 1:
                # A repeated id has one decision slot for two calls: no
                # verdict - and no approval answer - can serve both, so
                # every occurrence is refused before anything is asked.
                decisions[call_id] = {
                    "decision": "deny",
                    "rule_id": "duplicate-tool-call-id",
                    "reason": "duplicate tool_call id in one batch; both calls are refused",
                }
                audit_decision(
                    call_id, call["name"], "deny", False, "duplicate-tool-call-id",
                    "duplicate tool_call id in one batch",
                )
                continue
            verdict = effective_policy.decide(
                call["name"],
                call["args"],
                _resolved_rel(workspace_path, path_argument(call["args"])),
            )
            if verdict.decision == "ask" and ask_interrupts:
                asks.append(
                    {
                        "tool_call_id": call_id,
                        "tool": call["name"],
                        "args": call["args"],
                        "reason": verdict.reason,
                    }
                )
                continue
            decision = verdict.decision if verdict.decision != "ask" else "deny"
            reason = verdict.reason if verdict.decision != "ask" else (
                f"approval required and nobody was asked (non-interactive run): {verdict.reason}"
            )
            decisions[call_id] = {"decision": decision, "reason": reason, "rule_id": verdict.rule_id}
            audit_decision(
                call_id,
                call["name"],
                decision,
                verdict.decision == "ask",
                verdict.rule_id,
                reason,
            )
        if asks:
            answer = interrupt(
                {"mode": effective_policy.mode, "calls": asks},
                response_schema=APPROVAL_RESPONSE_SCHEMA,
            )
            answered = {
                str(item.get("tool_call_id")): item
                for item in ((answer or {}).get("decisions") or [])
                if isinstance(item, dict)
            }
            for ask in asks:
                call_id = ask["tool_call_id"]
                reply = answered.get(call_id)
                if reply is None:
                    # No answer at all also refuses - with its own
                    # provenance, distinct from an explicit denial.
                    decisions[call_id] = {
                        "decision": "deny",
                        "reason": "no answer received for this approval request",
                        "rule_id": "human:unanswered",
                    }
                    audit_decision(
                        call_id, ask["tool"], "deny", True, "human:unanswered",
                        "no answer received for this approval request",
                    )
                    continue
                if reply.get("decision") == "allow":
                    decisions[call_id] = {
                        "decision": "allow",
                        "reason": "approved by the operator",
                        "rule_id": "human:allow",
                    }
                    if reply.get("remember"):
                        entry = remember_entry_for(ask["tool"], ask["args"])
                        if entry is not None:
                            effective_policy.remember(entry)
                        else:
                            # "Always allow" with nothing memorable to
                            # persist: disclosed instead of silently dropped.
                            audit_notes.append(
                                {
                                    "tool_call_id": call_id,
                                    "tool": ask["tool"],
                                    "reason": "always-allow choice had no path or command to persist",
                                }
                            )
                    audit_decision(
                        call_id, ask["tool"], "allow", True, "human:allow",
                        "approved by the operator",
                    )
                else:
                    decisions[call_id] = {
                        "decision": "deny",
                        "reason": "denied by the operator",
                        "rule_id": "human:deny",
                    }
                    audit_decision(
                        call_id, ask["tool"], "deny", True, "human:deny",
                        "denied by the operator",
                    )
        for event in audit:
            ev(log, "perm.decision", **event)
        for note in audit_notes:
            ev(log, "perm.remember_skipped", **note)
        return {"pending_decisions": decisions}

    async def executor_node(state: AgentState, config: RunnableConfig) -> dict:
        """Run the allowed calls, refuse the rest, consume the decisions.

        Allowed path-bearing calls face one final key-material recheck
        on their filesystem-resolved target before any tool runs: the
        permission gate already judged that form, but resolution is the
        one fact that can change between the gate and here, and key
        material denies in every mode. A replay of this node (a resumed
        run re-executes the interrupted superstep) reaches ``enter``
        with the original call ids: the journal decides what happens
        next, not the policy and not a guess - a recorded outcome is
        returned as-is, an unfinished claim is refused as uncertain, and
        only an unclaimed call runs. Agent-state tools (the task list)
        bypass the journal on purpose: they have no side effect outside
        the graph state, the checkpoint is their durable record, and
        replaying them reproduces the same whole-list replacement
        idempotently.
        """
        # Same invariant as the permission node: the executor only runs on
        # a tool-call turn, so the last message is the assistant's.
        last = cast(AIMessage, state["messages"][-1])
        decisions = state.get("pending_decisions") or {}
        thread_id = str(config.get("configurable", {})["thread_id"])

        async def run_one(call: dict[str, Any]) -> ToolMessage:
            """Execute one tool call per its recorded decision."""
            entry = decisions.get(call["id"])
            if entry is None or entry.get("decision") != "allow":
                reason = (entry or {}).get("reason") or "no permission decision recorded"
                rule_id = (entry or {}).get("rule_id") or "no-decision"
                return ToolMessage(
                    content=error_payload("PERMISSION_DENIED", f"{reason} (rule: {rule_id})"),
                    name=call["name"],
                    tool_call_id=call["id"],
                    status="error",
                )
            tool = tools_by_name.get(call["name"])
            if tool is None:
                return ToolMessage(
                    content=error_payload("PERMISSION_DENIED", f"unknown tool {call['name']!r}"),
                    name=call["name"],
                    tool_call_id=call["id"],
                    status="error",
                )
            if call["name"] in PATH_TOOL_NAMES:
                # Defense in depth: the permission node already checked
                # the resolved form, but resolution is the one judgment
                # that can change between the gate and the run (a
                # symlink retargeted in between). The executor gets the
                # last word on key material: deny, whatever allowed the
                # call.
                hit = resolved_key_material_hit(
                    _resolved_rel(workspace_path, path_argument(call["args"]))
                )
                if hit is not None:
                    rule_id = f"{SENSITIVE_DENY_RULE_ID}:resolved"
                    return ToolMessage(
                        content=error_payload(
                            "PERMISSION_DENIED",
                            f"refused: this call touches private key material "
                            f"(matches {hit!r} after resolving the path) "
                            f"(rule: {rule_id})",
                        ),
                        name=call["name"],
                        tool_call_id=call["id"],
                        status="error",
                    )
            if call["name"] in STATE_TOOL_NAMES:
                # Validation still runs (malformed items become a
                # structured INVALID_ARGUMENT like any other tool); there
                # is simply no journal row to claim or close.
                try:
                    result = await tool.ainvoke(
                        {"name": call["name"], "args": call["args"], "id": call["id"], "type": "tool_call"}
                    )
                except ValidationError as e:
                    payload = error_payload(
                        "INVALID_ARGUMENT", f"invalid arguments: {_validation_details(e)}"
                    )
                    ev(log, "tool.done", tool_call_id=call["id"], tool=call["name"])
                    return ToolMessage(
                        content=payload,
                        name=call["name"],
                        tool_call_id=call["id"],
                        status="error",
                    )
                except Exception as e:
                    payload = error_payload("TOOL_ERROR", f"{type(e).__name__}: {e}")
                    ev(log, "tool.done", tool_call_id=call["id"], tool=call["name"])
                    return ToolMessage(
                        content=payload,
                        name=call["name"],
                        tool_call_id=call["id"],
                        status="error",
                    )
                if call["name"] == TODO_TOOL_NAME:
                    try:
                        items = json.loads(result.content).get("todos") or []
                    except (ValueError, AttributeError):
                        items = []
                    ev(
                        log,
                        "todo.updated",
                        count=len(items),
                        statuses=[item.get("status") for item in items],
                    )
                ev(log, "tool.done", tool_call_id=call["id"], tool=call["name"])
                return result
            outcome = effective_ledger.enter(
                thread_id, call["id"], call["name"], dict(call["args"])
            )
            if outcome.action == "reuse":
                ev(log, "tool.reused", tool_call_id=call["id"], tool=call["name"])
                content = cast(str, outcome.result_content)
                if call["name"] == "task_start":
                    # A replayed start envelope records the past: stamp it
                    # so the model never mistakes history for a live task.
                    content = annotate_replayed_start(content)
                elif call["name"] == "task":
                    # Same honesty rule for a replayed research conclusion:
                    # it is a snapshot of the crashed run, not fresh
                    # findings. The import stays inside this rare branch
                    # because the task tool's module builds its restricted
                    # graph through this one.
                    from alkaid.agent.subagent import annotate_replayed_conclusion

                    content = annotate_replayed_conclusion(content)
                return ToolMessage(
                    content=content,
                    name=call["name"],
                    tool_call_id=call["id"],
                    status=outcome.result_status,
                )
            if outcome.action == "uncertain":
                ev(log, "tool.uncertain", tool_call_id=call["id"], tool=call["name"])
                return ToolMessage(
                    content=error_payload(
                        "EXECUTION_UNCERTAIN", EXECUTION_UNCERTAIN_MESSAGE
                    ),
                    name=call["name"],
                    tool_call_id=call["id"],
                    status="error",
                )
            ev(log, "tool.claimed", tool_call_id=call["id"], tool=call["name"])
            try:
                result = await tool.ainvoke(
                    {"name": call["name"], "args": call["args"], "id": call["id"], "type": "tool_call"}
                )
            except ValidationError as e:
                # Malformed arguments (a non-coercible type, say) are the
                # model's mistake, not a run-killer: report them as a
                # structured error the model can correct, and let the rest
                # of the batch reach the model too. Validation runs before
                # any side effect, so the ledger closes with the error
                # rather than staying open as if the outcome were unknown.
                payload = error_payload(
                    "INVALID_ARGUMENT", f"invalid arguments: {_validation_details(e)}"
                )
                effective_ledger.done(thread_id, call["id"], payload, result_status="error")
                ev(log, "tool.done", tool_call_id=call["id"], tool=call["name"])
                return ToolMessage(
                    content=payload,
                    name=call["name"],
                    tool_call_id=call["id"],
                    status="error",
                )
            except Exception as e:
                # A failed sibling must not abort gather while its peers keep
                # running. Close the journal with a structured outcome so a
                # replay cannot mistake this call for an uncertain side effect.
                payload = error_payload("TOOL_ERROR", f"{type(e).__name__}: {e}")
                effective_ledger.done(thread_id, call["id"], payload, result_status="error")
                ev(log, "tool.done", tool_call_id=call["id"], tool=call["name"])
                return ToolMessage(
                    content=payload,
                    name=call["name"],
                    tool_call_id=call["id"],
                    status="error",
                )
            effective_ledger.done(
                thread_id,
                call["id"],
                result.content,
                getattr(result, "artifact", None),
                result_status=result.status,
            )
            ev(log, "tool.done", tool_call_id=call["id"], tool=call["name"])
            return result

        # One batch runs concurrently: tool calls proposed in a single
        # assistant message may target one file, which is exactly the race
        # the file-edit lock serializes.
        # A tool call is a TypedDict the checker will not widen to a plain
        # dict, though at runtime it is exactly one.
        results = await asyncio.gather(
            *(run_one(cast(dict[str, Any], call)) for call in last.tool_calls)
        )
        update: dict = {"messages": list(results), "pending_decisions": {}}
        for msg in results:
            # The last successful todo_write in the batch defines the new
            # list (whole-list semantics; proposals in one batch execute
            # concurrently, so ordering resolves to the final proposal).
            if (
                isinstance(msg, ToolMessage)
                and msg.name == TODO_TOOL_NAME
                and msg.status == "success"
            ):
                try:
                    update["todos"] = json.loads(cast(str, msg.content))["todos"]
                except (ValueError, KeyError, TypeError):
                    pass  # the envelope comes from our own tool; if it
                    # ever diverged, the state simply stays as it was
        return update

    async def manage_context(state: AgentState) -> dict:
        """Gate one pass between a finished tool batch and the next model
        turn.

        Counts the completed batch against the tool-round budget; when the
        budget is spent the run ends with a synthesized progress report
        instead of another model call. Below the budget it may rewrite the
        message channel (compaction removals, a failure-streak nudge) -
        never while anything is pending: interrupts live in the
        permission node, and this node runs strictly after the executor,
        so its writes cannot land between an approval ask and its answer.
        Both actions are idempotent under replay: a re-run over already
        compacted history finds nothing over threshold and no new streak.
        """
        rounds = int(state.get("tool_rounds") or 0) + 1
        update: dict = {"tool_rounds": rounds}
        if rounds >= max_tool_rounds:
            report = budget_report_message(
                rounds=rounds,
                max_rounds=max_tool_rounds,
                todos=state.get("todos") or [],
            )
            ev(log, "run.budget_stopped", tool_rounds=rounds, max_tool_rounds=max_tool_rounds)
            return {**update, "messages": [report]}

        if budget_check is not None:
            spend = budget_check()
            if spend is not None:
                # Spend ceilings stop the run the same honest way the
                # tool-round budget does: a synthesized report at a turn
                # boundary, never a mid-turn kill - work already paid for
                # stays in the conversation. The report keeps this run's
                # spend and the thread's cumulative totals apart, because
                # the ceilings compare against the cumulative figures
                # while input/output detail exists per run only.
                report = token_budget_message(
                    spend.get("run_usage") or {},
                    spend.get("thread_total_tokens"),
                    spend.get("thread_total_cost_usd"),
                    spend.get("max_total_tokens"),
                    spend.get("max_cost_usd"),
                )
                ev(
                    log,
                    "run.token_budget_stopped",
                    run_usage=spend.get("run_usage"),
                    thread_total_tokens=spend.get("thread_total_tokens"),
                    thread_total_cost_usd=spend.get("thread_total_cost_usd"),
                    max_total_tokens=spend.get("max_total_tokens"),
                    max_cost_usd=spend.get("max_cost_usd"),
                )
                return {
                    **update,
                    "messages": [report],
                    "budget_exceeded": True,
                }

        messages_out: list = []
        streak = repeat_error_streak(cast(list[BaseMessage], state["messages"]))
        if streak is not None:
            tool, code, count = streak
            ev(log, "context.repeat_error", tool=tool, code=code, count=count)
            messages_out.append(repeat_error_message(tool, code, count))
        # The trigger estimates what the model actually consumes, not
        # just the channel: the fixed per-turn blocks (system prompt,
        # project instructions) ride on every call, and a large AGENTS.md
        # must count toward the budget it competes with. Bound tool
        # schemas are a small constant the threshold's headroom absorbs.
        # A calibration provider (the runner's usage channel, refreshed
        # every model turn) rescales the heuristic against the provider's
        # own numbers: the 4-chars-per-token base systematically
        # underestimates CJK text, and the trigger should fire on what
        # the model really sees.
        fixed_prompt_messages: list = [SystemMessage(content=system_prompt)]
        if memory_block is not None:
            fixed_prompt_messages.append(SystemMessage(content=memory_block))
        if agents_md_block is not None:
            fixed_prompt_messages.append(SystemMessage(content=agents_md_block))
        history_for_estimate = [*fixed_prompt_messages, *state["messages"]]
        approx_tokens = estimate_history_tokens(history_for_estimate)
        # The provider's last input report describes the prefix BEFORE the
        # newest AI message - tool results appended since then were never
        # in that report. Calibrating against the full history would let a
        # large tool result drag the ratio to its clamp floor and collapse
        # the estimate exactly when compaction matters most.
        prefix_tokens = 0
        for index in range(len(state["messages"]) - 1, -1, -1):
            if isinstance(state["messages"][index], AIMessage):
                prefix_tokens = estimate_history_tokens(
                    [*fixed_prompt_messages, *state["messages"][:index]]
                )
                break
        ratio = (
            context_calibration(approx_tokens, prefix_tokens)
            if context_calibration is not None
            else None
        )
        estimated_tokens = scaled_history_tokens(approx_tokens, ratio)
        if estimated_tokens > context_threshold_tokens:
            # The trim runs on the raw heuristic, so its budget shrinks by
            # the same ratio: kept-raw x ratio must land under the target.
            trim_budget = (
                int(context_target_tokens / ratio)
                if ratio is not None and ratio > 0
                else context_target_tokens
            )
            kept, removals = compact_history(
                cast(list[BaseMessage], state["messages"]), trim_budget
            )
            ev(
                log,
                "context.compact",
                before_tokens=estimated_tokens,
                after_tokens=scaled_history_tokens(
                    estimate_history_tokens([*fixed_prompt_messages, *kept]), ratio
                ),
                dropped=len(removals),
            )
            messages_out.extend(removals)
        if messages_out:
            update["messages"] = messages_out
        return update

    def route_after_manage(state: AgentState) -> Literal["model", "__end__"]:
        """Continue to the model unless a budget (rounds or spend) is spent."""
        if int(state.get("tool_rounds") or 0) >= max_tool_rounds:
            return "__end__"
        if budget_check is not None and state.get("budget_exceeded"):
            return "__end__"
        return "model"

    bound_model = model.bind_tools(selected_tools)
    builder = StateGraph(AgentState)
    # The model node retries only transient provider failures (rate
    # limits, connection trouble, provider 5xx) on top of the client
    # library's own connection-level retries; everything else - auth
    # errors, bad requests - fails the run instead of burning identical
    # retries. The executor gets a wall-clock ceiling per attempt; the
    # thread-pool segments inside it cannot be interrupted, mirroring the
    # documented cancellation semantics, but the node itself always
    # returns on time.
    builder.add_node(
        "model",
        call_model,
        retry_policy=RetryPolicy(
            retry_on=is_transient_model_error,
            max_attempts=2,
        ),
    )
    builder.add_node("permission", permission_node)
    builder.add_node(
        "executor",
        executor_node,
        timeout=TimeoutPolicy(run_timeout=executor_run_timeout_s),
    )
    builder.add_node("manage_context", manage_context)
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", route_after_model, ["permission", END])
    builder.add_edge("permission", "executor")
    # Tool results flow through the context gate on their way back to the
    # model; the start edge bypasses it because a fresh turn's history is
    # a single user message with nothing to count, compact, or nudge.
    builder.add_edge("executor", "manage_context")
    builder.add_conditional_edges("manage_context", route_after_manage, ["model", END])
    return builder.compile(
        checkpointer=checkpointer if checkpointer is not None else InMemorySaver(),
        store=memory_store,
    )
