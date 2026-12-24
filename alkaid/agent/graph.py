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
from pathlib import Path
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import RetryPolicy, TimeoutPolicy, interrupt
from pydantic import ValidationError

from alkaid.agent.context import (
    budget_report_message,
    compact_history,
    estimate_history_tokens,
    repeat_error_message,
    repeat_error_streak,
)
from alkaid.agent.memory import make_memory_tools
from alkaid.agent.model import is_transient_model_error
from alkaid.agent.prompts import SYSTEM_PROMPT, load_project_instructions, todos_block
from alkaid.agent.state import AgentState
from alkaid.agent.todo import TODO_TOOL_NAME, make_todo_write_tool
from alkaid.permissions.policy import (
    STATE_TOOL_NAMES,
    PermissionPolicy,
    remember_entry_for,
)
from alkaid.runlog import ev
from alkaid.runtime.ledger import IntentLedger, LedgerProtocol
from alkaid.tools._cage import error_payload
from alkaid.tools.file_edit import make_file_edit_tools
from alkaid.tools.filesystem import make_filesystem_tools
from alkaid.tools.git_tools import make_git_tools
from alkaid.tools.shell import make_run_command_tool

log = logging.getLogger("alkaid.agent.graph")

RECURSION_LIMIT = 140
"""Superstep budget per run. Sized so the graceful tool-round budget
stops first: one tool round costs four supersteps (model, permission,
executor, manage_context), the default 24-round budget therefore needs
about a hundred, and approval replays add a few more. Still far below
the library default (10007) so a runaway loop fails fast. Applied via
the top-level ``recursion_limit`` config key, not inside
``configurable``."""

EXECUTION_UNCERTAIN_MESSAGE = (
    "a previous attempt of this tool call may have run, but its outcome was "
    "never recorded; do not assume success or failure - inspect the current "
    "state first, then propose a fresh tool call if the work is still needed"
)
"""Wording of the structured refusal returned for a call whose journal
record says the effect started but no outcome was ever recorded."""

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
    return END


def _validation_details(e: ValidationError) -> str:
    """Compact one-line digest of a pydantic argument-validation failure."""
    return "; ".join(
        f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()[:3]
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
    max_tool_rounds: int = 24,
    executor_run_timeout_s: float = EXECUTOR_RUN_TIMEOUT_S,
) -> CompiledStateGraph:
    """Compile the four-node agent graph (model, permission, executor,
    manage_context).

    ``model`` is any chat model; bind_tools is called here. Test doubles may
    implement bind_tools as a no-op returning themselves, which keeps the
    graph code identical between real and scripted-model runs. The toolset
    spans the read-only filesystem tools, the file-editing tools, the
    shell tool, the read-only git views, and the task-list tool; every
    proposed call passes the permission gate first.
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
    completed in the current user turn.
    """
    workspace_path = Path(workspace).resolve()
    if max_tool_rounds < 1:
        raise ValueError(f"max_tool_rounds must be >= 1, got {max_tool_rounds}")
    if 4 * max_tool_rounds + 12 >= RECURSION_LIMIT:
        # One tool round costs four supersteps (model, permission,
        # executor, manage_context) plus approval-replay headroom; past
        # this bound the recursion backstop would fire before the
        # graceful budget stop, turning a designed graceful ending into
        # a crashed run.
        raise ValueError(
            f"max_tool_rounds={max_tool_rounds} does not fit under "
            f"RECURSION_LIMIT={RECURSION_LIMIT} (needs 4 supersteps per round "
            "plus approval headroom); raise the recursion budget or lower the "
            "tool-round budget"
        )
    tools = [
        *make_filesystem_tools(workspace_path),
        *make_file_edit_tools(workspace_path),
        make_run_command_tool(workspace_path),
        *make_git_tools(workspace_path),
        make_todo_write_tool(),
    ]
    # Memory is always available; without a durable store it lives in an
    # in-memory one for the process's lifetime - the same deal an
    # in-memory checkpointer gives sessions. The snapshot loaded at run
    # start rides the prompt via memory_block below.
    memory_store = store if store is not None else InMemoryStore()
    tools.extend(make_memory_tools(memory_store, str(workspace_path)))
    tools_by_name = {tool.name: tool for tool in tools}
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
        """One model turn: prepend the prompts and return the response."""
        # The system prompt is prepended on every model turn instead of
        # living in state, so it can never be trimmed or duplicated later;
        # the memory snapshot, project instructions, and the live task
        # list follow the same discipline, keeping the fixed order system
        # prompt -> memory -> AGENTS.md -> task list -> history.
        prompt = [SystemMessage(content=SYSTEM_PROMPT)]
        if memory_block is not None:
            prompt.append(SystemMessage(content=memory_block))
        if agents_md_block is not None:
            prompt.append(SystemMessage(content=agents_md_block))
        if state.get("todos"):
            prompt.append(SystemMessage(content=todos_block(state["todos"])))
        prompt.extend(state["messages"])
        # The model is consumed as a stream so per-token chunks reach the
        # graph's messages stream mode; the merged result is what a plain
        # invoke would have returned. Non-streaming models degrade to one
        # full message, which the same accumulation handles.
        response = None
        async for chunk in bound_model.astream(prompt, config):
            response = chunk if response is None else response + chunk
        # an empty stream raises inside astream; a model that yields
        # nothing is a provider failure, not a silent empty turn
        update: dict = {"messages": [response]}
        if state["messages"] and isinstance(state["messages"][-1], HumanMessage):
            # A fresh user message starts a new turn and re-arms the
            # tool-round budget. Approval resumes never route through
            # this node first, so an interrupted batch keeps its count.
            update["tool_rounds"] = 0
        return update

    async def permission_node(state: AgentState) -> dict:
        """Decide every proposed call; pure judgment, no execution.

        Verdicts land in pending_decisions for the executor. A call that
        needs approval either pauses the whole graph with one interrupt
        carrying every pending ask (the resumed answers become decisions,
        including "always allow" choices persisted to the permissions
        file), or - when nobody can answer - is recorded as a refusal
        whose reason explains how approval could be obtained. The node
        writes state exactly once at the end and defers its audit events
        to that same completing pass, so a resume replays the node from
        the top without double-logging and the interrupt lands on the
        same call site with the same id.
        """
        last = state["messages"][-1]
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
            call_id = call["id"]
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
            verdict = effective_policy.decide(call["name"], call["args"])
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

        A replay of this node (a resumed run re-executes the interrupted
        superstep) reaches ``enter`` with the original call ids: the
        journal decides what happens next, not the policy and not a
        guess - a recorded outcome is returned as-is, an unfinished claim
        is refused as uncertain, and only an unclaimed call runs.
        Agent-state tools (the task list) bypass the journal on purpose:
        they have no side effect outside the graph state, the checkpoint
        is their durable record, and replaying them reproduces the same
        whole-list replacement idempotently.
        """
        last = state["messages"][-1]
        decisions = state.get("pending_decisions") or {}
        thread_id = str(config["configurable"]["thread_id"])

        async def run_one(call: dict) -> ToolMessage:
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
                return ToolMessage(
                    content=outcome.result_content,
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
        results = await asyncio.gather(*(run_one(call) for call in last.tool_calls))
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
                    update["todos"] = json.loads(msg.content)["todos"]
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

        messages_out: list = []
        streak = repeat_error_streak(state["messages"])
        if streak is not None:
            tool, code, count = streak
            ev(log, "context.repeat_error", tool=tool, code=code, count=count)
            messages_out.append(repeat_error_message(tool, code, count))
        # The trigger estimates what the model actually consumes, not
        # just the channel: the fixed per-turn blocks (system prompt,
        # project instructions) ride on every call, and a large AGENTS.md
        # must count toward the budget it competes with. Bound tool
        # schemas are a small constant the threshold's headroom absorbs.
        fixed_prompt_messages: list = [SystemMessage(content=SYSTEM_PROMPT)]
        if memory_block is not None:
            fixed_prompt_messages.append(SystemMessage(content=memory_block))
        if agents_md_block is not None:
            fixed_prompt_messages.append(SystemMessage(content=agents_md_block))
        history_for_estimate = [*fixed_prompt_messages, *state["messages"]]
        if estimate_history_tokens(history_for_estimate) > context_threshold_tokens:
            before = estimate_history_tokens(history_for_estimate)
            kept, removals = compact_history(state["messages"], context_target_tokens)
            ev(
                log,
                "context.compact",
                before_tokens=before,
                after_tokens=estimate_history_tokens(
                    [*fixed_prompt_messages, *kept]
                ),
                dropped=len(removals),
            )
            messages_out.extend(removals)
        if messages_out:
            update["messages"] = messages_out
        return update

    def route_after_manage(state: AgentState) -> Literal["model", "__end__"]:
        """Continue to the model unless the tool-round budget is spent."""
        if int(state.get("tool_rounds") or 0) >= max_tool_rounds:
            return END
        return "model"

    bound_model = model.bind_tools(tools)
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
