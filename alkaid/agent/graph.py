"""The agent graph: model, permission gate, and tool executor.

Shape::

    START -> model -> (router) -> permission -> executor -> model -> ... -> END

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
import logging
from collections import Counter
from pathlib import Path
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from alkaid.agent.prompts import SYSTEM_PROMPT
from alkaid.agent.state import AgentState
from alkaid.permissions.policy import PermissionPolicy, remember_entry_for
from alkaid.runlog import ev
from alkaid.runtime.ledger import IntentLedger, LedgerProtocol
from alkaid.tools._cage import error_payload
from alkaid.tools.file_edit import make_file_edit_tools
from alkaid.tools.filesystem import make_filesystem_tools
from alkaid.tools.shell import make_run_command_tool

log = logging.getLogger("alkaid.agent.graph")

RECURSION_LIMIT = 40
"""Superstep budget per run. Kept far below the library default (10007) so
a runaway tool-calling loop fails fast instead of burning steps and tokens.
Applied via the top-level ``recursion_limit`` config key, not inside
``configurable``."""

EXECUTION_UNCERTAIN_MESSAGE = (
    "a previous attempt of this tool call may have run, but its outcome was "
    "never recorded; do not assume success or failure - inspect the current "
    "state first, then propose a fresh tool call if the work is still needed"
)
"""Wording of the structured refusal returned for a call whose journal
record says the effect started but no outcome was ever recorded."""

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


def build_agent(
    model: BaseChatModel,
    workspace: str | Path,
    *,
    policy: PermissionPolicy | None = None,
    ledger: LedgerProtocol | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    ask_interrupts: bool = False,
) -> CompiledStateGraph:
    """Compile the three-node agent graph (model, permission, executor).

    ``model`` is any chat model; bind_tools is called here. Test doubles may
    implement bind_tools as a no-op returning themselves, which keeps the
    graph code identical between real and scripted-model runs. The toolset
    spans the read-only filesystem tools, the file-editing tools, and the
    shell tool; every proposed call passes the permission gate first.
    ``policy`` defaults to the default-mode rule table, ``ledger`` to a
    fresh in-memory intent journal, and ``checkpointer`` to a fresh
    in-memory saver (a ``thread_id`` in ``configurable`` is then required).
    A durable journal/checkpointer pair (the SQLite implementations) makes
    the same graph resumable across process restarts.
    ``ask_interrupts`` decides what the gate does with a call that needs
    approval: pause the graph with one interrupt for the whole batch of
    pending asks (a human answers and the run resumes), or refuse it
    outright with a reason saying how approval could be obtained.
    """
    workspace_path = Path(workspace).resolve()
    tools = [
        *make_filesystem_tools(workspace_path),
        *make_file_edit_tools(workspace_path),
        make_run_command_tool(workspace_path),
    ]
    tools_by_name = {tool.name: tool for tool in tools}
    effective_policy = policy if policy is not None else PermissionPolicy()
    effective_ledger: LedgerProtocol = ledger if ledger is not None else IntentLedger()

    async def call_model(state: AgentState, config: RunnableConfig) -> dict:
        """One model turn: prepend the system prompt and return the response."""
        # The system prompt is prepended on every model turn instead of
        # living in state, so it can never be trimmed or duplicated later.
        prompt = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        response = await bound_model.ainvoke(prompt, config)
        return {"messages": [response]}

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
                details = "; ".join(
                    f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()[:3]
                )
                payload = error_payload("INVALID_ARGUMENT", f"invalid arguments: {details}")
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
        return {"messages": list(results), "pending_decisions": {}}

    bound_model = model.bind_tools(tools)
    builder = StateGraph(AgentState)
    builder.add_node("model", call_model)
    builder.add_node("permission", permission_node)
    builder.add_node("executor", executor_node)
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", route_after_model, ["permission", END])
    builder.add_edge("permission", "executor")
    builder.add_edge("executor", "model")
    return builder.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())
