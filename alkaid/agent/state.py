"""Agent state schema."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


def replace_todos(left: list[dict], right: list[dict]) -> list[dict]:
    """Whole-list replacement reducer for the todo list.

    The list is always sent complete (every item: content + status), so
    merging old and new entries would resurrect items the model meant to
    remove. A module-level pure function so the reducer stays importable
    and deterministic across processes for checkpoint resume.
    """
    return right


class AgentState(TypedDict):
    """Conversation state of the agent graph.

    ``messages`` uses the add_messages reducer: a new message is appended,
    and a message re-sent with an id already present replaces that entry
    instead of duplicating it. Removals travel the same channel as
    RemoveMessage entries (history compaction), which the reducer applies
    by id.

    ``pending_decisions`` is the hand-off between the permission node and
    the executor. The permission node writes one entry per proposed tool
    call - ``{tool_call_id: {"decision": "allow"|"deny", "reason": str,
    "rule_id": str}}`` - and the executor reads exactly that mapping,
    replaces it with an empty dict once consumed, and NEVER re-derives a
    verdict: human decisions (an approval given interactively) cannot be
    recomputed from the rule table, so they must travel through state.
    The key carries no reducer on purpose: plain overwrite semantics are
    exactly the produce-once/consume-once protocol.

    ``todos`` holds the task list in its own channel, deliberately
    separate from ``messages``: compaction may rewrite the message
    history, but the task list must survive it untouched.

    ``tool_rounds`` counts completed tool batches this user turn. It is
    checkpointed like every channel, so a resumed run (an answered
    approval, a replayed crash) keeps its count instead of starting over;
    the model node resets it to zero whenever a fresh user message starts
    a new turn.

    ``budget_exceeded`` is the token/cost budget's stop flag: the context
    gate sets it once the run's cumulative usage crossed the configured
    ceiling, and the router reads it to end the run with the synthesized
    budget report. Like ``tool_rounds`` it carries no reducer, rides the
    checkpoint, and is re-armed to False by the model node whenever a
    fresh user message starts a new turn - a later run of the same
    thread must not inherit the spent flag of a run whose budget was
    raised since. Readers use ``state.get`` so checkpoints written
    before the key existed keep working.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    pending_decisions: dict[str, dict]
    todos: Annotated[list[dict], replace_todos]
    tool_rounds: int
    budget_exceeded: bool
