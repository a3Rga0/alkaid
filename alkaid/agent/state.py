"""Agent state schema."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Conversation state of the agent graph.

    ``messages`` uses the add_messages reducer: a new message is appended,
    and a message re-sent with an id already present replaces that entry
    instead of duplicating it.

    ``pending_decisions`` is the hand-off between the permission node and
    the executor. The permission node writes one entry per proposed tool
    call - ``{tool_call_id: {"decision": "allow"|"deny", "reason": str,
    "rule_id": str}}`` - and the executor reads exactly that mapping,
    replaces it with an empty dict once consumed, and NEVER re-derives a
    verdict: human decisions (an approval given interactively) cannot be
    recomputed from the rule table, so they must travel through state.
    The key carries no reducer on purpose: plain overwrite semantics are
    exactly the produce-once/consume-once protocol.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    pending_decisions: dict[str, dict]
