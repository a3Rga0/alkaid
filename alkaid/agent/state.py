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
    """

    messages: Annotated[list[AnyMessage], add_messages]
