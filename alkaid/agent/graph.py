"""The agent graph: a model node, a router, and a tool executor.

Shape::

    START -> model -> (router) -> tools -> model -> ... -> END

The model node proposes tool calls; the router sends execution to the tool
executor when the last message carries tool calls and to END otherwise.
This is the classic ReAct loop expressed as a two-node StateGraph.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from alkaid.agent.prompts import SYSTEM_PROMPT
from alkaid.agent.state import AgentState
from alkaid.tools.file_edit import make_file_edit_tools
from alkaid.tools.filesystem import make_filesystem_tools

RECURSION_LIMIT = 40
"""Superstep budget per run. Kept far below the library default (10007) so
a runaway tool-calling loop fails fast instead of burning steps and tokens.
Applied via the top-level ``recursion_limit`` config key, not inside
``configurable``."""


def route_after_model(state: AgentState) -> Literal["tools", "__end__"]:
    """Continue to the tool executor iff the model proposed tool calls.

    Equivalent to langgraph.prebuilt.tools_condition, kept handwritten for
    explicit control. The router runs only after the model node, where the
    last message is the AIMessage just produced; the tools node returns to
    the model through an unconditional edge, so every call batch is followed
    by exactly one model turn. The annotation declares the destinations
    ("__end__" is the value langgraph's END holds) so graph introspection
    can resolve the conditional edge's ends.
    """
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return END


def build_agent(model: BaseChatModel, workspace: str | Path) -> CompiledStateGraph:
    """Compile the two-node agent graph.

    ``model`` is any chat model; bind_tools is called here. Test doubles may
    implement bind_tools as a no-op returning themselves, which keeps the
    graph code identical between real and scripted-model runs. The toolset
    spans the read-only filesystem tools and the file-editing tools; every
    proposed call runs through ToolNode unchanged.
    """
    tools = [*make_filesystem_tools(workspace), *make_file_edit_tools(workspace)]
    bound_model = model.bind_tools(tools)
    tool_executor = ToolNode(tools)

    def call_model(state: AgentState, config: RunnableConfig) -> dict:
        """One model turn: prepend the system prompt and return the response."""
        # The system prompt is prepended on every model turn instead of
        # living in state, so it can never be trimmed or duplicated later.
        prompt = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        response = bound_model.invoke(prompt, config)
        return {"messages": [response]}

    builder = StateGraph(AgentState)
    builder.add_node("model", call_model)
    builder.add_node("tools", tool_executor)
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", route_after_model, ["tools", END])
    builder.add_edge("tools", "model")
    return builder.compile()
