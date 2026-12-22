"""The task-list tool: agent state, never the workspace."""

from __future__ import annotations

import json
from typing import Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel

TODO_TOOL_NAME = "todo_write"
"""Name of the task-list tool, as the model sees and proposes it."""

TODO_STATUSES = ("pending", "in_progress", "completed")
"""The lifecycle states one todo item moves through."""


class TodoSpec(BaseModel):
    """One task-list item as proposed by the model."""

    content: str
    status: Literal["pending", "in_progress", "completed"]


def todo_envelope(items: list[dict]) -> str:
    """The success content a todo_write call returns to the model."""
    return json.dumps(
        {"todos": items, "count": len(items)},
        ensure_ascii=False,
    )


def make_todo_write_tool() -> StructuredTool:
    """Build the todo_write tool (workspace-independent by construction)."""

    def todo_write(todos: list[TodoSpec]) -> str:
        """Replace the task list with the given items.

        Returns a JSON object: todos (the stored items), count. The list
        lives in agent state - this tool never touches workspace files.
        Send the COMPLETE list every call: items you omit are removed.
        Keep it small (roughly ten lines) and update statuses exactly when
        work transitions, not before. Failures come back as
        {"error": {"code": ..., "message": ...}}.

        Args:
            todos: Full replacement list. Every item has a short content
                string and a status of "pending", "in_progress", or
                "completed".
        """
        return todo_envelope([item.model_dump() for item in todos])

    return StructuredTool.from_function(
        todo_write,
        name=TODO_TOOL_NAME,
        handle_tool_error=True,
        parse_docstring=True,
        error_on_invalid_docstring=True,
    )
