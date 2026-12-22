"""Unit tests for the task-list tool (schema, validation, round trip)."""

import json

import pytest
from langchain_core.messages import ToolMessage
from pydantic import ValidationError

from alkaid.agent.state import replace_todos
from alkaid.agent.todo import (
    TODO_TOOL_NAME,
    TodoSpec,
    make_todo_write_tool,
    todo_envelope,
)


def test_todo_spec_requires_content_and_a_known_status():
    for status in ("pending", "in_progress", "completed"):
        assert TodoSpec(content="fix mean()", status=status).status == status
    with pytest.raises(ValidationError):
        TodoSpec(content="x")  # status is required, not defaulted


def test_todo_spec_rejects_unknown_status():
    with pytest.raises(ValidationError):
        TodoSpec(content="x", status="done")


def test_replace_todos_is_whole_list_replacement():
    old = [{"content": "a", "status": "completed"}]
    new = [{"content": "b", "status": "in_progress"}]
    assert replace_todos(old, new) is new
    assert replace_todos(old, []) == []


def test_envelope_reports_count_and_items():
    payload = json.loads(todo_envelope([{"content": "a", "status": "pending"}]))
    assert payload == {"todos": [{"content": "a", "status": "pending"}], "count": 1}


def test_tool_schema_is_model_ready(tmp_path):
    tool = make_todo_write_tool()
    assert tool.name == TODO_TOOL_NAME
    assert tool.handle_tool_error is True
    schema = tool.tool_call_schema.model_json_schema()
    assert schema["required"] == ["todos"]
    assert schema["properties"]["todos"]["description"]
    # The send-the-whole-list contract must reach the model: it lives in
    # the pre-Args description blocks.
    assert "COMPLETE list" in tool.description
    assert '"error"' in tool.description


async def test_tool_returns_success_envelope_through_a_tool_call(tmp_path):
    """The executor invokes tools with the full tool-call dict; the task
    list must come back as a success ToolMessage whose JSON content is
    exactly what the todos-state write-back parses."""
    tool = make_todo_write_tool()
    result = await tool.ainvoke(
        {
            "name": TODO_TOOL_NAME,
            "args": {"todos": [{"content": "a", "status": "in_progress"}]},
            "id": "call_t1",
            "type": "tool_call",
        }
    )
    assert isinstance(result, ToolMessage)
    assert result.status == "success"
    assert json.loads(result.content) == {
        "todos": [{"content": "a", "status": "in_progress"}],
        "count": 1,
    }
