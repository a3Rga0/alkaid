"""The filesystem tool registry is read-only by construction.

Two guards: the registry hands the agent exactly the four read-only tool
names, and the tool module's source contains no mutating filesystem calls
at all - checked via AST, so comments and docstrings cannot mask them.
"""

import ast
from pathlib import Path

from alkaid.tools.filesystem import make_filesystem_tools

READ_ONLY_TOOL_NAMES = {"read_file", "list_files", "search_text", "glob_files"}
WRITE_TOOL_NAMES = {
    "write_file",
    "replace_in_file",
    "edit_file",
    "multi_edit",
    "create_file",
    "delete_file",
    "remove_file",
    "move_file",
    "rename_file",
    "run_command",
    "execute_command",
    "shell",
}

MUTATING_FILE_API = {
    "write_bytes",
    "write_text",
    "append_bytes",
    "append_text",
    "unlink",
    "rmdir",
    "mkdir",
    "rename",
    "chmod",
    "chown",
    "symlink",
    "hardlink_to",
    "link_to",
    "touch",
    "truncate",
    "remove",
    "removedirs",
    "makedirs",
    "mkfifo",
    "mknod",
    # the shutil/os module-level movers and copiers
    "rmtree",
    "move",
    "copy",
    "copy2",
    "copyfile",
    "copytree",
    "copystat",
    "link",
    "open",
}
MUTATING_BUILTIN_CALLS = {"open"}


def test_registry_hands_out_exactly_the_read_only_tools(tmp_path: Path):
    tools = make_filesystem_tools(tmp_path)
    names = {tool.name for tool in tools}
    assert names == READ_ONLY_TOOL_NAMES
    assert not names & WRITE_TOOL_NAMES


def test_read_tool_module_calls_no_mutating_file_api():
    source_path = Path(__file__).parents[2] / "alkaid" / "tools" / "filesystem.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
            # "replace" is excluded from the blanket set because str.replace is
            # routine; os.replace is still caught via its os-module receiver.
            # Path.replace on a plain variable name is a documented residual
            # gap of this static check - the receiver type is not decidable.
            receiver_is_os_module = isinstance(func.value, ast.Name) and func.value.id == "os"
            mutating = func.attr in MUTATING_FILE_API or (
                func.attr == "replace" and receiver_is_os_module
            )
            label = f".{func.attr}()"
        elif isinstance(func, ast.Name):
            mutating = func.id in MUTATING_BUILTIN_CALLS
            label = f"{func.id}()"
        else:
            continue
        if mutating:
            raise AssertionError(
                f"mutating call {label} in {source_path.name}: "
                "the read-only tool module must never mutate the workspace"
            )


def test_tool_wiring_surfaces_errors_and_documents_arguments(tmp_path: Path):
    """Errors must become ToolMessages (handle_tool_error) instead of
    crashing the run, and Args descriptions must reach the model-visible
    schema (parse_docstring)."""
    tools = {tool.name: tool for tool in make_filesystem_tools(tmp_path)}
    assert set(tools) == READ_ONLY_TOOL_NAMES
    for name, tool in tools.items():
        assert tool.handle_tool_error is True, name
        schema = tool.tool_call_schema.model_json_schema()
        for param, spec in schema["properties"].items():
            assert spec.get("description"), f"{name}.{param} has no model-visible description"
        # The envelope description must sit above the Args: section: with
        # parse_docstring the model-visible tool description is built from
        # pre-Args blocks only, so text below Args: never reaches the model.
        assert "Returns a JSON object" in tool.description, name
        assert '"error"' in tool.description, name
    assert tools["read_file"].tool_call_schema.model_json_schema()["required"] == ["path"]
    assert tools["search_text"].tool_call_schema.model_json_schema()["required"] == ["pattern"]
    assert tools["glob_files"].tool_call_schema.model_json_schema()["required"] == ["pattern"]
    assert tools["list_files"].tool_call_schema.model_json_schema().get("required", []) == []