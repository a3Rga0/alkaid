"""The filesystem tool registry is read-only by construction.

Two guards: the registry hands the agent exactly the four read-only tool
names, and the tool module's source contains no mutating filesystem calls
at all - checked via AST, so comments and docstrings cannot mask them.
The git views get the same discipline plus an argv guard: the only git
subcommands reachable in code are status and diff.
"""

import ast
from pathlib import Path

from alkaid.tools.filesystem import make_filesystem_tools
from alkaid.tools.git_tools import make_git_tools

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


def _no_mutating_file_api(source_path: Path) -> None:
    """Assert the module at source_path never mutates the filesystem."""
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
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


def _string_constants_excluding_docstrings(tree: ast.AST) -> set[str]:
    """String literals in the module except docstrings and dict keys.

    Dict keys name envelope fields ("branch", "entries"), not argv
    tokens; excluding them keeps the subcommand scan about argv."""
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            first = node.body[0] if node.body else None
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                doc_ids.add(id(first.value))
    dict_key_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key in node.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    dict_key_ids.add(id(key))
    return {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in doc_ids
        and id(node) not in dict_key_ids
    }


GIT_MUTATING_SUBCOMMANDS = {
    "add", "commit", "push", "pull", "checkout", "switch", "reset", "clean",
    "stash", "rebase", "merge", "restore", "rm", "mv", "apply", "am", "tag",
    "branch", "worktree", "cherry-pick", "revert", "filter-branch",
}
GIT_READ_SUBCOMMANDS = {"status", "diff", "--porcelain=v1", "-b", "--cached", "--"}


LSP_SOURCE = Path(__file__).parents[2] / "alkaid" / "tools" / "lsp.py"


def test_lsp_read_names_exact():
    """The LSP toolset's name constants partition exactly: three
    observers, one mutator, nothing else."""
    from alkaid.tools.lsp import (
        LSP_EDIT_TOOL_NAMES,
        LSP_READ_TOOL_NAMES,
        LSP_TOOL_NAMES,
    )

    assert LSP_READ_TOOL_NAMES == {"lsp_definition", "lsp_references", "lsp_diagnostics"}
    assert LSP_EDIT_TOOL_NAMES == {"lsp_rename"}
    assert LSP_TOOL_NAMES == LSP_READ_TOOL_NAMES | LSP_EDIT_TOOL_NAMES
    assert "lsp_rename" not in LSP_READ_TOOL_NAMES


def test_lsp_module_writes_only_via_the_atomic_edit_helper():
    """The LSP module itself never mutates the filesystem: the rename's
    writes go through file_edit's atomic-write helper under its lock, so
    the static no-mutating-call guard holds for lsp.py too, and the two
    rails it must ride are actually referenced."""
    _no_mutating_file_api(LSP_SOURCE)
    source = LSP_SOURCE.read_text(encoding="utf-8")
    assert "_atomic_write_bytes" in source
    assert "_reject_protected_path" in source
    assert "_EDIT_LOCK" in source


def test_git_registry_hands_out_exactly_the_two_views(tmp_path: Path):
    tools = make_git_tools(tmp_path)
    assert {tool.name for tool in tools} == {"git_status", "git_diff"}
    for tool in tools:
        assert tool.handle_tool_error is True, tool.name
        for param, spec in tool.tool_call_schema.model_json_schema()["properties"].items():
            assert spec.get("description"), f"{tool.name}.{param} has no model-visible description"
        assert "Returns a JSON object" in tool.description, tool.name


def test_git_module_calls_no_mutating_file_api():
    source = Path(__file__).parents[2] / "alkaid" / "tools" / "git_tools.py"
    _no_mutating_file_api(source)


def test_git_module_argv_only_reaches_read_subcommands():
    """The only git subcommands present in code literals are the read-only
    ones; anything mutating (add, commit, checkout, ...) must not appear
    as an argv token anywhere in the module. Docstrings are excluded so
    prose mentioning git concepts cannot mask or fake the check."""
    source = Path(__file__).parents[2] / "alkaid" / "tools" / "git_tools.py"
    constants = _string_constants_excluding_docstrings(ast.parse(source.read_text(encoding="utf-8")))
    assert GIT_READ_SUBCOMMANDS <= constants, "the read-only argv set changed shape"
    leaked = constants & GIT_MUTATING_SUBCOMMANDS
    assert not leaked, f"mutating git subcommand tokens reachable in argv: {leaked}"