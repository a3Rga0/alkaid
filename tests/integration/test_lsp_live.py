"""Live integration tests for the LSP tools against the bundled server.

The real basedpyright language server runs as a real child process -
direct exec of the wheel-bundled Node and server bundle, no PATH
resolution, no network - so these tests are the contract net for server
behavior drift: definition and reference line numbers, a planted type
error's exact line, and rename byte counts. A client is bound to the
event loop that started it, so each server-using test owns its whole
lifecycle inside one function-scoped loop (the shared fixture is the
read-only workspace, not the server); the cases that need no server
drive a stub pool or a patched resolver instead and run everywhere.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import ToolException

from alkaid.agent.graph import RECURSION_LIMIT, build_agent
from alkaid.lsp import manager as manager_module
from alkaid.lsp.client import resolve_server_command
from alkaid.lsp.manager import LspPool, path_to_uri
from alkaid.permissions.policy import PermissionPolicy
from alkaid.tools import lsp as lsp_module
from alkaid.tools.lsp import make_lsp_tools

needs_server = pytest.mark.skipif(
    resolve_server_command() is None,
    reason="basedpyright wheels not installed in this environment",
)
"""Per-test gate for the cases that spawn the real server. The two
cases that patch the resolver themselves run in every environment, so
the module-level skipif that used to swallow them is gone."""

LIB_TEXT = "def shared_helper(value: int) -> int:\n    return value\n"
APP_TEXT = (
    "from lib import shared_helper\n"
    "\n"
    "\n"
    "def run() -> int:\n"
    "    return shared_helper(41)\n"
)
BROKEN_TEXT = (
    "def uses_numbers() -> int:\n"
    "    assigned: int = \"not a number\"\n"
    "    return assigned\n"
)

HELPER_CALL_LINE = 5  # "    return shared_helper(41)" after two blank lines
HELPER_CALL_COLUMN = 12  # 1-based: four spaces + "return " is 11 chars
HELPER_DEF_COLUMN = 5  # 1-based: "def " is four chars
TYPE_ERROR_LINE = 2


def _write_project(workspace: Path) -> Path:
    (workspace / "lib.py").write_text(LIB_TEXT, encoding="utf-8", newline="\n")
    (workspace / "app.py").write_text(APP_TEXT, encoding="utf-8", newline="\n")
    (workspace / "broken.py").write_text(BROKEN_TEXT, encoding="utf-8", newline="\n")
    return workspace


@pytest.fixture(scope="module")
def live_workspace(tmp_path_factory) -> Path:
    """The shared read-only project: no test that uses it writes."""
    return _write_project(tmp_path_factory.mktemp("lsp-live"))


@contextlib.asynccontextmanager
async def _live_tool_set(workspace: Path) -> AsyncIterator[dict]:
    """The four tools over one freshly started server, closed after."""
    tools = {tool.name: tool for tool in make_lsp_tools(workspace)}
    assert set(tools) == {
        "lsp_definition",
        "lsp_references",
        "lsp_diagnostics",
        "lsp_rename",
    }
    try:
        yield tools
    finally:
        await manager_module.aclose_all_pools()


async def _call(tool, **kwargs) -> dict:
    return json.loads(await tool.coroutine(**kwargs))


async def _poll_for_a_settled_answer(tool, **kwargs) -> dict:
    """Call a live tool until its answer reflects a warmed-up index.

    A freshly started server answers empty (or refuses a rename as
    unverifiable) while its workspace index builds; the tool's own one
    re-ask covers the usual window, and this poll covers the stretch a
    loaded machine adds to it. Only the documented warm-up shapes retry
    - an empty result, or the rename's not-settled refusal, whose
    message says to try again - everything else propagates."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 10.0
    while True:
        try:
            payload = await _call(tool, **kwargs)
        except ToolException as e:
            if json.loads(str(e))["error"]["code"] != "RENAME_INCONSISTENT":
                raise
            payload = None
        if payload is not None and (
            payload.get("count", 0) >= 1 or payload.get("changed_files")
        ):
            return payload
        if loop.time() > deadline:
            pytest.fail(f"the language server never settled: {payload}")
        await asyncio.sleep(0.5)


@needs_server
async def test_definition_jumps_to_the_exact_definition_line(live_workspace: Path):
    async with _live_tool_set(live_workspace) as tools:
        payload = await _poll_for_a_settled_answer(
            tools["lsp_definition"],
            file="app.py",
            line=HELPER_CALL_LINE,
            column=HELPER_CALL_COLUMN,
        )
    definition = payload["definitions"][0]
    assert definition["path"] == "lib.py"
    assert definition["line"] == 1
    assert definition["character"] == HELPER_DEF_COLUMN
    assert definition["end_character"] == HELPER_DEF_COLUMN + len("shared_helper")


@needs_server
async def test_references_list_exact_lines(live_workspace: Path):
    async with _live_tool_set(live_workspace) as tools:
        payload = await _poll_for_a_settled_answer(
            tools["lsp_references"],
            file="lib.py",
            line=1,
            column=HELPER_DEF_COLUMN,
        )
    assert payload["count"] >= 1
    lines = {(entry["path"], entry["line"]) for entry in payload["references"]}
    # The import (line 1) and the call (line 5) are the only references.
    assert lines == {("app.py", 1), ("app.py", HELPER_CALL_LINE)}
    call_entry = next(
        entry for entry in payload["references"] if entry["line"] == HELPER_CALL_LINE
    )
    assert call_entry["character"] == HELPER_CALL_COLUMN


@needs_server
async def test_diagnostics_report_the_exact_error_line(live_workspace: Path):
    async with _live_tool_set(live_workspace) as tools:
        payload = await _poll_for_a_settled_answer(
            tools["lsp_diagnostics"], file="broken.py"
        )
    assert payload["count"] >= 1
    on_the_planted_line = [
        entry for entry in payload["diagnostics"] if entry["line"] == TYPE_ERROR_LINE
    ]
    assert on_the_planted_line, payload
    assert any(entry["severity"] == "error" for entry in on_the_planted_line)
    assert all(
        entry["line"] == TYPE_ERROR_LINE for entry in payload["diagnostics"]
    ), payload


@needs_server
async def test_rename_rewrites_every_occurrence(tmp_path: Path):
    workspace = tmp_path / "rename-project"
    workspace.mkdir()
    _write_project(workspace)
    async with _live_tool_set(workspace) as tools:
        payload = await _poll_for_a_settled_answer(
            tools["lsp_rename"],
            file="lib.py",
            line=1,
            column=HELPER_DEF_COLUMN,
            new_name="renamed_helper",
        )
        assert set(payload["changed_files"]) == {"app.py", "lib.py"}
        assert payload["edits_count"] >= 2
        new_app = (workspace / "app.py").read_text(encoding="utf-8")
        new_lib = (workspace / "lib.py").read_text(encoding="utf-8")
        assert "shared_helper" not in new_app
        assert "shared_helper" not in new_lib
        assert new_lib.count("renamed_helper") >= 1
        assert new_app.count("renamed_helper") + new_lib.count("renamed_helper") >= 2
        # The call site still sits on its exact line - nothing but the name moved.
        assert new_app.splitlines()[HELPER_CALL_LINE - 1] == "    return renamed_helper(41)"


# -- cases that need no live server ------------------------------------------


class _StubClient:
    """The client surface the manager consumes, canned."""

    def __init__(self, request_results: dict) -> None:
        self.capabilities: dict = {}
        self.handlers: dict[str, object] = {}
        self.request_results = request_results

    def add_notification_handler(self, method: str, callback: object) -> None:
        self.handlers[method] = callback

    async def request(
        self, method: str, params: object = None, *, timeout_s: float | None = None
    ) -> object:
        return self.request_results.get(method)

    async def notify(self, method: str, params: object = None) -> None:
        return None

    async def aclose(self) -> None:
        return None


@needs_server
async def test_rename_refuses_edits_outside_the_cage(
    live_workspace: Path, tmp_path: Path
):
    """A WorkspaceEdit naming one file outside the workspace refuses the
    whole rename: both the in-cage and the out-of-cage target keep their
    exact bytes."""
    outside = tmp_path / "outside-target.py"
    outside.write_text("shared_helper = 1\n", encoding="utf-8", newline="\n")
    outside_before = outside.read_bytes()
    app_before = (live_workspace / "app.py").read_bytes()

    async def factory(root: Path) -> _StubClient:
        return _StubClient(
            {
                "textDocument/references": [
                    {
                        "uri": path_to_uri(live_workspace / "app.py"),
                        "range": {
                            "start": {
                                "line": HELPER_CALL_LINE - 1,
                                "character": HELPER_CALL_COLUMN - 1,
                            },
                            "end": {
                                "line": HELPER_CALL_LINE - 1,
                                "character": HELPER_CALL_COLUMN - 1
                                + len("shared_helper"),
                            },
                        },
                    }
                ],
                "textDocument/rename": {
                    "changes": {
                        path_to_uri(live_workspace / "app.py"): [
                            {
                                "range": {
                                    "start": {
                                        "line": HELPER_CALL_LINE - 1,
                                        "character": HELPER_CALL_COLUMN - 1,
                                    },
                                    "end": {
                                        "line": HELPER_CALL_LINE - 1,
                                        "character": HELPER_CALL_COLUMN - 1
                                        + len("shared_helper"),
                                    },
                                },
                                "newText": "renamed_helper",
                            }
                        ],
                        path_to_uri(outside): [
                            {
                                "range": {
                                    "start": {"line": 0, "character": 0},
                                    "end": {"line": 0, "character": 13},
                                },
                                "newText": "renamed_helper",
                            }
                        ],
                    }
                },
            }
        )

    pool = LspPool(client_factory=factory)
    tools = {tool.name: tool for tool in make_lsp_tools(live_workspace, pool=pool)}
    try:
        with pytest.raises(ToolException) as raised:
            await tools["lsp_rename"].coroutine(
                file="app.py",
                line=HELPER_CALL_LINE,
                column=HELPER_CALL_COLUMN,
                new_name="renamed_helper",
            )
        assert json.loads(str(raised.value))["error"]["code"] == "PATH_OUTSIDE_WORKSPACE"
        assert (live_workspace / "app.py").read_bytes() == app_before
        assert outside.read_bytes() == outside_before
    finally:
        await pool.aclose_all()


class _NoOpBindModel(FakeMessagesListChatModel):
    """Accepts bind_tools as a no-op, like the graph fakes."""

    def bind_tools(self, tools, **kwargs):
        return self


async def test_missing_server_registers_no_tools_and_the_run_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    workspace = tmp_path / "plain-python"
    workspace.mkdir()
    (workspace / "main.py").write_text("x = 1\n", encoding="utf-8", newline="\n")
    monkeypatch.setattr(lsp_module, "resolve_server_command", lambda: None)
    assert make_lsp_tools(workspace) == []

    model = _NoOpBindModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lsp_definition",
                        "args": {"file": "main.py", "line": 1},
                        "id": "d1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="the LSP tools are not available here"),
        ]
    )
    graph = build_agent(model, workspace, policy=PermissionPolicy(mode="default"))
    config = {
        "recursion_limit": RECURSION_LIMIT,
        "configurable": {"thread_id": "lsp-live-unavailable"},
    }
    final_state = None
    async for _update in graph.astream(
        {"messages": [HumanMessage(content="where does x come from?")]},
        config,
        stream_mode="updates",
    ):
        final_state = graph.get_state(config)
    messages = final_state.values["messages"]
    refusal = next(
        m for m in messages if isinstance(m, ToolMessage) and m.tool_call_id == "d1"
    )
    assert refusal.status == "error"
    assert json.loads(refusal.content)["error"]["code"] == "PERMISSION_DENIED"
    assert messages[-1].content == "the LSP tools are not available here"


async def test_spawn_failure_is_a_structured_error_and_the_run_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A server command that cannot spawn - here a resolver pointed at a
    nonexistent binary - surfaces as the client's typed unavailable
    error, reaches the model as a structured error envelope, and ends
    the run normally: a dead language server is a tool failure, never a
    crashed agent."""
    workspace = tmp_path / "plain-python"
    workspace.mkdir()
    (workspace / "main.py").write_text("x = 1\n", encoding="utf-8", newline="\n")
    bad_command = [str(tmp_path / "no-such" / "node.exe"), "--stdio"]
    monkeypatch.setattr(lsp_module, "resolve_server_command", lambda: bad_command)
    monkeypatch.setattr(manager_module, "resolve_server_command", lambda: bad_command)
    tools = make_lsp_tools(workspace)
    assert len(tools) == 4

    model = _NoOpBindModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lsp_definition",
                        "args": {"file": "main.py", "line": 1},
                        "id": "d1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="the language server could not start"),
        ]
    )
    graph = build_agent(model, workspace, policy=PermissionPolicy(mode="default"))
    config = {
        "recursion_limit": RECURSION_LIMIT,
        "configurable": {"thread_id": "lsp-live-spawn-failure"},
    }
    final_state = None
    async for _update in graph.astream(
        {"messages": [HumanMessage(content="where does x come from?")]},
        config,
        stream_mode="updates",
    ):
        final_state = graph.get_state(config)
    messages = final_state.values["messages"]
    failure = next(
        m for m in messages if isinstance(m, ToolMessage) and m.tool_call_id == "d1"
    )
    assert failure.status == "error"
    error = json.loads(failure.content)["error"]
    assert error["code"] == "LSP_UNAVAILABLE"
    assert "cannot start the language server" in error["message"]
    assert messages[-1].content == "the language server could not start"
