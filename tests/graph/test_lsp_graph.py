"""Graph-level flow for the LSP tools: the full model -> permission ->
executor chain over a stubbed language-server pool.

The default pool is swapped for one whose client factory hands out an
in-process stub (canned request results, diagnostics pushed on open),
so build_agent's always-mounted LSP toolset runs through the real graph
nodes with no server process. What is under test is the wiring: a read
tool sails through every mode, the rename asks like any edit and its
resume writes real bytes, and the diagnostics envelope reaches the
model with its caps disclosed.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from alkaid.agent.graph import RECURSION_LIMIT, build_agent
from alkaid.lsp import manager as manager_module
from alkaid.lsp.manager import LspPool, path_to_uri
from alkaid.permissions.policy import PermissionPolicy
from tests.graph.fakes import FakeToolCallingModel

APP_TEXT = "from lib import helper\n\nvalue = helper(1)\n"
LIB_TEXT = "def helper(value):\n    return value\n"
RENAMED_APP = "from lib import helper\n\nvalue = assist(1)\n"
RENAMED_LIB = "def assist(value):\n    return value\n"


def _tool_call(cid: str, name: str, args: dict) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": cid, "type": "tool_call"}]
    )


class StubClient:
    """The client surface the manager consumes, canned and recorded."""

    def __init__(self, request_results: dict | None = None, push_on_open=None) -> None:
        self.capabilities: dict = {}
        self.handlers: dict[str, object] = {}
        self.request_results: dict = request_results or {}
        self.push_on_open = push_on_open
        self.requests: list[tuple[str, object]] = []

    def add_notification_handler(self, method: str, callback: object) -> None:
        self.handlers[method] = callback

    async def request(
        self, method: str, params: object = None, *, timeout_s: float | None = None
    ) -> object:
        self.requests.append((method, params))
        return self.request_results.get(method)

    async def notify(self, method: str, params: object = None) -> None:
        # The diagnostics push is scheduled past the current step: the
        # manager registers the open document only after notify returns,
        # so a synchronous push would arrive before anybody could wait.
        if method == "textDocument/didOpen" and self.push_on_open is not None:
            uri = params["textDocument"]["uri"]

            def _push() -> None:
                callback = self.handlers.get("textDocument/publishDiagnostics")
                if callback is not None:
                    callback({"uri": uri, "diagnostics": self.push_on_open})

            asyncio.get_running_loop().call_soon(_push)

    async def aclose(self) -> None:
        return None


async def _stub_default_pool(monkeypatch, client: StubClient) -> LspPool:
    """Point the process-wide default pool at the stub client factory."""
    async def factory(root: Path) -> StubClient:
        return client

    pool = LspPool(client_factory=factory)
    monkeypatch.setattr(manager_module, "_POOL", pool)
    return pool


def _python_workspace(workspace: Path) -> Path:
    (workspace / "app.py").write_text(APP_TEXT, encoding="utf-8", newline="\n")
    (workspace / "lib.py").write_text(LIB_TEXT, encoding="utf-8", newline="\n")
    return workspace


async def _drain(graph, config: dict) -> list[dict]:
    payloads: list[dict] = []
    async for update in graph.astream(
        {"messages": [HumanMessage(content="go")]}, config, stream_mode="updates"
    ):
        for node, value in update.items():
            if node == "__interrupt__":
                payloads.extend(intr.value for intr in value or [])
    return payloads


def _config() -> dict:
    return {
        "recursion_limit": RECURSION_LIMIT,
        "configurable": {"thread_id": f"test-{uuid.uuid4().hex}"},
    }


def _tool_message(graph, config: dict, call_id: str) -> ToolMessage:
    return next(
        m
        for m in graph.get_state(config).values["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == call_id
    )


async def test_lsp_definition_runs_the_full_chain(workspace: Path, monkeypatch):
    root = _python_workspace(workspace)
    client = StubClient(
        {
            "textDocument/definition": [
                {
                    "uri": path_to_uri(root / "lib.py"),
                    "range": {
                        "start": {"line": 0, "character": 4},
                        "end": {"line": 0, "character": 10},
                    },
                }
            ]
        }
    )
    pool = await _stub_default_pool(monkeypatch, client)
    try:
        graph = build_agent(
            FakeToolCallingModel(
                responses=[
                    _tool_call(
                        "d1", "lsp_definition", {"file": "app.py", "line": 3}
                    ),
                    AIMessage(content="found it"),
                ]
            ),
            workspace,
            policy=PermissionPolicy(mode="default"),
        )
        config = _config()
        await _drain(graph, config)
        message = _tool_message(graph, config, "d1")
        assert message.status == "success"
        payload = json.loads(message.content)
        assert payload["definitions"] == [
            {
                "path": "lib.py",
                "line": 1,
                "character": 5,
                "end_line": 1,
                "end_character": 11,
            }
        ]
    finally:
        await pool.aclose_all()


async def test_lsp_key_material_file_is_refused_by_the_gate(
    workspace: Path, monkeypatch
):
    """The sensitive layers read the LSP tools' ``file`` argument: a
    diagnostics call naming key material is denied by the permission
    node in every mode - here under yolo, where plain reads ride the
    read allowance - and nothing is ever sent to a server."""
    root = _python_workspace(workspace)
    (root / "id_rsa").write_text("SECRET_TOKEN = 1\n", encoding="utf-8")
    client = StubClient()
    pool = await _stub_default_pool(monkeypatch, client)
    try:
        graph = build_agent(
            FakeToolCallingModel(
                responses=[
                    _tool_call("k1", "lsp_diagnostics", {"file": "id_rsa"}),
                    AIMessage(content="refused and reported"),
                ]
            ),
            workspace,
            policy=PermissionPolicy(mode="yolo"),
        )
        config = _config()
        await _drain(graph, config)
        message = _tool_message(graph, config, "k1")
        assert message.status == "error"
        payload = json.loads(message.content)
        assert payload["error"]["code"] == "PERMISSION_DENIED"
        assert "sensitive:key-material" in payload["error"]["message"]
        assert client.requests == []
    finally:
        await pool.aclose_all()


async def test_lsp_rename_asks_then_writes_real_bytes(workspace: Path, monkeypatch):
    root = _python_workspace(workspace)
    client = StubClient(
        {
            "textDocument/references": [
                {
                    "uri": path_to_uri(root / "app.py"),
                    "range": {
                        "start": {"line": 2, "character": 8},
                        "end": {"line": 2, "character": 14},
                    },
                },
                {
                    "uri": path_to_uri(root / "lib.py"),
                    "range": {
                        "start": {"line": 0, "character": 4},
                        "end": {"line": 0, "character": 10},
                    },
                },
            ],
            "textDocument/rename": {
                "changes": {
                    path_to_uri(root / "app.py"): [
                        {
                            "range": {
                                "start": {"line": 2, "character": 8},
                                "end": {"line": 2, "character": 14},
                            },
                            "newText": "assist",
                        }
                    ],
                    path_to_uri(root / "lib.py"): [
                        {
                            "range": {
                                "start": {"line": 0, "character": 4},
                                "end": {"line": 0, "character": 10},
                            },
                            "newText": "assist",
                        }
                    ],
                }
            },
        }
    )
    pool = await _stub_default_pool(monkeypatch, client)
    try:
        graph = build_agent(
            FakeToolCallingModel(
                responses=[
                    _tool_call(
                        "r1",
                        "lsp_rename",
                        {"file": "app.py", "line": 3, "column": 9, "new_name": "assist"},
                    ),
                    AIMessage(content="renamed"),
                ]
            ),
            workspace,
            policy=PermissionPolicy(mode="default"),
            ask_interrupts=True,
        )
        config = _config()
        payloads = await _drain(graph, config)
        assert len(payloads) == 1
        assert payloads[0]["mode"] == "default"
        assert payloads[0]["calls"][0]["tool"] == "lsp_rename"
        # Nothing was written while the approval was pending.
        assert (root / "app.py").read_bytes() == APP_TEXT.encode()

        async for _update in graph.astream(
            Command(
                resume={"decisions": [{"tool_call_id": "r1", "decision": "allow"}]}
            ),
            config,
            stream_mode="updates",
        ):
            pass
        message = _tool_message(graph, config, "r1")
        assert message.status == "success"
        payload = json.loads(message.content)
        assert payload["changed_files"] == ["app.py", "lib.py"]
        assert payload["edits_count"] == 2
        assert (root / "app.py").read_bytes() == RENAMED_APP.encode()
        assert (root / "lib.py").read_bytes() == RENAMED_LIB.encode()
    finally:
        await pool.aclose_all()


async def test_lsp_rename_denied_leaves_files_alone(workspace: Path, monkeypatch):
    root = _python_workspace(workspace)
    client = StubClient({"textDocument/rename": None})
    pool = await _stub_default_pool(monkeypatch, client)
    try:
        graph = build_agent(
            FakeToolCallingModel(
                responses=[
                    _tool_call(
                        "rd",
                        "lsp_rename",
                        {"file": "app.py", "line": 3, "new_name": "assist"},
                    ),
                    AIMessage(content="denied then reported"),
                ]
            ),
            workspace,
            policy=PermissionPolicy(mode="default"),
            ask_interrupts=True,
        )
        config = _config()
        await _drain(graph, config)
        async for _update in graph.astream(
            Command(resume={"decisions": [{"tool_call_id": "rd", "decision": "deny"}]}),
            config,
            stream_mode="updates",
        ):
            pass
        message = _tool_message(graph, config, "rd")
        assert message.status == "error"
        assert json.loads(message.content)["error"]["code"] == "PERMISSION_DENIED"
        assert (root / "app.py").read_bytes() == APP_TEXT.encode()
        assert (root / "lib.py").read_bytes() == LIB_TEXT.encode()
    finally:
        await pool.aclose_all()


async def test_lsp_diagnostics_roundtrip_discloses_caps(workspace: Path, monkeypatch):
    from alkaid.lsp import manager as manager_module
    from alkaid.tools import lsp as lsp_module

    monkeypatch.setattr(lsp_module, "DIAGNOSTICS_WAIT_S", 0.2)
    monkeypatch.setattr(manager_module, "DIAGNOSTICS_QUIESCE_S", 0.02)
    pushed = [
        {
            "severity": 1,
            "message": f"e{i}",
            "range": {
                "start": {"line": 0, "character": 0},
                "end": {"line": 0, "character": 0},
            },
        }
        for i in range(60)
    ]
    client = StubClient(push_on_open=pushed)
    pool = await _stub_default_pool(monkeypatch, client)
    try:
        _python_workspace(workspace)
        graph = build_agent(
            FakeToolCallingModel(
                responses=[
                    _tool_call("g1", "lsp_diagnostics", {"file": "app.py"}),
                    AIMessage(content="checked"),
                ]
            ),
            workspace,
            policy=PermissionPolicy(mode="default"),
        )
        config = _config()
        await _drain(graph, config)
        message = _tool_message(graph, config, "g1")
        assert message.status == "success"
        payload = json.loads(message.content)
        assert payload["count"] == 60
        assert len(payload["diagnostics"]) == 50
        assert payload["truncated"] is True
        assert "diagnostics capped at 50 of 60" in payload["note"]
    finally:
        await pool.aclose_all()
