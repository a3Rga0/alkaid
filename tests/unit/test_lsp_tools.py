"""Unit tests for the LSP tool layer against a stubbed pool.

The pool seam takes an in-process fake client (the same surface the
manager's own tests drive), so every branch here - position defaults,
result normalization, capping disclosures, the rename write path and its
refusals - runs offline and deterministically. What is under test is
the wiring between the model-facing arguments and the manager's
protocol surface: 1-based columns in, normalized envelopes out, and a
rename that either writes every file or none.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.tools import ToolException

from alkaid.lsp import manager as manager_module
from alkaid.lsp.manager import LspPool, path_to_uri
from alkaid.tools import lsp as lsp_module
from alkaid.tools.lsp import (
    LSP_EDIT_TOOL_NAMES,
    LSP_READ_TOOL_NAMES,
    make_lsp_tools,
)

APP_TEXT = "from lib import helper\n\nvalue = helper(1)\n"
LIB_TEXT = "def helper(value):\n    return value\n"


class StubClient:
    """The client surface the manager consumes, canned and recorded."""

    def __init__(self, request_results: dict | None = None) -> None:
        self.capabilities: dict = {}
        self.handlers: dict[str, object] = {}
        self.request_results: dict = request_results or {}
        self.notifications: list[tuple[str, object]] = []
        self.requests: list[tuple[str, object]] = []

    def add_notification_handler(self, method: str, callback: object) -> None:
        self.handlers[method] = callback

    async def request(
        self, method: str, params: object = None, *, timeout_s: float | None = None
    ) -> object:
        self.requests.append((method, params))
        result = self.request_results.get(method)
        if isinstance(result, Exception):
            raise result
        return result

    async def notify(self, method: str, params: object = None) -> None:
        self.notifications.append((method, params))
        if method == "textDocument/didOpen" and getattr(self, "push_on_open", None):
            import asyncio

            def _push(uri: str) -> None:
                callback = self.handlers.get("textDocument/publishDiagnostics")
                if callback is not None:
                    callback({"uri": uri, "diagnostics": self.push_on_open})

            asyncio.get_running_loop().call_soon(_push, params["textDocument"]["uri"])

    async def aclose(self) -> None:
        return None


class StubHarness:
    """One workspace, one stub client, one pool, and the built tools."""

    def __init__(self, workspace: Path, client: StubClient) -> None:
        self.workspace = workspace
        self.client = client
        self.pool = LspPool(client_factory=self._factory)

    async def _factory(self, root: Path) -> StubClient:
        return self.client

    def tools(self) -> dict[str, object]:
        return {tool.name: tool for tool in make_lsp_tools(self.workspace, pool=self.pool)}

    async def close(self) -> None:
        await self.pool.aclose_all()


def _write_workspace(tmp_path: Path) -> Path:
    (tmp_path / "app.py").write_text(APP_TEXT, encoding="utf-8", newline="\n")
    (tmp_path / "lib.py").write_text(LIB_TEXT, encoding="utf-8", newline="\n")
    return tmp_path


def _definition_result(workspace: Path, count: int = 1) -> list[dict]:
    return [
        {
            "uri": path_to_uri(workspace / "lib.py"),
            "range": {
                "start": {"line": 0, "character": 4},
                "end": {"line": 0, "character": 4 + 6 * count},
            },
        }
        for _ in range(count)
    ]


async def _coroutine_call(tool, **kwargs):
    try:
        return json.loads(await tool.coroutine(**kwargs))
    except ToolException as e:
        return json.loads(str(e))


# -- registration -----------------------------------------------------------


def test_no_python_workspace_registers_no_tools(tmp_path: Path):
    (tmp_path / "index.ts").write_text("const x = 1\n", encoding="utf-8")
    assert make_lsp_tools(tmp_path) == []


def test_unavailable_server_registers_no_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _write_workspace(tmp_path)
    monkeypatch.setattr(lsp_module, "resolve_server_command", lambda: None)
    assert make_lsp_tools(tmp_path) == []


def test_noise_directories_do_not_count_as_python_source(tmp_path: Path):
    (tmp_path / ".venv" / "lib").mkdir(parents=True)
    (tmp_path / ".venv" / "lib" / "site.py").write_text("x = 1\n", encoding="utf-8")
    assert make_lsp_tools(tmp_path) == []


async def test_tool_contract(tmp_path: Path):
    harness = StubHarness(_write_workspace(tmp_path), StubClient())
    try:
        tools = harness.tools()
        assert set(tools) == LSP_READ_TOOL_NAMES | LSP_EDIT_TOOL_NAMES
        for name, tool in tools.items():
            assert tool.handle_tool_error is True, name
            assert tool.coroutine is not None, name
            assert "Returns a JSON object" in tool.description, name
            assert '"error"' in tool.description, name
            if name != "lsp_diagnostics":
                assert "1-based" in tool.description, name
            schema = tool.tool_call_schema.model_json_schema()
            for param, spec in schema["properties"].items():
                assert spec.get("description"), f"{name}.{param} has no description"
        assert tools["lsp_definition"].tool_call_schema.model_json_schema().get(
            "required"
        ) == ["file", "line"]
        assert tools["lsp_diagnostics"].tool_call_schema.model_json_schema().get(
            "required"
        ) == ["file"]
        assert tools["lsp_rename"].tool_call_schema.model_json_schema().get(
            "required"
        ) == ["file", "line", "new_name"]
    finally:
        await harness.close()


# -- positional queries ------------------------------------------------------


async def test_definition_uses_first_non_blank_when_column_omitted(tmp_path: Path):
    workspace = _write_workspace(tmp_path)
    client = StubClient(
        {"textDocument/definition": _definition_result(workspace)}
    )
    harness = StubHarness(workspace, client)
    try:
        payload = await _coroutine_call(
            harness.tools()["lsp_definition"], file="app.py", line=3
        )
        assert payload["definitions"] == [
            {
                "path": "lib.py",
                "line": 1,
                "character": 5,
                "end_line": 1,
                "end_character": 11,
            }
        ]
        assert payload["count"] == 1
        assert payload["truncated"] is False
        # The position sent: line 3 0-based, column 8 0-based ("value").
        method, params = client.requests[-1]
        assert method == "textDocument/definition"
        assert params["position"] == {"line": 2, "character": 0}
        # The document was opened (synced) before the query.
        assert client.notifications[0][0] == "textDocument/didOpen"
    finally:
        await harness.close()


async def test_definition_resolves_location_links_and_caps_the_list(tmp_path: Path):
    workspace = _write_workspace(tmp_path)
    linked = [
        {
            "targetUri": path_to_uri(workspace / "lib.py"),
            "targetSelectionRange": {
                "start": {"line": 0, "character": 4},
                "end": {"line": 0, "character": 10},
            },
        }
    ]
    client = StubClient(
        {"textDocument/definition": linked + _definition_result(workspace, 60)}
    )
    harness = StubHarness(workspace, client)
    try:
        payload = await _coroutine_call(
            harness.tools()["lsp_definition"], file="app.py", line=3, column=9
        )
        assert payload["count"] == 61
        assert len(payload["definitions"]) == 50
        assert payload["truncated"] is True
        assert "capped at 50 of 61" in payload["note"]
    finally:
        await harness.close()


async def test_references_pass_include_declaration_context(tmp_path: Path):
    workspace = _write_workspace(tmp_path)
    client = StubClient(
        {"textDocument/references": _definition_result(workspace)}
    )
    harness = StubHarness(workspace, client)
    try:
        payload = await _coroutine_call(
            harness.tools()["lsp_references"],
            file="lib.py",
            line=1,
            column=5,
            include_declaration=True,
        )
        assert payload["references"][0]["path"] == "lib.py"
        method, params = client.requests[-1]
        assert method == "textDocument/references"
        assert params["context"] == {"includeDeclaration": True}
        assert params["position"] == {"line": 0, "character": 4}
    finally:
        await harness.close()


async def test_path_outside_workspace_is_refused(tmp_path: Path):
    workspace = _write_workspace(tmp_path)
    harness = StubHarness(workspace, StubClient())
    try:
        with pytest.raises(ToolException) as raised:
            await harness.tools()["lsp_definition"].coroutine(
                file="../outside.py", line=1
            )
        assert json.loads(str(raised.value))["error"]["code"] == "PATH_OUTSIDE_WORKSPACE"
    finally:
        await harness.close()


async def test_key_material_file_arguments_never_reach_the_server(tmp_path: Path):
    """Repro of the sensitive-layer hole: the LSP tools take ``file``
    instead of ``path``, so a query naming key material used to didOpen
    the whole file into the server under every mode. The tool layer now
    refuses the resolved target before any server traffic - zero
    didOpen, zero requests - for every one of the four tools."""
    workspace = _write_workspace(tmp_path)
    (workspace / "id_rsa").write_text("SECRET_TOKEN = 1\n", encoding="utf-8")
    (workspace / "secrets").mkdir(parents=True)
    (workspace / "secrets" / "id_ed25519").write_text("PRIVATE\n", encoding="utf-8")
    (workspace / "ca.pem").write_text("-----BEGIN-----\n", encoding="utf-8")
    harness = StubHarness(workspace, StubClient())
    try:
        tools = harness.tools()
        attacks = [
            (tools["lsp_diagnostics"], {"file": "id_rsa"}),
            (tools["lsp_definition"], {"file": "id_rsa", "line": 1, "column": 1}),
            (tools["lsp_references"], {"file": "id_rsa", "line": 1, "column": 1}),
            (tools["lsp_rename"], {
                "file": "id_rsa",
                "line": 1,
                "column": 1,
                "new_name": "helper",
            }),
            (tools["lsp_diagnostics"], {"file": "secrets/id_ed25519"}),
            (tools["lsp_diagnostics"], {"file": "ca.pem"}),
        ]
        for tool, kwargs in attacks:
            with pytest.raises(ToolException) as raised:
                await tool.coroutine(**kwargs)
            error = json.loads(str(raised.value))["error"]
            assert error["code"] == "PERMISSION_DENIED", (tool.name, kwargs)
            assert "key material" in error["message"]
        assert harness.client.notifications == []
        assert harness.client.requests == []
        assert (workspace / "id_rsa").read_text(encoding="utf-8") == "SECRET_TOKEN = 1\n"
    finally:
        await harness.close()


async def test_missing_file_is_a_structured_error(tmp_path: Path):
    workspace = _write_workspace(tmp_path)
    harness = StubHarness(workspace, StubClient())
    try:
        with pytest.raises(ToolException) as raised:
            await harness.tools()["lsp_definition"].coroutine(file="absent.py", line=1)
        assert json.loads(str(raised.value))["error"]["code"] == "FILE_NOT_FOUND"
    finally:
        await harness.close()


async def test_bad_positions_are_structured_errors(tmp_path: Path):
    workspace = _write_workspace(tmp_path)
    harness = StubHarness(workspace, StubClient())
    try:
        definition = harness.tools()["lsp_definition"]
        with pytest.raises(ToolException) as past_end:
            await definition.coroutine(file="app.py", line=99)
        assert json.loads(str(past_end.value))["error"]["code"] == "INVALID_ARGUMENT"
        with pytest.raises(ToolException) as blank_line:
            await definition.coroutine(file="app.py", line=2)
        assert "blank" in json.loads(str(blank_line.value))["error"]["message"]
        with pytest.raises(ToolException) as past_column:
            await definition.coroutine(file="app.py", line=1, column=999)
        assert json.loads(str(past_column.value))["error"]["code"] == "INVALID_ARGUMENT"
    finally:
        await harness.close()


# -- diagnostics -------------------------------------------------------------


async def test_diagnostics_maps_severity_and_caps_messages(tmp_path: Path):
    workspace = _write_workspace(tmp_path)
    long_message = "m" * 500
    pushed = [
        {"severity": 1, "message": "boom", "source": "basedpyright",
         "range": {"start": {"line": 2, "character": 0}, "end": {"line": 2, "character": 3}}},
        {"severity": 2, "message": long_message,
         "range": {"start": {"line": 2, "character": 4}, "end": {"line": 2, "character": 4}}},
        {"message": "severity omitted defaults to error",
         "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 0}}},
    ]
    client = StubClient()
    client.push_on_open = pushed
    harness = StubHarness(workspace, client)
    try:
        payload = await _coroutine_call(harness.tools()["lsp_diagnostics"], file="app.py")
        assert payload["fresh"] is True
        assert payload["count"] == 3
        first, second, third = payload["diagnostics"]
        assert first["severity"] == "error" and first["line"] == 3 and first["character"] == 1
        assert first["end_line"] == 3 and first["end_character"] == 4
        assert first["source"] == "basedpyright"
        assert second["severity"] == "warning"
        assert len(second["message"]) == 200
        assert payload["truncated"] is True
        assert "messages capped at 200 chars" in payload["note"]
        assert third["severity"] == "error"
    finally:
        await harness.close()


async def test_diagnostics_caps_the_list_and_discloses_stale_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(lsp_module, "DIAGNOSTICS_WAIT_S", 0.2)
    monkeypatch.setattr(manager_module, "DIAGNOSTICS_QUIESCE_S", 0.02)
    workspace = _write_workspace(tmp_path)
    pushed = [
        {"severity": 1, "message": f"e{i}",
         "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 0}}}
        for i in range(60)
    ]
    client = StubClient()
    client.push_on_open = pushed
    harness = StubHarness(workspace, client)
    try:
        # A first call settles the diagnostics; then the file changes on
        # disk and no new push ever comes, so the cached answer must say so.
        tool = harness.tools()["lsp_diagnostics"]
        settled = await _coroutine_call(tool, file="app.py")
        assert settled["fresh"] is True and settled["count"] == 60
        assert len(settled["diagnostics"]) == 50
        assert "diagnostics capped at 50 of 60" in settled["note"]
        (workspace / "app.py").write_text(APP_TEXT + "extra = 2\n", encoding="utf-8", newline="\n")
        stale = await _coroutine_call(tool, file="app.py")
        assert stale["fresh"] is False
        assert "cached" in stale["note"]
    finally:
        await harness.close()


# -- rename ------------------------------------------------------------------


def _rename_result(workspace: Path, extra: dict[str, list[dict]] | None = None) -> dict:
    changes = {
        path_to_uri(workspace / "app.py"): [
            {
                "range": {
                    "start": {"line": 2, "character": 8},
                    "end": {"line": 2, "character": 14},
                },
                "newText": "assist",
            }
        ],
        path_to_uri(workspace / "lib.py"): [
            {
                "range": {
                    "start": {"line": 0, "character": 4},
                    "end": {"line": 0, "character": 10},
                },
                "newText": "assist",
            }
        ],
    }
    changes.update(extra or {})
    return {"changes": changes}


def _reference_locations(workspace: Path, *names: str) -> list[dict]:
    """Declaration-included references of the renamed symbol: one
    location per file the consistency check expects to see rewritten."""
    return [
        {
            "uri": path_to_uri(workspace / name),
            "range": {
                "start": {"line": 0, "character": 0},
                "end": {"line": 0, "character": 6},
            },
        }
        for name in names
    ]


async def test_rename_rewrites_every_file_atomically(tmp_path: Path):
    workspace = _write_workspace(tmp_path)
    client = StubClient(
        {
            "textDocument/references": _reference_locations(
                workspace, "app.py", "lib.py"
            ),
            "textDocument/rename": _rename_result(workspace),
        }
    )
    harness = StubHarness(workspace, client)
    try:
        payload = await _coroutine_call(
            harness.tools()["lsp_rename"],
            file="app.py",
            line=3,
            column=9,
            new_name="assist",
        )
        assert payload == {
            "file": "app.py",
            "changed_files": ["app.py", "lib.py"],
            "edits_count": 2,
            "per_file": {"app.py": 1, "lib.py": 1},
            "note": None,
        }
        assert (workspace / "app.py").read_bytes() == (
            "from lib import helper\n\nvalue = assist(1)\n".encode()
        )
        assert (workspace / "lib.py").read_bytes() == (
            "def assist(value):\n    return value\n".encode()
        )
    finally:
        await harness.close()


async def test_rename_refuses_edits_outside_the_cage_whole(tmp_path: Path):
    workspace = _write_workspace(tmp_path)
    outside = tmp_path.parent / "lsp-outside-target.py"
    outside.write_text("helper = 1\n", encoding="utf-8", newline="\n")
    outside_before = outside.read_bytes()
    app_before = (workspace / "app.py").read_bytes()
    lib_before = (workspace / "lib.py").read_bytes()
    client = StubClient(
        {
            "textDocument/references": _reference_locations(workspace, "app.py"),
            "textDocument/rename": _rename_result(
                workspace,
                {
                    path_to_uri(outside): [
                        {
                            "range": {
                                "start": {"line": 0, "character": 0},
                                "end": {"line": 0, "character": 6},
                            },
                            "newText": "assist",
                        }
                    ]
                },
            ),
        }
    )
    harness = StubHarness(workspace, client)
    try:
        with pytest.raises(ToolException) as raised:
            await harness.tools()["lsp_rename"].coroutine(
                file="app.py", line=3, column=9, new_name="assist"
            )
        error = json.loads(str(raised.value))["error"]
        assert error["code"] == "PATH_OUTSIDE_WORKSPACE"
        assert "nothing was written" in error["message"]
        assert (workspace / "app.py").read_bytes() == app_before
        assert (workspace / "lib.py").read_bytes() == lib_before
        assert outside.read_bytes() == outside_before
    finally:
        await harness.close()


async def test_rename_refuses_key_material_and_git_internals(tmp_path: Path):
    workspace = _write_workspace(tmp_path)
    (workspace / "id_rsa").write_text("helper = 1\n", encoding="utf-8", newline="\n")
    (workspace / ".git").mkdir()
    (workspace / ".git" / "hook.py").write_text("helper = 1\n", encoding="utf-8", newline="\n")

    def edit_for(target: Path) -> dict:
        return {
            "changes": {
                path_to_uri(target): [
                    {
                        "range": {
                            "start": {"line": 0, "character": 0},
                            "end": {"line": 0, "character": 6},
                        },
                        "newText": "assist",
                    }
                ]
            }
        }

    def stub_results_for(target: Path) -> dict:
        rel = target.relative_to(workspace).as_posix()
        return {
            "textDocument/references": _reference_locations(workspace, rel),
            "textDocument/rename": edit_for(target),
        }

    key_bytes = (workspace / "id_rsa").read_bytes()
    client = StubClient(stub_results_for(workspace / "id_rsa"))
    harness = StubHarness(workspace, client)
    try:
        with pytest.raises(ToolException) as key_refusal:
            await harness.tools()["lsp_rename"].coroutine(
                file="app.py", line=3, column=9, new_name="assist"
            )
        assert json.loads(str(key_refusal.value))["error"]["code"] == "PERMISSION_DENIED"
        assert (workspace / "id_rsa").read_bytes() == key_bytes

        hook_bytes = (workspace / ".git" / "hook.py").read_bytes()
        client.request_results.update(stub_results_for(workspace / ".git" / "hook.py"))
        with pytest.raises(ToolException) as git_refusal:
            await harness.tools()["lsp_rename"].coroutine(
                file="app.py", line=3, column=9, new_name="assist"
            )
        assert json.loads(str(git_refusal.value))["error"]["code"] == "PROTECTED_PATH"
        assert (workspace / ".git" / "hook.py").read_bytes() == hook_bytes
    finally:
        await harness.close()


async def test_rename_rejects_bad_names_and_structured_changes(tmp_path: Path):
    workspace = _write_workspace(tmp_path)
    client = StubClient({"textDocument/rename": _rename_result(workspace)})
    harness = StubHarness(workspace, client)
    try:
        tool = harness.tools()["lsp_rename"]
        for bad_name in ("", "not an identifier", "9starts", "a\x00b"):
            with pytest.raises(ToolException) as raised:
                await tool.coroutine(file="app.py", line=3, column=9, new_name=bad_name)
            assert json.loads(str(raised.value))["error"]["code"] == "INVALID_ARGUMENT"

        client.request_results["textDocument/rename"] = {
            "documentChanges": [
                {"kind": "create", "uri": path_to_uri(workspace / "new.py")}
            ]
        }
        with pytest.raises(ToolException) as structured:
            await tool.coroutine(file="app.py", line=3, column=9, new_name="assist")
        assert json.loads(str(structured.value))["error"]["code"] == "UNSUPPORTED_EDIT"
        assert (workspace / "app.py").read_bytes() == APP_TEXT.encode()
    finally:
        await harness.close()


async def test_rename_refuses_a_partial_edit_set(tmp_path: Path):
    """A rename whose targets do not cover every referencing file - the
    partial answer a server with a warming index returns - is refused
    whole, bytes untouched, even after its one re-ask."""
    workspace = _write_workspace(tmp_path)
    partial = {
        "changes": {
            path_to_uri(workspace / "lib.py"): [
                {
                    "range": {
                        "start": {"line": 0, "character": 4},
                        "end": {"line": 0, "character": 10},
                    },
                    "newText": "assist",
                }
            ]
        }
    }
    client = StubClient(
        {
            "textDocument/references": _reference_locations(
                workspace, "app.py", "lib.py"
            ),
            "textDocument/rename": partial,
        }
    )
    harness = StubHarness(workspace, client)
    try:
        with pytest.raises(ToolException) as raised:
            await harness.tools()["lsp_rename"].coroutine(
                file="app.py", line=3, column=9, new_name="assist"
            )
        error = json.loads(str(raised.value))["error"]
        assert error["code"] == "RENAME_INCONSISTENT"
        assert "app.py" in error["message"]
        assert "nothing was written" in error["message"]
        assert (workspace / "lib.py").read_bytes() == LIB_TEXT.encode()
        # One re-ask happened: the rename request was sent twice.
        rename_requests = [
            method for method, _params in client.requests
            if method == "textDocument/rename"
        ]
        assert len(rename_requests) == 2
    finally:
        await harness.close()


async def test_rename_answers_honestly_when_the_server_has_no_edits(tmp_path: Path):
    workspace = _write_workspace(tmp_path)
    client = StubClient({"textDocument/rename": None})
    harness = StubHarness(workspace, client)
    try:
        payload = await _coroutine_call(
            harness.tools()["lsp_rename"],
            file="app.py",
            line=3,
            column=9,
            new_name="assist",
        )
        assert payload["changed_files"] == []
        assert payload["edits_count"] == 0
        assert payload["note"] == "the server reported no edits for this symbol"
        assert (workspace / "app.py").read_bytes() == APP_TEXT.encode()
    finally:
        await harness.close()


@pytest.mark.parametrize("bad_name", ["if", "class", "None", "async"])
async def test_rename_rejects_python_keywords(tmp_path: Path, bad_name: str):
    """``if`` and friends are identifier-shaped but cannot name a
    symbol; renaming one to a keyword would produce a syntax error."""
    workspace = _write_workspace(tmp_path)
    harness = StubHarness(workspace, StubClient())
    try:
        with pytest.raises(ToolException) as raised:
            await harness.tools()["lsp_rename"].coroutine(
                file="app.py", line=3, column=9, new_name=bad_name
            )
        error = json.loads(str(raised.value))["error"]
        assert error["code"] == "INVALID_ARGUMENT"
        assert "keyword" in error["message"]
    finally:
        await harness.close()


async def test_rename_refuses_an_empty_edit_set_while_references_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """An index-warming server can answer a rename with an empty
    WorkspaceEdit while its reference query lists files - the same
    partial-answer shape as a missing target file, and it must not ride
    through as a successful no-op envelope."""
    monkeypatch.setattr(lsp_module, "COLD_RETRY_WAIT_S", 0.0)
    workspace = _write_workspace(tmp_path)
    client = StubClient(
        {
            "textDocument/references": _reference_locations(
                workspace, "app.py", "lib.py"
            ),
            "textDocument/rename": {},
        }
    )
    harness = StubHarness(workspace, client)
    try:
        with pytest.raises(ToolException) as raised:
            await harness.tools()["lsp_rename"].coroutine(
                file="app.py", line=3, column=9, new_name="assist"
            )
        error = json.loads(str(raised.value))["error"]
        assert error["code"] == "RENAME_INCONSISTENT"
        assert "empty edit set" in error["message"]
        assert "nothing was written" in error["message"]
        assert (workspace / "app.py").read_bytes() == APP_TEXT.encode()
        assert (workspace / "lib.py").read_bytes() == LIB_TEXT.encode()
        rename_requests = [
            method for method, _params in client.requests
            if method == "textDocument/rename"
        ]
        assert len(rename_requests) >= 2
    finally:
        await harness.close()


async def test_rename_refuses_stale_ranges_after_an_external_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Repro of the stale-range corruption: lib.py is synced to the
    server, then an external editor inserts a line on disk, and the
    rename's ranges were computed against the pre-insert text. The
    reconcile pass resends the file (didChange), re-asks the rename -
    and when the answer still does not fit the file's current text,
    every edit is refused with zero writes instead of silently
    rewriting the wrong bytes."""
    monkeypatch.setattr(lsp_module, "COLD_RETRY_WAIT_S", 0.0)
    workspace = _write_workspace(tmp_path)
    client = StubClient(
        {
            "textDocument/definition": _definition_result(workspace),
            "textDocument/references": _reference_locations(
                workspace, "app.py", "lib.py"
            ),
            "textDocument/rename": _rename_result(workspace),
        }
    )
    harness = StubHarness(workspace, client)
    try:
        tools = harness.tools()
        # One earlier query syncs lib.py into the session's server view.
        await _coroutine_call(tools["lsp_definition"], file="lib.py", line=1, column=5)
        assert [m for m, _p in client.notifications if m == "textDocument/didOpen"]

        # The external edit the server has not seen: a line inserted on
        # top shifts every rename range down by one.
        externally_edited = "# external edit\n" + LIB_TEXT
        (workspace / "lib.py").write_text(externally_edited, encoding="utf-8", newline="\n")
        app_before = (workspace / "app.py").read_bytes()

        with pytest.raises(ToolException) as raised:
            await tools["lsp_rename"].coroutine(
                file="app.py", line=3, column=9, new_name="assist"
            )
        error = json.loads(str(raised.value))["error"]
        assert error["code"] == "INVALID_ARGUMENT"
        assert "changed under the server" in error["message"]
        assert "nothing was written" in error["message"]
        assert (workspace / "lib.py").read_bytes() == externally_edited.encode()
        assert (workspace / "app.py").read_bytes() == app_before
        # The reconciliation really ran: the drifted target was resent
        # with a didChange and the rename was asked again.
        assert [m for m, _p in client.notifications if m == "textDocument/didChange"]
        rename_requests = [
            method for method, _params in client.requests
            if method == "textDocument/rename"
        ]
        assert len(rename_requests) >= 2
    finally:
        await harness.close()


async def test_rename_succeeds_after_the_external_edit_was_resynced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The positive twin: once the externally edited file has been
    resynchronized (any later query syncs it), the rename's ranges are
    computed against the current text and the rename succeeds."""
    monkeypatch.setattr(lsp_module, "COLD_RETRY_WAIT_S", 0.0)
    workspace = _write_workspace(tmp_path)
    externally_edited = "# external edit\n" + LIB_TEXT
    shifted = {
        # lib.py's ranges against the post-insert text: one line down.
        path_to_uri(workspace / "lib.py"): [
            {
                "range": {
                    "start": {"line": 1, "character": 4},
                    "end": {"line": 1, "character": 10},
                },
                "newText": "assist",
            }
        ],
    }
    client = StubClient(
        {
            "textDocument/definition": _definition_result(workspace),
            "textDocument/references": _reference_locations(
                workspace, "app.py", "lib.py"
            ),
            "textDocument/rename": _rename_result(workspace, shifted),
        }
    )
    harness = StubHarness(workspace, client)
    try:
        tools = harness.tools()
        await _coroutine_call(tools["lsp_definition"], file="lib.py", line=1, column=5)
        (workspace / "lib.py").write_text(externally_edited, encoding="utf-8", newline="\n")
        # The resync: a query on the edited file brings the server's
        # view back in step with the disk before the rename is asked.
        await _coroutine_call(tools["lsp_definition"], file="lib.py", line=2, column=5)

        payload = await _coroutine_call(
            tools["lsp_rename"], file="app.py", line=3, column=9, new_name="assist"
        )
        assert payload["changed_files"] == ["app.py", "lib.py"]
        assert (workspace / "lib.py").read_bytes() == (
            "# external edit\ndef assist(value):\n    return value\n".encode()
        )
        assert (workspace / "app.py").read_bytes() == (
            "from lib import helper\n\nvalue = assist(1)\n".encode()
        )
    finally:
        await harness.close()


async def test_rename_prepares_its_writes_under_the_edit_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A rename racing a replace_in_file against the same file must not
    lose either edit: the whole read-compute-write span runs under the
    process-wide edit lock, so the batch is prepared (bytes read and
    new content computed) inside the lock, not just written. The
    replace is fired to completion while the rename awaits its server
    reply - the last await before the prepare - so the rename's blob
    must be computed from the post-replace bytes, under the lock, and
    both edits land."""
    from alkaid.tools.file_edit import make_replace_in_file_tool

    workspace = _write_workspace(tmp_path)
    replace = make_replace_in_file_tool(workspace)
    fired: list[str] = []

    class ReplacingClient(StubClient):
        """Runs the concurrent replace once, while the rename waits on
        its rename reply."""

        def __init__(self, results: dict) -> None:
            super().__init__(results)
            self.armed = True

        async def request(
            self, method: str, params: object = None, *, timeout_s: float | None = None
        ) -> object:
            if method == "textDocument/rename" and self.armed:
                self.armed = False
                fired.append("replace")
                await replace.ainvoke(
                    {
                        "path": "lib.py",
                        "old_string": "return value",
                        "new_string": "return value + 1",
                    }
                )
            return await super().request(method, params, timeout_s=timeout_s)

    client = ReplacingClient(
        {
            "textDocument/references": _reference_locations(
                workspace, "app.py", "lib.py"
            ),
            "textDocument/rename": _rename_result(workspace),
        }
    )
    harness = StubHarness(workspace, client)
    observed: dict[str, bool] = {}
    real_prepare = lsp_module._prepare_rename_writes

    def probing_prepare(*args, **kwargs):
        observed["locked_at_prepare"] = lsp_module._EDIT_LOCK.locked()
        return real_prepare(*args, **kwargs)

    monkeypatch.setattr(lsp_module, "_prepare_rename_writes", probing_prepare)
    try:
        rename_result = await harness.tools()["lsp_rename"].ainvoke(
            {"file": "app.py", "line": 3, "column": 9, "new_name": "assist"}
        )
        payload = json.loads(rename_result)
        assert "error" not in payload, payload
        assert payload["changed_files"] == ["app.py", "lib.py"]
        # Both tools' edits are present: the replace landed first, and
        # the rename built its blob on top of those bytes.
        assert fired == ["replace"]
        assert (workspace / "lib.py").read_bytes() == (
            "def assist(value):\n    return value + 1\n".encode()
        )
        assert (workspace / "app.py").read_bytes() == (
            "from lib import helper\n\nvalue = assist(1)\n".encode()
        )
        assert observed["locked_at_prepare"] is True
    finally:
        await harness.close()
