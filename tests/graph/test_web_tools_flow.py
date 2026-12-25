"""Graph-level flow for the web tools: the approval interrupt, the
remembered host, and the fetch result riding the ordinary tool path.

The fake model scripts the tool calls; the transport and the resolver
are stubbed so the flow never touches the network. What is under test
is the wiring: the ask interrupt carries the call, the operator's
allow-with-remember persists the exact host, the second call on that
host passes without asking, and both ToolMessages carry the fetch
envelope.
"""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from alkaid.agent.graph import RECURSION_LIMIT, build_agent
from alkaid.permissions.policy import PermissionPolicy
from alkaid.tools import web
from tests.graph.fakes import FakeToolCallingModel

PUBLIC_IP = "93.184.216.34"
FETCHED_HTML = (
    "<html><head><title>Example Page</title></head>"
    "<body><p>fetched body text</p></body></html>"
)


def _tool_call(cid: str, name: str, args: dict) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": cid, "type": "tool_call"}]
    )


def _stub_infrastructure(monkeypatch) -> list[str]:
    """Stub the transport and the resolver; return the call log."""
    calls: list[str] = []

    async def fake_transport(url: str, pinned_ip: str):
        calls.append(url)
        return web.WebResponse(
            status_code=200,
            headers={"content-type": "text/html"},
            body=FETCHED_HTML.encode("utf-8"),
        )

    real_resolve = web._resolve_addresses

    def fake_resolve(host: str) -> list[str]:
        if host == "example.com":
            return [PUBLIC_IP]
        return real_resolve(host)

    monkeypatch.setattr(web, "_httpx_get", fake_transport)
    monkeypatch.setattr(web, "_resolve_addresses", fake_resolve)
    return calls


async def _run_until_interrupt(graph, config: dict) -> list[dict]:
    payloads: list[dict] = []
    async for update in graph.astream(
        {"messages": [HumanMessage(content="go")]}, config, stream_mode="updates"
    ):
        for node, value in update.items():
            if node == "__interrupt__":
                payloads.extend(intr.value for intr in value or [])
    return payloads


async def test_web_fetch_asks_then_remembered_host_passes(
    workspace: Path, caplog, monkeypatch
):
    calls = _stub_infrastructure(monkeypatch)
    model = FakeToolCallingModel(
        responses=[
            _tool_call("w1", "web_fetch", {"url": "https://example.com/page"}),
            _tool_call("w2", "web_fetch", {"url": "https://example.com/other"}),
            AIMessage(content="done reading"),
        ]
    )
    graph = build_agent(
        model,
        workspace,
        policy=PermissionPolicy(mode="default"),
        ask_interrupts=True,
    )
    config = {
        "recursion_limit": RECURSION_LIMIT,
        "configurable": {"thread_id": f"test-{uuid.uuid4().hex}"},
    }

    with caplog.at_level(logging.INFO, logger="alkaid.agent.graph"):
        payloads = await _run_until_interrupt(graph, config)
        assert len(payloads) == 1
        payload = payloads[0]
        assert payload["mode"] == "default"
        assert payload["calls"] == [
            {
                "tool_call_id": "w1",
                "tool": "web_fetch",
                "args": {"url": "https://example.com/page"},
                "reason": payload["calls"][0]["reason"],
            }
        ]

        # Allow with remember: the exact host is persisted and the call runs.
        interrupts_while_resuming = 0
        async for update in graph.astream(
            Command(
                resume={
                    "decisions": [
                        {"tool_call_id": "w1", "decision": "allow", "remember": True}
                    ]
                }
            ),
            config,
            stream_mode="updates",
        ):
            interrupts_while_resuming += 1 if "__interrupt__" in update else 0
        assert interrupts_while_resuming == 0, "the remembered host must not ask again"

    # Both fetches hit the stub exactly once, in order.
    assert calls == ["https://example.com/page", "https://example.com/other"]

    # The ToolMessages carry the fetch envelope with url and text fields.
    state = graph.get_state(config)
    tool_messages = {
        m.tool_call_id: m
        for m in state.values["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id in ("w1", "w2")
    }
    assert set(tool_messages) == {"w1", "w2"}
    for cid, message in tool_messages.items():
        assert message.status == "success", cid
        payload = json.loads(message.content)
        assert payload["url"].startswith("https://example.com/")
        assert payload["text"] == "fetched body text"
        assert payload["title"] == "Example Page"
        assert "error" not in payload

    # The audit trail: the first call was asked and human-allowed, the
    # second sailed through on the remembered host.
    events = [r.event for r in caplog.records if hasattr(r, "event")]
    decisions = {
        event["tool_call_id"]: event
        for event in events
        if event.get("type") == "perm.decision"
    }
    assert decisions["w1"]["asked"] is True
    assert decisions["w1"]["decision"] == "allow"
    assert decisions["w1"]["rule_id"] == "human:allow"
    assert decisions["w2"]["asked"] is False
    assert decisions["w2"]["decision"] == "allow"
    assert decisions["w2"]["rule_id"] == "remembered"

    # And the remembered host landed in the (isolated) permissions file.
    from alkaid.permissions.policy import PERMISSIONS_FILE

    stored = json.loads(PERMISSIONS_FILE.read_text(encoding="utf-8"))["allow"]
    assert stored == [
        {
            "tool": "web_fetch",
            "path": None,
            "command": None,
            "domain": "example.com",
        }
    ]


async def test_web_search_without_key_degrades_honestly_after_approval(
    workspace: Path, monkeypatch
):
    """The keyless search path end to end: default mode asks for the
    web_search call like any web tool, the operator's allow runs it, and
    the ToolMessage carries the structured WEB_UNAVAILABLE envelope -
    the honest report the prompt asks the model to relay instead of
    retrying. An empty key is pinned so the process settings (a
    configured .env on the developer machine, say) cannot flip the
    scenario into a live backend call."""
    calls = _stub_infrastructure(monkeypatch)
    graph = build_agent(
        FakeToolCallingModel(
            responses=[
                _tool_call("s1", "web_search", {"query": "python tutorial"}),
                AIMessage(content="search is not configured here"),
            ]
        ),
        workspace,
        policy=PermissionPolicy(mode="default"),
        ask_interrupts=True,
        bocha_api_key="",
    )
    config = {
        "recursion_limit": RECURSION_LIMIT,
        "configurable": {"thread_id": f"test-{uuid.uuid4().hex}"},
    }
    payloads = await _run_until_interrupt(graph, config)
    assert len(payloads) == 1
    assert payloads[0]["calls"][0]["tool"] == "web_search"
    async for _update in graph.astream(
        Command(resume={"decisions": [{"tool_call_id": "s1", "decision": "allow"}]}),
        config,
        stream_mode="updates",
    ):
        pass
    # The degradation is a successful tool call reporting its own
    # unavailability - and it never reached for the network.
    state = graph.get_state(config)
    message = next(
        m
        for m in state.values["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "s1"
    )
    assert message.status == "success"
    payload = json.loads(message.content)
    assert payload["error"]["code"] == "WEB_UNAVAILABLE"
    assert "BOCHA_API_KEY" in payload["error"]["message"]
    assert calls == []


async def test_web_fetch_deny_refuses_without_touching_the_network(
    workspace: Path, monkeypatch
):
    calls = _stub_infrastructure(monkeypatch)
    graph = build_agent(
        FakeToolCallingModel(
            responses=[
                _tool_call("wd", "web_fetch", {"url": "https://example.com/page"}),
                AIMessage(content="denied"),
            ]
        ),
        workspace,
        policy=PermissionPolicy(mode="default"),
        ask_interrupts=True,
    )
    config = {
        "recursion_limit": RECURSION_LIMIT,
        "configurable": {"thread_id": f"test-{uuid.uuid4().hex}"},
    }
    await _run_until_interrupt(graph, config)
    async for _update in graph.astream(
        Command(resume={"decisions": [{"tool_call_id": "wd", "decision": "deny"}]}),
        config,
        stream_mode="updates",
    ):
        pass
    assert calls == []  # the denial must precede any request
    state = graph.get_state(config)
    message = next(
        m
        for m in state.values["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "wd"
    )
    assert message.status == "error"
    payload = json.loads(message.content)
    assert payload["error"]["code"] == "PERMISSION_DENIED"
    assert "denied by the operator" in payload["error"]["message"]
