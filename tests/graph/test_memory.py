"""Cross-thread memory, retry/timeout policies, and usage accumulation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import openai
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.errors import NodeTimeoutError
from langgraph.store.memory import InMemoryStore

from alkaid.agent.graph import RECURSION_LIMIT, build_agent
from alkaid.agent.memory import (
    USER_NAMESPACE,
    load_memory_snapshot,
    make_memory_tools,
    project_namespace,
    purge_project_memory,
)
from alkaid.agent.model import is_transient_model_error
from alkaid.agent.prompts import memory_block
from alkaid.agent.runner import _merge_usage
from alkaid.permissions.policy import PermissionPolicy
from tests.graph.fakes import FakeToolCallingModel


def _bare(exc_type: type[BaseException]) -> BaseException:
    """Build an exception without its response-demanding constructor."""
    return exc_type.__new__(exc_type)


def _tool_call(cid: str, name: str, args: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": cid, "type": "tool_call"}])


class _PromptCaptureModel(BaseChatModel):
    """Records every prompt it is given; always answers with ``reply``."""

    captured: ClassVar[list[list[AnyMessage]]] = []

    @property
    def _llm_type(self) -> str:
        return "prompt-capture"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_PromptCaptureModel":
        return self

    def _generate(self, messages: list[AnyMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        _PromptCaptureModel.captured.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])


class _FlakyModel(BaseChatModel):
    """Raises a transient provider error on the first call, then recovers."""

    attempts: ClassVar[int] = 0
    error: ClassVar[BaseException | None] = None

    @property
    def _llm_type(self) -> str:
        return "flaky"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_FlakyModel":
        return self

    def _generate(self, messages: list[AnyMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        _FlakyModel.attempts += 1
        if _FlakyModel.attempts == 1 and _FlakyModel.error is not None:
            raise _FlakyModel.error
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="recovered"))])


async def test_memory_save_and_search_roundtrip():
    store = InMemoryStore()
    save, search = make_memory_tools(store, "E:/ws")

    saved = json.loads(await save.ainvoke({"scope": "user", "key": "lang", "content": "回复用中文"}))
    assert saved["status"] == "saved"

    found = json.loads(await search.ainvoke({"scope": "both", "keyword": "中文"}))
    assert found["count"] == 1
    assert found["items"][0]["key"] == "lang"
    assert found["items"][0]["scope"] == "user"

    empty = json.loads(await search.ainvoke({"scope": "project", "keyword": "中文"}))
    assert empty["count"] == 0


async def test_memory_search_merges_tiers_by_recency():
    store = InMemoryStore()
    save, search = make_memory_tools(store, "E:/ws")
    # Fill the user tier beyond the limit, then store one fresh project fact.
    for i in range(12):
        await save.ainvoke({"scope": "user", "key": f"u{i}", "content": f"old {i}"})
    await save.ainvoke({"scope": "project", "key": "fresh", "content": "newest fact"})

    found = json.loads(await search.ainvoke({"scope": "both", "limit": 10}))
    assert found["count"] == 10
    scopes = [item["scope"] for item in found["items"]]
    assert "project" in scopes, "fresh project fact starved out by the full user tier"


async def test_memory_save_rejects_bad_keys():
    store = InMemoryStore()
    save, _ = make_memory_tools(store, "E:/ws")
    result = json.loads(await save.ainvoke({"scope": "user", "key": "bad key!", "content": "x"}))
    assert result["error"]["code"] == "INVALID_ARGUMENT"


async def test_project_namespace_isolates_workspaces():
    store = InMemoryStore()
    save, _ = make_memory_tools(store, "E:/alpha")
    await save.ainvoke({"scope": "project", "key": "testcmd", "content": "pytest -q"})

    assert await store.aget(project_namespace("E:/alpha"), "testcmd") is not None
    assert await store.aget(project_namespace("E:/beta"), "testcmd") is None
    assert project_namespace("E:/alpha") == project_namespace("E:/alpha")
    assert "." not in project_namespace("E:/alpha")[1]


async def test_purge_project_memory_leaves_user_tier():
    store = InMemoryStore()
    for i in range(7):
        await store.aput(project_namespace("E:/alpha"), f"a{i}", {"content": str(i)})
    await store.aput(USER_NAMESPACE, "u", {"content": "2"})
    removed = await purge_project_memory(store, "E:/alpha", page=3)
    assert removed == 7
    assert await store.aget(project_namespace("E:/alpha"), "a0") is None
    assert await store.aget(USER_NAMESPACE, "u") is not None


async def test_memory_search_multi_term_and_scores_key_hits_first():
    """Retrieval quality: whitespace terms AND together, and an item whose
    key carries the term outranks an item that only mentions it in content."""
    store = InMemoryStore()
    save, search = make_memory_tools(store, "E:/ws")
    await save.ainvoke({"scope": "user", "key": "editor", "content": "prefers vim keybindings"})
    await save.ainvoke({"scope": "project", "key": "tools", "content": "the editor is vscode"})

    found = json.loads(await search.ainvoke({"scope": "both", "keyword": "editor vim"}))
    keys = [item["key"] for item in found["items"]]
    assert keys == ["editor"], "an item missing one term must drop out of an AND search"
    assert found["items"][0]["score"] >= 3

    both = json.loads(await search.ainvoke({"scope": "both", "keyword": "editor"}))
    assert [item["key"] for item in both["items"]] == ["editor", "tools"]


async def test_memory_expiry_filters_snapshot_and_search():
    """A TTL hides aged items from both read paths - the run-start snapshot
    never injects a fact the search path would have hidden - while the
    rows stay stored for the management surface to delete."""
    from datetime import datetime, timedelta, timezone

    store = InMemoryStore()
    save, search = make_memory_tools(store, "E:/ws", memory_ttl_days=30)
    await save.ainvoke({"scope": "user", "key": "fresh", "content": "fresh fact"})
    await save.ainvoke({"scope": "project", "key": "stale", "content": "stale fact"})
    aged = datetime.now(timezone.utc) - timedelta(days=365)
    store._data[project_namespace("E:/ws")]["stale"].updated_at = aged

    snapshot = await load_memory_snapshot(store, "E:/ws", memory_ttl_days=30)
    assert snapshot["project"] == []
    assert any(item["key"] == "fresh" for item in snapshot["user"])

    found = json.loads(await search.ainvoke({"scope": "both"}))
    assert found["count"] == 1 and found["items"][0]["key"] == "fresh"
    assert await store.aget(project_namespace("E:/ws"), "stale") is not None


async def test_graph_run_saves_memory_and_next_thread_sees_it(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    store = InMemoryStore()
    config_a = {"configurable": {"thread_id": "thread-a"}, "recursion_limit": RECURSION_LIMIT}

    graph_a = build_agent(
        FakeToolCallingModel(responses=[
            _tool_call("c1", "memory_save", {"scope": "user", "key": "lang", "content": "回复用中文"}),
            AIMessage(content="saved"),
        ]),
        ws,
        policy=PermissionPolicy(mode="yolo"),
        store=store,
    )
    await graph_a.ainvoke({"messages": [HumanMessage("记住我的语言偏好")]}, config_a)
    assert await store.aget(USER_NAMESPACE, "lang") is not None

    # Thread B on the same store: its first prompt must carry the snapshot
    # block, proving the cross-conversation injection end to end.
    _PromptCaptureModel.captured.clear()
    snapshot = await load_memory_snapshot(store, str(ws))
    block = memory_block(snapshot)
    assert block is not None and "回复用中文" in block
    graph_b = build_agent(
        _PromptCaptureModel(),
        ws,
        policy=PermissionPolicy(mode="yolo"),
        store=store,
        memory_block=block,
    )
    config_b = {"configurable": {"thread_id": "thread-b"}, "recursion_limit": RECURSION_LIMIT}
    await graph_b.ainvoke({"messages": [HumanMessage("hi")]}, config_b)
    assert _PromptCaptureModel.captured, "model was never called"
    system_blocks = [str(m.content) for m in _PromptCaptureModel.captured[0]]
    assert any("回复用中文" in content and "Memory" in content for content in system_blocks)
    assert memory_block({"user": [], "project": []}) is None


def test_merge_usage_sums_turns_without_aliasing():
    m1 = AIMessage("a", usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15})
    m2 = AIMessage("b", usage_metadata={
        "input_tokens": 20, "output_tokens": 7, "total_tokens": 27,
        "input_token_details": {"cache_read": 4},
    })
    total = _merge_usage(None, m1.usage_metadata)
    total = _merge_usage(total, m2.usage_metadata)
    assert total["input_tokens"] == 30
    assert total["total_tokens"] == 42
    assert total["input_token_details"]["cache_read"] == 4
    # The source message's nested dict must not be aliased into the total.
    assert m1.usage_metadata.get("input_token_details") is None
    assert m2.usage_metadata["input_token_details"]["cache_read"] == 4


def test_transient_filter_rejects_client_errors():
    from langchain_openai.chat_models.base import OpenAIStreamServerError

    assert is_transient_model_error(_bare(openai.RateLimitError))
    assert is_transient_model_error(_bare(openai.APIConnectionError))
    assert is_transient_model_error(_bare(openai.InternalServerError))
    assert is_transient_model_error(_bare(OpenAIStreamServerError))
    assert not is_transient_model_error(_bare(openai.AuthenticationError))
    assert not is_transient_model_error(_bare(openai.BadRequestError))
    assert not is_transient_model_error(ValueError("boom"))


async def test_model_node_retries_transient_errors_once(tmp_path: Path):
    config = {"configurable": {"thread_id": "t-retry"}, "recursion_limit": RECURSION_LIMIT}
    _FlakyModel.attempts = 0
    _FlakyModel.error = _bare(openai.RateLimitError)
    graph = build_agent(_FlakyModel(), tmp_path, policy=PermissionPolicy(mode="yolo"))
    result = await graph.ainvoke({"messages": [HumanMessage("go")]}, config)
    assert _FlakyModel.attempts == 2
    assert result["messages"][-1].content == "recovered"

    # A non-transient error fails the run instead of burning a retry.
    _FlakyModel.attempts = 0
    _FlakyModel.error = ValueError("boom")
    graph2 = build_agent(_FlakyModel(), tmp_path, policy=PermissionPolicy(mode="yolo"))
    try:
        await graph2.ainvoke(
            {"messages": [HumanMessage("go")]},
            {"configurable": {"thread_id": "t-retry-2"}, "recursion_limit": RECURSION_LIMIT},
        )
        raised = False
    except ValueError:
        raised = True
    assert raised and _FlakyModel.attempts == 1


async def test_executor_timeout_fails_the_run_fast(tmp_path: Path):
    config = {"configurable": {"thread_id": "t-timeout"}, "recursion_limit": RECURSION_LIMIT}
    slow = FakeToolCallingModel(responses=[
        _tool_call("c1", "run_command", {"command": "Start-Sleep -Seconds 8"}),
        AIMessage(content="never reached"),
    ])
    graph = build_agent(
        slow,
        tmp_path,
        policy=PermissionPolicy(mode="yolo"),
        executor_run_timeout_s=0.5,
    )
    try:
        await graph.ainvoke({"messages": [HumanMessage("sleep")]}, config)
        raised = False
    except NodeTimeoutError:
        raised = True
    assert raised
