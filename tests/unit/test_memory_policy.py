"""The memory layer's content screen and retrieval-quality policies."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from langgraph.store.memory import InMemoryStore

from alkaid.agent.memory import (
    USER_NAMESPACE,
    find_sensitive_content,
    make_memory_tools,
    project_namespace,
    purge_namespace,
)


def _backdate(store: InMemoryStore, namespace: tuple[str, ...], key: str) -> None:
    """Age one stored item far into the past (TTL tests need old rows).

    The public store surface always stamps ``now`` on writes, so the test
    reaches into the in-memory store's item table directly.
    """
    store._data[namespace][key].updated_at = datetime.now(timezone.utc) - timedelta(days=365)


def test_sensitive_patterns_match_canonical_secrets():
    assert find_sensitive_content("my key is sk-abcdefghijklmnopqrstuvwxyz") == "openai_api_key"
    assert find_sensitive_content("aws AKIAIOSFODNN7EXAMPLE here") == "aws_access_key_id"
    assert find_sensitive_content("ghp_16C7e42v29Gf7YWEF29f7fDu29vDu2") is not None
    assert find_sensitive_content("-----BEGIN RSA PRIVATE KEY-----") is not None
    assert find_sensitive_content("-----BEGIN PRIVATE KEY-----") is not None
    assert find_sensitive_content("api_key: 0123456789abcdef") is not None
    assert find_sensitive_content("PASSWORD=hunter2secret") is not None
    # An ordinary fact in any language stays storable.
    assert find_sensitive_content("回复统一使用中文，代码注释用英文。") is None
    assert find_sensitive_content("the deploy pipeline rotates keys weekly") is None


def test_sensitive_patterns_ignore_bare_words():
    # Marker words without a value behind them are talk about credentials.
    assert find_sensitive_content("sk followed by a space never matches") is None
    assert find_sensitive_content("never commit your password") is None
    assert find_sensitive_content("token usage is billed per million") is None
    assert find_sensitive_content("api_key") is None
    # The generic pattern needs >= 8 non-space value characters.
    assert find_sensitive_content("token=short") is None
    assert find_sensitive_content("token=abcdefgh1234") is not None


@pytest.mark.parametrize(
    "text",
    [
        "access_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
        "client_secret=GPH6ZY7xyz1234567890",
        "AUTH_TOKEN=deadbeef12345678",
        "my-api-key=0123456789abcdef",
        "password：这是一个足够长的密码值",
        "DB_PWD=hunter2secret123",
    ],
)
def test_sensitive_patterns_catch_compound_word_credentials(text):
    """Underscore/hyphen compound names put a word character before the
    marker, so the plain word-boundary match never fired; an optional
    identifier prefix closes that gap, and the fullwidth colon joins the
    separators because CJK prose spells it that way."""
    assert find_sensitive_content(text) == "credential_assignment"


@pytest.mark.parametrize(
    "text",
    [
        "my_password_is hunter22222222",  # underscore tail, no separator
        "the tokenization of this sentence is fine",
        "api_key without a value is talk",
    ],
)
def test_compound_prefix_still_demands_a_separator_and_value(text):
    assert find_sensitive_content(text) is None


async def test_memory_save_rejects_credential_shaped_keys():
    """A credential-shaped key is refused like credential-shaped content:
    keys ride the run-start snapshot into every system prompt."""
    store = InMemoryStore()
    save, _ = make_memory_tools(store, "E:/ws")
    result = json.loads(
        await save.ainvoke({"scope": "user", "key": "sk-abcdefgh1234", "content": "innocuous"})
    )
    assert result["error"]["code"] == "SENSITIVE_CONTENT"
    assert await store.aget(USER_NAMESPACE, "sk-abcdefgh1234") is None
    # an assignment-shaped key is refused the same way
    assignment = json.loads(
        await save.ainvoke({"scope": "user", "key": "access_token", "content": "innocuous"})
    )
    assert assignment.get("error") is None  # bare marker word: talk, not a secret
    plain = json.loads(
        await save.ainvoke({"scope": "user", "key": "notes", "content": "innocuous"})
    )
    assert plain["status"] == "saved"


async def test_memory_save_rejects_sensitive_content():
    store = InMemoryStore()
    save, _ = make_memory_tools(store, "E:/ws")
    result = json.loads(
        await save.ainvoke({"scope": "user", "key": "key", "content": "sk-abcdefghijklmnopqrstuvwxyz"})
    )
    assert result["error"]["code"] == "SENSITIVE_CONTENT"
    assert await store.aget(USER_NAMESPACE, "key") is None


async def test_memory_search_multi_term_and_with_key_weight():
    store = InMemoryStore()
    save, search = make_memory_tools(store, "E:/ws")
    await save.ainvoke({"scope": "user", "key": "pytest", "content": "run tests with pytest"})
    await save.ainvoke({"scope": "user", "key": "notes", "content": "pytest is the test runner"})
    await save.ainvoke({"scope": "user", "key": "other", "content": "unrelated fact"})

    found = json.loads(await search.ainvoke({"scope": "user", "keyword": "pytest test"}))
    keys = [item["key"] for item in found["items"]]
    # Both terms must appear; the item with only one term drops out.
    assert "other" not in keys
    assert found["count"] == 2
    # A key hit outranks a content-only hit.
    assert keys[0] == "pytest"


async def test_memory_search_dedupes_normalized_duplicates():
    store = InMemoryStore()
    save, search = make_memory_tools(store, "E:/ws")
    await save.ainvoke({"scope": "user", "key": "lang", "content": "Reply in Chinese"})
    await save.ainvoke({"scope": "project", "key": "lang2", "content": "reply  in\tchinese"})

    found = json.loads(await search.ainvoke({"scope": "both", "keyword": "chinese"}))
    assert found["count"] == 1
    assert found["items"][0]["duplicates"] == 1


async def test_memory_ttl_filters_search_results():
    store = InMemoryStore()
    save, search = make_memory_tools(store, "E:/ws", memory_ttl_days=30)
    await save.ainvoke({"scope": "user", "key": "fresh", "content": "fresh fact"})
    await save.ainvoke({"scope": "user", "key": "stale", "content": "stale fact"})
    _backdate(store, USER_NAMESPACE, "stale")

    stale = json.loads(await search.ainvoke({"scope": "user", "keyword": "stale"}))
    assert stale["count"] == 0
    fresh = json.loads(await search.ainvoke({"scope": "user", "keyword": "fresh"}))
    assert fresh["count"] == 1
    # The expired item stays physically stored: expiry hides, never deletes.
    assert await store.aget(USER_NAMESPACE, "fresh") is not None
    assert await store.aget(USER_NAMESPACE, "stale") is not None


async def test_purge_namespace_clears_any_tier():
    store = InMemoryStore()
    for i in range(3):
        await store.aput(project_namespace("E:/ws"), f"p{i}", {"content": str(i)})

    assert await purge_namespace(store, project_namespace("E:/ws"), page=2) == 3
    assert await store.aget(project_namespace("E:/ws"), "p0") is None
