"""Cross-thread memory tools backed by a LangGraph store.

Memory is deliberately two-tier: a user tier of global preferences that
applies to every conversation regardless of workspace, and a project tier
of workspace facts shared across the threads of one workspace and
invisible to every other. The model reads and writes both tiers through
these tools; at run start a summary of what is stored rides the system
prompt the same way project instructions do, so a fresh thread already
knows both tiers without searching first.

Values are plain mappings; the store resets its own timestamps on
overwrite, so the first-written time is preserved inside the value by
hand. Both tools are coroutine-only: the async store refuses its sync
surface on the event loop's thread, and the executor always awaits
``ainvoke``.

Two content policies live here rather than in the permission layer
(which rules on tool categories, not content): credential-shaped content
is refused on write - fail-loud, never silently redacted - and items
older than the configured TTL are skipped on every read path while
staying physically stored until a human deletes them.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from typing import Literal

from langchain_core.tools import StructuredTool
from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

USER_NAMESPACE: tuple[str, ...] = ("user",)
"""The global tier: preferences that hold for every thread and workspace."""

MEMORY_TOOL_NAMES = frozenset({"memory_save", "memory_search"})
"""Tools this module contributes to the agent toolset."""

MEMORY_SNAPSHOT_LIMIT = 50
"""Items per tier loaded into the run-start system-prompt block."""

SENSITIVE_CONTENT_CODE = "SENSITIVE_CONTENT"
"""Error code returned when content matches a credential pattern."""

KEY_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
"""Shape every memory key must have (shared with the management API)."""

MAX_CONTENT_CHARS = 8_000
"""Longest content stored; the save tool truncates, the API refuses."""

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
"""Sort floor for items whose store reports no updated_at."""

_SENSITIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Every marker pattern demands value characters behind it, so the
    # bare word ("sk", "token") reads as talk about credentials while
    # the shaped value reads as the credential itself.
    ("openai_api_key", re.compile(r"\bsk-[A-Za-z0-9_-]{8,}")),
    ("aws_access_key_id", re.compile(r"\bAKIA[0-9A-Z]{8,}")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{8,}")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{8,}")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{8,}")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    (
        "credential_assignment",
        re.compile(
            r"(?i)\b(?:[a-z][a-z0-9]*[_-])?"
            r"(?:api[_-]?key|apikey|secret|token|password|passwd|pwd)"
            r"\s*[:=＝：]\s*\S{8,}"
        ),
    ),
)


def find_sensitive_content(text: str) -> str | None:
    """The label of the first credential pattern in ``text``, or None.

    Used by both write channels - the model-facing save tool and the
    management REST surface - screening the content AND the key, so
    neither channel can park a secret the other would have refused: a
    credential-shaped key rides the run-start snapshot into every
    system prompt exactly like content would. Only the pattern label is
    reported, never the matched text.
    """
    for label, pattern in _SENSITIVE_PATTERNS:
        if pattern.search(text):
            return label
    return None


def normalize_memory_content(content: str) -> str:
    """The dedup key of one content: case-folded, whitespace-collapsed."""
    return " ".join(content.lower().split())


def as_utc(moment: datetime | None) -> datetime:
    """One timestamp normalized to aware UTC; None becomes the epoch.

    SQLite-backed stores hand out naive datetimes (their columns carry
    no zone); reading them as UTC keeps comparisons against the TTL
    cutoff well-defined.
    """
    if moment is None:
        return _EPOCH
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


def memory_ttl_cutoff(memory_ttl_days: int | None) -> datetime | None:
    """The UTC instant before which an item counts as expired.

    ``None`` (or a non-positive value) disables expiry. The cutoff is
    compared against each item's updated_at on read paths only: expired
    rows stay stored until deleted through the management surface.
    """
    if memory_ttl_days is None or memory_ttl_days <= 0:
        return None
    return datetime.now(timezone.utc) - timedelta(days=memory_ttl_days)


def is_expired(moment: datetime | None, cutoff: datetime | None) -> bool:
    """Whether one timestamp fell before the TTL cutoff."""
    return cutoff is not None and as_utc(moment) < cutoff


def project_namespace(workspace_key: str) -> tuple[str, ...]:
    """The project tier namespace for one resolved workspace path.

    A short hash keeps the label within the store's namespace rules (no
    dots, no separators beyond the tuple itself) while staying stable for
    the same directory across runs and processes.
    """
    digest = hashlib.sha1(workspace_key.encode("utf-8", "replace")).hexdigest()[:16]
    return ("project", digest)


async def upsert_memory(
    store: BaseStore, namespace: tuple[str, ...], key: str, content: str
) -> dict:
    """Write one item, preserving its first-written time across overwrites.

    The shared write path of the save tool and the management REST
    surface, so both channels stamp identical values.
    """
    existing = await store.aget(namespace, key)
    first_written = None
    if existing is not None:
        if isinstance(existing.value, dict) and existing.value.get("first_written"):
            first_written = existing.value["first_written"]
        elif existing.updated_at is not None:
            first_written = as_utc(existing.updated_at).isoformat()
    else:
        first_written = datetime.now(timezone.utc).isoformat()
    await store.aput(namespace, key, {"content": content, "first_written": first_written})
    return {"key": key, "status": "saved"}


class _SaveArgs(BaseModel):
    scope: Literal["user", "project"] = "user"
    key: str = Field(description="short stable slug identifying the memory")
    content: str = Field(description="the fact or preference to remember")


class _SearchArgs(BaseModel):
    scope: Literal["user", "project", "both"] = "both"
    keyword: str | None = Field(
        default=None,
        description="space-separated terms; every term must match key or content",
    )
    limit: int = Field(default=10, ge=1, le=50)


def make_memory_tools(
    store: BaseStore, workspace_key: str, memory_ttl_days: int | None = None
) -> list[StructuredTool]:
    """Build the memory tool pair bound to one store and workspace.

    The store, the project namespace, and the optional TTL (whole days;
    items not updated within it are hidden from reads) are captured in a
    closure, so the model-facing schema stays free of infrastructure
    arguments - the same discipline the workspace-rooted tools follow.
    """
    namespaces = {
        "user": USER_NAMESPACE,
        "project": project_namespace(workspace_key),
    }

    async def memory_save(
        scope: Literal["user", "project"] = "user",
        key: str = "",
        content: str = "",
    ) -> str:
        """Persist one memory item."""
        if not KEY_PATTERN.match(key):
            return _error(
                "INVALID_ARGUMENT",
                "key must match [A-Za-z0-9._-] and be 1-64 characters",
            )
        sensitive = find_sensitive_content(key)
        if sensitive is not None:
            return _error(
                SENSITIVE_CONTENT_CODE,
                f"key matches pattern '{sensitive}'; rewrite without the secret",
            )
        sensitive = find_sensitive_content(content)
        if sensitive is not None:
            return _error(
                SENSITIVE_CONTENT_CODE,
                f"content matches pattern '{sensitive}'; rewrite without the secret",
            )
        truncated = False
        if len(content) > MAX_CONTENT_CHARS:
            content = content[:MAX_CONTENT_CHARS]
            truncated = True
        saved = await upsert_memory(store, namespaces[scope], key, content)
        payload: dict = {"key": saved["key"], "scope": scope, "status": "saved"}
        if truncated:
            payload["note"] = f"content truncated at {MAX_CONTENT_CHARS} chars"
        return json.dumps(payload, ensure_ascii=False)

    async def memory_search(
        scope: Literal["user", "project", "both"] = "both",
        keyword: str | None = None,
        limit: int = 10,
    ) -> str:
        """List stored memory items, best matches first across both tiers."""
        scopes = ["user", "project"] if scope == "both" else [scope]
        terms = [term.lower() for term in (keyword or "").split()]
        cutoff = memory_ttl_cutoff(memory_ttl_days)
        entries: list[dict] = []
        for name in scopes:
            for item in await store.asearch(namespaces[name], limit=MEMORY_SNAPSHOT_LIMIT):
                if is_expired(item.updated_at, cutoff):
                    continue
                content = ""
                if isinstance(item.value, dict):
                    content = str(item.value.get("content", ""))
                key_lower = item.key.lower()
                content_lower = content.lower()
                score = 0
                matched = True
                for term in terms:
                    if term in key_lower:
                        score += 3
                    elif term in content_lower:
                        score += 1
                    else:
                        matched = False
                        break
                if not matched:
                    continue
                entries.append(
                    {
                        "scope": name,
                        "key": item.key,
                        "content": content,
                        "moment": as_utc(item.updated_at),
                        "updated_at": item.updated_at.isoformat()
                        if item.updated_at is not None
                        else None,
                        "score": score,
                    }
                )
        # Same normalized content collapses onto its newest copy: the
        # tiers and the keys may differ, but the model asked for facts,
        # not for every phrasing of one. The collapse count rides the
        # surviving item as ``duplicates``.
        groups: dict[str, list[dict]] = {}
        for entry in entries:
            groups.setdefault(normalize_memory_content(entry["content"]), []).append(entry)
        ranked: list[dict] = []
        for group in groups.values():
            group.sort(key=lambda entry: entry["moment"], reverse=True)
            winner = dict(group[0])
            winner["duplicates"] = len(group) - 1
            ranked.append(winner)
        # Best match first (a key hit outweighs a content hit), then
        # newest - ranked across tiers, not tier-concatenated: with the
        # per-tier order alone, a full user tier would starve fresh
        # project facts out of the limit.
        ranked.sort(key=lambda entry: (entry["score"], entry["moment"]), reverse=True)
        items = [
            {
                "scope": entry["scope"],
                "key": entry["key"],
                "content": entry["content"],
                "updated_at": entry["updated_at"],
                "duplicates": entry["duplicates"],
                "score": entry["score"],
            }
            for entry in ranked[:limit]
        ]
        return json.dumps({"items": items, "count": len(items)}, ensure_ascii=False)

    save_tool = StructuredTool(
        name="memory_save",
        description=(
            "Persist one durable memory item: a user preference (scope=user, "
            "holds for every conversation) or a project fact (scope=project, "
            "shared across this workspace's threads). Keys are short stable "
            "slugs; saving an existing key overwrites it. A key or content "
            "that looks like a credential (API key, private key, password "
            "assignment) is refused with SENSITIVE_CONTENT - rephrase without "
            "the secret value. Returns a JSON object: {\"key\", \"scope\", "
            "\"status\"} or {\"error\": {\"code\", \"message\"}}."
        ),
        args_schema=_SaveArgs,
        coroutine=memory_save,
    )
    search_tool = StructuredTool(
        name="memory_search",
        description=(
            "List stored memory items ranked by relevance: every "
            "whitespace-separated keyword term must match the key or the "
            "content (case-insensitive), key hits weigh more, and items "
            "with identical content collapse onto the newest copy. Returns "
            "a JSON object: {\"items\": [{\"scope\", \"key\", \"content\", "
            "\"updated_at\", \"duplicates\", \"score\"}], \"count\"} or "
            "{\"error\": {\"code\", \"message\"}}."
        ),
        args_schema=_SearchArgs,
        coroutine=memory_search,
    )
    return [save_tool, search_tool]


async def load_memory_snapshot(
    store: BaseStore, workspace_key: str, memory_ttl_days: int | None = None
) -> dict[str, list[dict]]:
    """Read both memory tiers for the run-start system block.

    Items older than the TTL are skipped, so the injected snapshot never
    feeds the model a fact the search path would have hidden.
    """
    cutoff = memory_ttl_cutoff(memory_ttl_days)
    snapshot: dict[str, list[dict]] = {}
    for scope, namespace in (
        ("user", USER_NAMESPACE),
        ("project", project_namespace(workspace_key)),
    ):
        items = []
        for item in await store.asearch(namespace, limit=MEMORY_SNAPSHOT_LIMIT):
            if is_expired(item.updated_at, cutoff):
                continue
            content = ""
            if isinstance(item.value, dict):
                content = str(item.value.get("content", ""))
            items.append({"key": item.key, "content": content})
        snapshot[scope] = items
    return snapshot


async def purge_namespace(
    store: BaseStore, namespace: tuple[str, ...], page: int = 500
) -> int:
    """Delete every item under one exact namespace; return the count.

    Pages through the namespace until it is empty, so no item survives
    behind an arbitrary page size. The management surface clears whole
    tiers with this; project deletion reaches it through
    :func:`purge_project_memory`.
    """
    removed = 0
    while True:
        items = await store.asearch(namespace, limit=page)
        for item in items:
            await store.adelete(namespace, item.key)
            removed += 1
        if len(items) < page:
            return removed


async def purge_project_memory(store: BaseStore, workspace_key: str, page: int = 500) -> int:
    """Delete every project-tier item of one workspace; return the count.

    Project deletion removes the workspace's conversation records; leaving
    its memories behind would leak them into a later project recreated at
    the same path.
    """
    return await purge_namespace(store, project_namespace(workspace_key), page=page)


def _error(code: str, message: str) -> str:
    return json.dumps({"error": {"code": code, "message": message}}, ensure_ascii=False)
