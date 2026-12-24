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
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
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

_KEY_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_MAX_CONTENT_CHARS = 8_000

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
"""Sort floor for items whose store reports no updated_at."""


def project_namespace(workspace_key: str) -> tuple[str, ...]:
    """The project tier namespace for one resolved workspace path.

    A short hash keeps the label within the store's namespace rules (no
    dots, no separators beyond the tuple itself) while staying stable for
    the same directory across runs and processes.
    """
    digest = hashlib.sha1(workspace_key.encode("utf-8", "replace")).hexdigest()[:16]
    return ("project", digest)


class _SaveArgs(BaseModel):
    scope: Literal["user", "project"] = "user"
    key: str = Field(description="short stable slug identifying the memory")
    content: str = Field(description="the fact or preference to remember")


class _SearchArgs(BaseModel):
    scope: Literal["user", "project", "both"] = "both"
    keyword: str | None = Field(default=None, description="case-insensitive substring filter")
    limit: int = Field(default=10, ge=1, le=50)


def make_memory_tools(store: BaseStore, workspace_key: str) -> list[StructuredTool]:
    """Build the memory tool pair bound to one store and workspace.

    The store and the project namespace are captured in a closure, so the
    model-facing schema stays free of infrastructure arguments - the same
    discipline the workspace-rooted tools follow.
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
        if not _KEY_PATTERN.match(key):
            return _error(
                "INVALID_ARGUMENT",
                "key must match [A-Za-z0-9._-] and be 1-64 characters",
            )
        truncated = False
        if len(content) > _MAX_CONTENT_CHARS:
            content = content[:_MAX_CONTENT_CHARS]
            truncated = True
        namespace = namespaces[scope]
        existing = await store.aget(namespace, key)
        first_written = None
        if existing is not None:
            if isinstance(existing.value, dict) and existing.value.get("first_written"):
                first_written = existing.value["first_written"]
            else:
                first_written = existing.updated_at.isoformat()
        value = {"content": content, "first_written": first_written}
        await store.aput(namespace, key, value)
        payload: dict = {"key": key, "scope": scope, "status": "saved"}
        if truncated:
            payload["note"] = f"content truncated at {_MAX_CONTENT_CHARS} chars"
        return json.dumps(payload, ensure_ascii=False)

    async def memory_search(
        scope: Literal["user", "project", "both"] = "both",
        keyword: str | None = None,
        limit: int = 10,
    ) -> str:
        """List stored memory items, newest first across both tiers."""
        scopes = ["user", "project"] if scope == "both" else [scope]
        entries: list[tuple[object, dict]] = []
        for name in scopes:
            found = await store.asearch(namespaces[name], limit=MEMORY_SNAPSHOT_LIMIT)
            for item in found:
                content = ""
                if isinstance(item.value, dict):
                    content = str(item.value.get("content", ""))
                if keyword and keyword.lower() not in (
                    item.key.lower() + "\n" + content.lower()
                ):
                    continue
                entries.append(
                    (
                        item.updated_at,
                        {
                            "scope": name,
                            "key": item.key,
                            "content": content,
                            "updated_at": item.updated_at.isoformat()
                            if item.updated_at is not None
                            else None,
                        },
                    )
                )
        # Newest first across tiers, not tier-concatenated: with the
        # per-tier order alone, a full user tier would starve fresh
        # project facts out of the limit.
        entries.sort(key=lambda pair: pair[0] or _EPOCH, reverse=True)
        items = [entry for _, entry in entries[:limit]]
        return json.dumps({"items": items, "count": len(items)}, ensure_ascii=False)

    save_tool = StructuredTool(
        name="memory_save",
        description=(
            "Persist one durable memory item: a user preference (scope=user, "
            "holds for every conversation) or a project fact (scope=project, "
            "shared across this workspace's threads). Keys are short stable "
            "slugs; saving an existing key overwrites it. Returns a JSON "
            'object: {"key", "scope", "status"} or {"error": {"code", "message"}}.'
        ),
        args_schema=_SaveArgs,
        coroutine=memory_save,
    )
    search_tool = StructuredTool(
        name="memory_search",
        description=(
            "List stored memory items, newest first, optionally filtered by a "
            "case-insensitive substring over key and content. Returns a JSON "
            'object: {"items": [{"scope", "key", "content", "updated_at"}], '
            '"count"} or {"error": {"code", "message"}}.'
        ),
        args_schema=_SearchArgs,
        coroutine=memory_search,
    )
    return [save_tool, search_tool]


async def load_memory_snapshot(store: BaseStore, workspace_key: str) -> dict[str, list[dict]]:
    """Read both memory tiers for the run-start system block."""
    snapshot: dict[str, list[dict]] = {}
    for scope, namespace in (
        ("user", USER_NAMESPACE),
        ("project", project_namespace(workspace_key)),
    ):
        items = []
        for item in await store.asearch(namespace, limit=MEMORY_SNAPSHOT_LIMIT):
            content = ""
            if isinstance(item.value, dict):
                content = str(item.value.get("content", ""))
            items.append({"key": item.key, "content": content})
        snapshot[scope] = items
    return snapshot


async def purge_project_memory(store: BaseStore, workspace_key: str, page: int = 500) -> int:
    """Delete every project-tier item of one workspace; return the count.

    Project deletion removes the workspace's conversation records; leaving
    its memories behind would leak them into a later project recreated at
    the same path. Pages through the namespace until it is empty, so no
    item survives behind an arbitrary page size.
    """
    namespace = project_namespace(workspace_key)
    removed = 0
    while True:
        items = await store.asearch(namespace, limit=page)
        for item in items:
            await store.adelete(namespace, item.key)
            removed += 1
        if len(items) < page:
            return removed


def _error(code: str, message: str) -> str:
    return json.dumps({"error": {"code": code, "message": message}}, ensure_ascii=False)
