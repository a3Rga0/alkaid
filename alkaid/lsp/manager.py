"""Documents, diagnostics, and server lifetime for one workspace.

:class:`LspManager` is the reconciliation layer between what is on disk
and what the server believes: before any query, ``ensure_sync`` compares
the file's bytes with the text the server was last told about and sends
exactly one of nothing, a didOpen, or a full-replacement didChange -
the server is never shown a stale file, and an unchanged file costs no
traffic. Diagnostics arrive the other way, pushed by the server as
``textDocument/publishDiagnostics`` notifications; the manager
accumulates them per file and, because "the query happened" must not
mean "the analysis finished", a wait with a bounded window (2 seconds
by default) lets a fresh sync's diagnostics land before the caller
reads - and then waits out a short quiet stretch after the newest push,
because the first push after a sync can be an empty acknowledgment
ahead of the analysis that supersedes it. A server that advertises pull
diagnostics (``textDocument/documentDiagnostic``) is asked directly
instead, though the one this project ships does not.

Positions need translating at this boundary: the protocol counts
columns in UTF-16 code units (so one emoji is two), Python strings
count characters (so one emoji is one). The conversion here is exact in
both directions on every boundary - a column landing inside a
surrogate pair maps to the character that pair begins, the only sane
answer, and boundary columns round-trip identically.

The module also owns the pool: one manager - and therefore one server
process, hundreds of megabytes in steady state - per workspace, keyed
by the case-folded resolved workspace path, started lazily on first
use, and recycled after a quiet stretch (shutdown/exit, then reaped
from the pool; the next request pays the cold start again, honestly).
The module-level default pool is deliberate global state with the same
rationale as the file-edit lock: one server per workspace is the
resource bound itself. Tests isolate by building their own pool.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from alkaid.lsp.client import (
    LspClient,
    LspTimeoutError,
    LspUnavailableError,
    ServerExitedError,
    resolve_server_command,
)

log = logging.getLogger("alkaid.lsp.manager")

IDLE_TIMEOUT_S = 600.0
"""Quiet stretch after which a manager shuts its server down and leaves
the pool; the next request for that workspace starts a fresh one."""

DIAGNOSTICS_PUSH_WAIT_S = 2.0
"""Default window waited for the server's diagnostics push after a sync.
Large workspaces analyze in the background; past this window the cached
diagnostics answer with a not-fresh flag and the caller discloses that."""

DIAGNOSTICS_QUIESCE_S = 0.75
"""Quiet stretch that must pass after the latest diagnostics push before
a wait reads the cache. The first push after a sync can be an empty
acknowledgment the server sends ahead of its analysis; the answer that
supersedes it lands milliseconds to seconds later, and every push
restarts the window, so a chatty analysis still settles inside the
caller's budget."""

PUBLISH_DIAGNOSTICS = "textDocument/publishDiagnostics"

ClientFactory = Callable[[Path], Awaitable[LspClient]]
"""Builds a started, handshaken client for a workspace root."""


# -- UTF-16 column arithmetic ---------------------------------------------


def char_index_to_utf16(text: str, index: int) -> int:
    """A Python character index into ``text`` as a UTF-16 code unit count.

    Characters outside the Basic Multilingual Plane (emoji, rare Han)
    are surrogate pairs on the wire and count two. ``index`` must be a
    boundary in ``0..len(text)``; anything else is a caller bug and
    raises ValueError rather than silently misplacing the column.
    """
    if not 0 <= index <= len(text):
        raise ValueError(f"index {index} out of range for {len(text)} characters")
    units = 0
    for ch in text[:index]:
        units += 2 if ord(ch) >= 0x10000 else 1
    return units


def utf16_to_char_index(text: str, offset: int) -> int:
    """A UTF-16 code unit offset in ``text`` as a Python character index.

    Exact on every code-unit boundary (a boundary never splits a
    surrogate pair). An offset landing inside a pair - only a malformed
    position is ever there - yields the index of the character the pair
    ends in, i.e. the next character boundary; an offset past the end
    clamps to ``len(text)``. Negative offsets are a caller bug and
    raise ValueError.
    """
    if offset < 0:
        raise ValueError(f"offset {offset} is negative")
    units = 0
    for i, ch in enumerate(text):
        if units >= offset:
            return i
        units += 2 if ord(ch) >= 0x10000 else 1
    return len(text)


# -- URI helpers -----------------------------------------------------------


def path_to_uri(path: str | Path) -> str:
    """Absolute path as a file URI, the form document uris take."""
    return Path(path).resolve().as_uri()


def uri_to_path(uri: str) -> Path:
    """file URI back to a local path; non-file schemes are refused.

    Percent escapes are decoded. A UNC host other than localhost has no
    single local path and raises ValueError, as does any non-file URI.
    """
    parsed = urlparse(uri)
    if parsed.scheme != "file":
        raise ValueError(f"not a file URI: {uri!r}")
    if parsed.netloc and parsed.netloc not in ("", "localhost"):
        raise ValueError(f"file URI on a remote host has no local path: {uri!r}")
    path = unquote(parsed.path)
    # file:///C:/x carries a leading slash before the drive letter.
    if len(path) > 1 and path[0] == "/" and path[1].isalpha() and path[2:3] == ":":
        path = path[1:]
    return Path(path)


def workspace_key(workspace: str | Path) -> str:
    """The pool key of a workspace: resolved, then case-folded.

    Windows paths are case-insensitive; one server per workspace must
    not become two because a caller spelled the drive letter
    differently.
    """
    return os.path.normcase(str(Path(workspace).resolve()))


def canonical_uri(uri: str) -> str:
    """A uri in the one spelling this module keys documents by.

    Servers re-encode what they were told - the drive colon
    percent-encoded, the drive letter case-folded - so a push keyed by
    its raw spelling would never meet the document it belongs to.
    Round-tripping through the local path restores the spelling
    ``Path.as_uri`` produced at didOpen time; anything that is not a
    local file URI keeps its raw form, and so do paths that cannot be
    resolved right now.
    """
    try:
        return uri_to_path(uri).resolve().as_uri()
    except (ValueError, OSError):
        return uri


def _decode_source(data: bytes) -> str:
    """Decode file bytes for the server: UTF-8, BOM-tolerant, lossy.

    A file that is not clean UTF-8 still syncs (the server sees
    replacement characters and reports what it can) instead of failing
    the whole query; source files this project touches are UTF-8.
    """
    return data.decode("utf-8-sig", errors="replace")


# -- per-document state ----------------------------------------------------


@dataclass
class _OpenDoc:
    """What the server currently believes about one open document."""

    version: int
    text: str
    diag_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    """Set when a diagnostics push arrived after the last content sync."""
    last_push_at: float | None = field(default=None, repr=False)
    """Monotonic clock of the newest push, None until the first one."""

    def resynced(self, text: str) -> None:
        """Mark the document as told new content: version up, wait anew."""
        self.version += 1
        self.text = text
        self.diag_event.clear()
        self.last_push_at = None


# -- the manager -----------------------------------------------------------


class LspManager:
    """Document synchronization and diagnostics for one workspace root.

    Build through :meth:`LspPool.get` (or hand it any client with the
    same surface - that seam is what tests drive). The manager must be
    created inside a running event loop: it starts an idle watchdog and
    subscribes to the client's diagnostics pushes at construction.
    """

    def __init__(
        self,
        root: str | Path,
        client: LspClient,
        *,
        on_idle: Callable[[], None] | None = None,
        idle_timeout_s: float = IDLE_TIMEOUT_S,
        diagnostics_wait_s: float = DIAGNOSTICS_PUSH_WAIT_S,
    ) -> None:
        self.root = Path(root).resolve()
        self._client = client
        self._on_idle = on_idle
        self._idle_timeout_s = idle_timeout_s
        self._diagnostics_wait_s = diagnostics_wait_s
        self._docs: dict[str, _OpenDoc] = {}
        self._diag_cache: dict[str, list[dict]] = {}
        self._last_used = time.monotonic()
        self._closed = False
        self._watchdog: asyncio.Task | None = None
        self._idle_close_task: asyncio.Task | None = None
        self._timeout_evict_task: asyncio.Task | None = None
        self._consecutive_timeouts = 0
        if idle_timeout_s > 0:
            self._watchdog = asyncio.create_task(
                self._idle_watchdog(), name=f"alkaid-lsp-idle-{workspace_key(self.root)}"
            )
        client.add_notification_handler(PUBLISH_DIAGNOSTICS, self._on_publish)

    # -- document synchronization ------------------------------------------

    SYNC_NONE = "none"
    SYNC_DID_OPEN = "didOpen"
    SYNC_DID_CHANGE = "didChange"

    async def ensure_sync(self, path: str | Path) -> str:
        """Make the server's view of ``path`` match the disk, exactly.

        Returns the document uri every other call here wants. A file
        never opened is didOpened with its full text; a file whose bytes
        changed on disk since the last sync gets one full-replacement
        didChange (incremented version); a file that did not change
        gets nothing - comparing costs a read, resending costs the
        server a reanalysis. Reading the file is the caller's cage
        check's sibling: this layer takes absolute paths and raises
        OSError (FileNotFoundError among them) straight from the read.
        """
        uri, _action = await self.sync_document(path)
        return uri

    async def sync_document(self, path: str | Path) -> tuple[str, str]:
        """ensure_sync's work with the sync action reported: ``didOpen``,
        ``didChange``, or ``none`` when the server's view already
        matched the disk.

        Callers that reconcile server-computed edits with the disk -
        the rename tool - need the distinction: a didChange means the
        disk moved under the text the server last held, so anything the
        server computed from that text may be stale, while a didOpen
        only means this session had not synced the file before."""
        self._touch()
        absolute = Path(path).resolve()
        uri = absolute.as_uri()
        text = _decode_source(absolute.read_bytes())
        doc = self._docs.get(uri)
        if doc is None:
            await self._client.notify(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": uri,
                        "languageId": "python",
                        "version": 1,
                        "text": text,
                    }
                },
            )
            self._docs[uri] = _OpenDoc(version=1, text=text)
            return uri, self.SYNC_DID_OPEN
        if doc.text != text:
            await self._client.notify(
                "textDocument/didChange",
                {
                    "textDocument": {"uri": uri, "version": doc.version + 1},
                    "contentChanges": [{"text": text}],
                },
            )
            doc.resynced(text)
            return uri, self.SYNC_DID_CHANGE
        return uri, self.SYNC_NONE

    def synced_text(self, path: str | Path) -> str | None:
        """The text the server was last told for ``path``, None never
        synced. A caller about to apply server-computed edits to the
        file compares this with the disk: equality is the proof the
        edits were computed against the bytes about to be rewritten."""
        doc = self._docs.get(Path(path).resolve().as_uri())
        return None if doc is None else doc.text

    # -- diagnostics -------------------------------------------------------

    async def wait_diagnostics(
        self, uri: str, *, timeout_s: float | None = None
    ) -> tuple[list[dict], bool]:
        """The diagnostics for ``uri`` and whether they are fresh.

        Fresh means: a push arrived after the last content sync and the
        quiesce window settled inside the budget, or the server answered
        a pull request just now. A push is not read the instant it
        lands, though - the first one after a sync can be an empty
        acknowledgment ahead of the server's background analysis, so the
        answer waits out a short quiesce window (each newer push
        restarting it) inside the caller's budget. Not fresh means that
        budget ran out - with nothing pushed after the last sync, or
        before the pushes had settled - and the cached list returns
        anyway, second element False, for an honest caller to disclose.
        A server advertising ``diagnosticProvider`` is pulled from
        directly; the shipped one does not, and waits for its push.
        """
        self._touch()
        if "diagnosticProvider" in self._client.capabilities:
            result = await self._client.request(
                "textDocument/documentDiagnostic", {"textDocument": {"uri": uri}}
            )
            items = result.get("items", []) if isinstance(result, dict) else []
            self._diag_cache[canonical_uri(uri)] = list(items)
            doc = self._docs.get(canonical_uri(uri))
            if doc is not None:
                doc.diag_event.set()
            return list(items), True
        wait = self._diagnostics_wait_s if timeout_s is None else timeout_s
        canonical = canonical_uri(uri)
        doc = self._docs.get(canonical)
        if doc is None:
            return list(self._diag_cache.get(canonical, [])), False
        started = time.monotonic()
        if not doc.diag_event.is_set():
            try:
                await asyncio.wait_for(doc.diag_event.wait(), wait)
            except TimeoutError:
                return list(self._diag_cache.get(canonical, [])), False
        remaining = wait - (time.monotonic() - started)
        settled = await self._quiesce(doc, max(0.0, remaining))
        # A budget that ran out inside the quiesce window leaves the
        # newest push possibly superseded mid-analysis; the honest flag
        # is not fresh, and an honest caller discloses that.
        return list(self._diag_cache.get(canonical, [])), settled

    def diagnostics(self, uri: str) -> list[dict]:
        """The cached diagnostics for ``uri`` right now, no waiting.

        Whatever the server last pushed, possibly nothing yet; callers
        that need settled answers go through :meth:`wait_diagnostics`.
        """
        return list(self._diag_cache.get(canonical_uri(uri), []))

    # -- passthrough and lifecycle ------------------------------------------

    async def request(
        self, method: str, params: Any = None, *, timeout_s: float | None = None
    ) -> Any:
        """One request through to the server, refreshing the idle clock.

        A server that hangs is recycled: two consecutive requests
        timing out (any success in between resets the count) mark this
        manager done and evict it from its pool, so the next
        acquisition builds a fresh server instead of talking to a
        corpse. The eviction runs as its own task - the caller sees its
        own timeout immediately, not the shutdown sequence."""
        self._touch()
        try:
            result = await self._client.request(method, params, timeout_s=timeout_s)
        except LspTimeoutError:
            self._consecutive_timeouts += 1
            if self._consecutive_timeouts >= 2 and not self._closed:
                self._schedule_timeout_eviction()
            raise
        except ServerExitedError:
            # A dead process never recovers in place. Evict immediately so
            # the next pool acquisition starts a fresh server.
            if not self._closed:
                self._schedule_timeout_eviction()
            raise
        self._consecutive_timeouts = 0
        return result

    def _schedule_timeout_eviction(self) -> None:
        """Evict this manager after repeated timeouts: pop it from the
        pool first (a dying manager must never be handed out again),
        then close its server with the usual bounded shutdown."""
        log.warning(
            "lsp manager for %s failed repeatedly or exited; evicting its server",
            self.root,
        )
        if self._on_idle is not None:
            try:
                self._on_idle()
            except Exception:  # noqa: BLE001 - eviction must not stop shutdown
                log.exception("timeout-eviction callback failed")
        # Kept on the instance: the loop holds only weak references to
        # tasks, so an unreferenced close task could be collected mid-run.
        self._timeout_evict_task = asyncio.create_task(
            self.aclose(), name="alkaid-lsp-timeout-close"
        )

    @property
    def client(self) -> LspClient:
        """The underlying client, for capabilities and process facts."""
        return self._client

    @property
    def closed(self) -> bool:
        """True once closed or its server process exited."""
        return self._closed or getattr(self._client, "returncode", None) is not None

    async def aclose(self) -> None:
        """Shut the server down and stop the watchdog; idempotent.

        The document bookkeeping dies with the manager: a fresh manager
        starts every document at version 1 again, which is exactly what
        the new server process has seen.
        """
        if self._closed:
            return
        self._closed = True
        if self._watchdog is not None:
            self._watchdog.cancel()
            self._watchdog = None
        self._docs.clear()
        self._diag_cache.clear()
        await self._client.aclose()

    # -- internals ---------------------------------------------------------

    async def _quiesce(self, doc: _OpenDoc, budget_s: float) -> bool:
        """Let a just-pushed diagnostics answer settle before it is read.

        Every push restarts the quiet window, so an acknowledgment
        followed by the real analysis answer (or several partial ones)
        still settles inside the budget. Returns whether the quiet
        window was met; False means the budget ran out first and the
        newest push may still be superseded."""
        deadline = time.monotonic() + budget_s
        while True:
            now = time.monotonic()
            last = doc.last_push_at
            if last is not None and now - last >= DIAGNOSTICS_QUIESCE_S:
                return True
            if now >= deadline:
                return False
            step = min(0.05, deadline - now)
            if last is not None:
                step = min(step, DIAGNOSTICS_QUIESCE_S - (now - last))
            await asyncio.sleep(max(0.0, step))

    def _touch(self) -> None:
        self._last_used = time.monotonic()

    def _on_publish(self, params: dict) -> None:
        """Cache one diagnostics push; unblock whoever waits on the uri.

        Pushes for documents this manager never synced are cached too -
        servers sometimes report project-wide - they simply have nobody
        waiting on them. The uri is canonicalized first: the server's
        spelling of a path need not be the one didOpen sent.
        """
        uri = params.get("uri")
        if not isinstance(uri, str):
            log.debug("publishDiagnostics without a uri: %r", params)
            return
        diagnostics = params.get("diagnostics") or []
        canonical = canonical_uri(uri)
        self._diag_cache[canonical] = list(diagnostics)
        doc = self._docs.get(canonical)
        if doc is not None:
            doc.last_push_at = time.monotonic()
            doc.diag_event.set()

    async def _idle_watchdog(self) -> None:
        """Close the manager once it has been quiet for the whole timeout.

        Every manager operation refreshes the clock; a manager unused
        for the full window costs a server process hundreds of
        megabytes for nothing, so it is shut down (graceful sequence,
        kill backstop) and evicted from its pool - the next request for
        the workspace builds a fresh one and pays the cold start, which
        the caller sees in the request's duration. The close runs as its
        own task because aclose cancels this watchdog.
        """
        try:
            while True:
                await asyncio.sleep(self._idle_timeout_s)
                if time.monotonic() - self._last_used >= self._idle_timeout_s:
                    break
        except asyncio.CancelledError:
            return
        log.info(
            "lsp manager for %s idle for %.0fs; shutting its server down",
            self.root,
            self._idle_timeout_s,
        )
        if self._on_idle is not None:
            try:
                self._on_idle()
            except Exception:  # noqa: BLE001 - eviction must not stop shutdown
                log.exception("idle-eviction callback failed")
        # Kept on the instance: the loop holds only weak references to
        # tasks, so an unreferenced close task could be collected mid-run.
        self._idle_close_task = asyncio.create_task(
            self.aclose(), name="alkaid-lsp-idle-close"
        )


# -- the pool --------------------------------------------------------------


async def default_client_factory(root: Path) -> LspClient:
    """Start the bundled language server for ``root``.

    The typed unavailable error is raised exactly when the server
    wheels are missing from this environment, so callers can report it
    as a structured condition instead of an import crash.
    """
    command = resolve_server_command()
    if command is None:
        raise LspUnavailableError(
            "the basedpyright language server is not installed in this environment"
        )
    return await LspClient.start(root=root, command=command)


class LspPool:
    """One LspManager per workspace: lazily started, idly recycled.

    Keyed by :func:`workspace_key` (resolved and case-folded), so two
    spellings of one directory share one server and two directories
    never do. ``client_factory`` is the seam tests and future runners
    inject a fake or configured server through. Acquisitions serialize
    on one lock - a slow cold start must not build two servers for one
    workspace because two queries raced - and idle recycling removes a
    manager from the pool before its server finishes shutting down, so
    the next get never hands out a dying manager.
    """

    def __init__(
        self,
        *,
        client_factory: ClientFactory = default_client_factory,
        idle_timeout_s: float = IDLE_TIMEOUT_S,
    ) -> None:
        self._managers: dict[str, LspManager] = {}
        self._client_factory = client_factory
        self._idle_timeout_s = idle_timeout_s
        self._lock = asyncio.Lock()

    async def get(self, workspace: str | Path) -> LspManager:
        """The live manager for ``workspace``, starting one if needed."""
        root = Path(workspace).resolve()
        key = workspace_key(root)
        async with self._lock:
            manager = self._managers.get(key)
            if manager is not None and not manager.closed:
                return manager
            client = await self._client_factory(root)
            def _drop_idle() -> None:
                self._managers.pop(key, None)

            manager = LspManager(
                root,
                client,
                on_idle=_drop_idle,
                idle_timeout_s=self._idle_timeout_s,
            )
            self._managers[key] = manager
            return manager

    async def aclose_all(self) -> int:
        """Shut every manager down and empty the pool; returns the count."""
        async with self._lock:
            managers = list(self._managers.values())
            self._managers.clear()
        for manager in managers:
            await manager.aclose()
        return len(managers)

    def __len__(self) -> int:
        return len(self._managers)


_POOL = LspPool()
"""The process-wide default pool. One server per workspace is the
resource bound itself, so the registry is global like the file-edit
lock; code that needs isolation (tests) builds its own LspPool."""


async def get_manager(workspace: str | Path) -> LspManager:
    """The default pool's manager for ``workspace``."""
    return await _POOL.get(workspace)


async def aclose_all_pools() -> int:
    """Shut the default pool's servers down (server shutdown hook)."""
    return await _POOL.aclose_all()
