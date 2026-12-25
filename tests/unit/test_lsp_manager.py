"""Unit tests for the workspace manager and pool.

The manager's logic is driven against an in-process fake client that
records every notification and replays canned request results - no
server process needed, because what is under test here is the
reconciliation arithmetic: which files get opened, which get replaced,
which get nothing, and what a diagnostics wait claims to know. The pool
tests use the same fake through the client_factory seam that production
code uses, so laziness, keying, recycling, and shutdown all run against
the real pool logic.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import pytest

from alkaid.lsp import manager as manager_module
from alkaid.lsp.client import ServerExitedError
from alkaid.lsp.manager import (
    LspManager,
    LspPool,
    path_to_uri,
    uri_to_path,
    workspace_key,
)


class FakeLspClient:
    """The client surface the manager consumes, canned and recorded."""

    def __init__(self, capabilities: dict | None = None) -> None:
        self.capabilities = capabilities or {}
        self.notifications: list[tuple[str, dict | None]] = []
        self.requests: list[tuple[str, object]] = []
        self.request_results: dict[str, object] = {}
        self.handlers: dict[str, object] = {}
        self.closed = False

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

    async def aclose(self) -> None:
        self.closed = True

    def push_diagnostics(self, uri: str, diagnostics: list[dict]) -> None:
        callback = self.handlers.get("textDocument/publishDiagnostics")
        assert callback is not None
        callback({"uri": uri, "diagnostics": diagnostics})


def notifications_of(client: FakeLspClient, method: str) -> list[tuple[str, object]]:
    return [n for n in client.notifications if n[0] == method]


def did_open(client: FakeLspClient) -> list[object]:
    return [params for _m, params in notifications_of(client, "textDocument/didOpen")]


def did_change(client: FakeLspClient) -> list[object]:
    return [params for _m, params in notifications_of(client, "textDocument/didChange")]


# -- document synchronization ----------------------------------------------


async def test_sync_opens_once_sends_nothing_when_unchanged(tmp_path: Path) -> None:
    client = FakeLspClient()
    manager = LspManager(tmp_path, client)
    target = tmp_path / "probe.py"
    target.write_text("x = 1\n", encoding="utf-8", newline="\n")

    uri = await manager.ensure_sync(target)
    assert uri == path_to_uri(target)
    opens = did_open(client)
    assert len(opens) == 1
    assert opens[0]["textDocument"]["text"] == "x = 1\n"
    assert opens[0]["textDocument"]["languageId"] == "python"

    # Unchanged bytes: no second didOpen, no didChange, nothing.
    await manager.ensure_sync(target)
    assert len(did_open(client)) == 1
    assert did_change(client) == []
    await manager.aclose()


async def test_sync_replaces_changed_file_with_incremented_version(
    tmp_path: Path,
) -> None:
    client = FakeLspClient()
    manager = LspManager(tmp_path, client)
    target = tmp_path / "probe.py"
    target.write_text("x = 1\n", encoding="utf-8", newline="\n")
    await manager.ensure_sync(target)

    target.write_text("x = 2\n", encoding="utf-8", newline="\n")
    await manager.ensure_sync(target)
    changes = did_change(client)
    assert len(changes) == 1
    assert changes[0]["textDocument"]["version"] == 2
    # Full replacement: one content change carrying the whole new text.
    assert changes[0]["contentChanges"] == [{"text": "x = 2\n"}]
    await manager.aclose()


async def test_sync_rereads_disk_before_deciding(tmp_path: Path) -> None:
    """The comparison is against the disk now, not the last disk seen."""
    client = FakeLspClient()
    manager = LspManager(tmp_path, client)
    target = tmp_path / "probe.py"
    target.write_text("a = 1\n", encoding="utf-8", newline="\n")
    await manager.ensure_sync(target)
    target.write_text("a = 2\n", encoding="utf-8", newline="\n")
    await manager.ensure_sync(target)
    target.write_text("a = 2\n", encoding="utf-8", newline="\n")  # no further change
    await manager.ensure_sync(target)
    assert len(did_change(client)) == 1
    await manager.aclose()


async def test_missing_file_raises_os_error(tmp_path: Path) -> None:
    client = FakeLspClient()
    manager = LspManager(tmp_path, client)
    with pytest.raises(OSError):
        await manager.ensure_sync(tmp_path / "absent.py")


async def test_sync_document_reports_the_action_and_the_synced_text(
    tmp_path: Path,
) -> None:
    """The rename reconciliation depends on the three-way distinction:
    a first sync is a didOpen, a disk that moved under the server is a
    didChange, an already-matching file is nothing - and the text the
    server was last told is readable back for a final disk comparison."""
    client = FakeLspClient()
    manager = LspManager(tmp_path, client)
    target = tmp_path / "probe.py"
    target.write_text("x = 1\n", encoding="utf-8", newline="\n")
    assert manager.synced_text(target) is None

    _uri, action = await manager.sync_document(target)
    assert action == LspManager.SYNC_DID_OPEN
    assert manager.synced_text(target) == "x = 1\n"

    _uri, action = await manager.sync_document(target)
    assert action == LspManager.SYNC_NONE

    target.write_text("x = 2\n", encoding="utf-8", newline="\n")
    _uri, action = await manager.sync_document(target)
    assert action == LspManager.SYNC_DID_CHANGE
    assert manager.synced_text(target) == "x = 2\n"
    await manager.aclose()
    await manager.aclose()


# -- diagnostics -----------------------------------------------------------


async def test_diagnostics_wait_fresh_after_push(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The quiesce window is shrunk under the wait budget: freshness here
    # requires the window to have settled, not merely a push to exist.
    monkeypatch.setattr(manager_module, "DIAGNOSTICS_QUIESCE_S", 0.02)
    client = FakeLspClient()
    manager = LspManager(tmp_path, client)
    target = tmp_path / "probe.py"
    target.write_text("x = 's'\n", encoding="utf-8", newline="\n")
    uri = await manager.ensure_sync(target)

    client.push_diagnostics(uri, [{"severity": 1, "message": "boom"}])
    diagnostics, fresh = await manager.wait_diagnostics(uri, timeout_s=0.1)
    assert fresh is True
    assert diagnostics == [{"severity": 1, "message": "boom"}]
    assert manager.diagnostics(uri) == [{"severity": 1, "message": "boom"}]
    await manager.aclose()


async def test_diagnostics_budget_exhausted_before_quiesce_is_not_fresh(
    tmp_path: Path,
) -> None:
    """A wait whose budget runs out inside the quiesce window answers
    with the cache and flags it not fresh: the newest push may still be
    an acknowledgment that the real analysis is about to supersede."""
    client = FakeLspClient()
    manager = LspManager(tmp_path, client)
    target = tmp_path / "probe.py"
    target.write_text("x = 's'\n", encoding="utf-8", newline="\n")
    uri = await manager.ensure_sync(target)

    client.push_diagnostics(uri, [{"severity": 1, "message": "first"}])
    started = time.monotonic()
    diagnostics, fresh = await manager.wait_diagnostics(uri, timeout_s=0.1)
    assert fresh is False
    assert diagnostics == [{"severity": 1, "message": "first"}]
    assert 0.05 < time.monotonic() - started < 5.0
    await manager.aclose()


async def test_diagnostics_stale_until_push_after_resync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(manager_module, "DIAGNOSTICS_QUIESCE_S", 0.02)
    client = FakeLspClient()
    manager = LspManager(tmp_path, client)
    target = tmp_path / "probe.py"
    target.write_text("x = 1\n", encoding="utf-8", newline="\n")
    uri = await manager.ensure_sync(target)
    client.push_diagnostics(uri, [{"severity": 1, "message": "old"}])
    _diagnostics, fresh = await manager.wait_diagnostics(uri, timeout_s=0.1)
    assert fresh is True

    # New content on disk: the push clock resets. The window expires
    # with nothing newer, so the cache answers, flagged not fresh.
    target.write_text("x = 'two'\n", encoding="utf-8", newline="\n")
    await manager.ensure_sync(target)
    started = time.monotonic()
    diagnostics, fresh = await manager.wait_diagnostics(uri, timeout_s=0.15)
    assert fresh is False
    assert diagnostics == [{"severity": 1, "message": "old"}]
    assert 0.1 < time.monotonic() - started < 5.0

    # The push lands: fresh again, with the new list.
    client.push_diagnostics(uri, [{"severity": 2, "message": "new"}])
    diagnostics, fresh = await manager.wait_diagnostics(uri, timeout_s=0.1)
    assert fresh is True
    assert diagnostics == [{"severity": 2, "message": "new"}]
    await manager.aclose()


async def test_diagnostics_push_lands_despite_server_uri_respelling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server that re-encodes the uri it was told (drive colon
    percent-encoded, drive letter case-folded) still lands its push on
    the waiting document: pushes are canonicalized back to the one
    spelling didOpen used."""
    monkeypatch.setattr(manager_module, "DIAGNOSTICS_QUIESCE_S", 0.02)
    client = FakeLspClient()
    manager = LspManager(tmp_path, client)
    target = tmp_path / "probe.py"
    target.write_text("x = 's'\n", encoding="utf-8", newline="\n")
    uri = await manager.ensure_sync(target)

    prefix = "file:///"
    drive, rest = uri[len(prefix) :].split(":", 1)
    respelled = prefix + drive.lower() + "%3A" + rest
    assert respelled != uri
    client.push_diagnostics(respelled, [{"severity": 1, "message": "boom"}])
    diagnostics, fresh = await manager.wait_diagnostics(uri, timeout_s=0.1)
    assert fresh is True
    assert diagnostics == [{"severity": 1, "message": "boom"}]
    await manager.aclose()


async def test_diagnostics_quiesce_keeps_the_newest_superseding_push(
    tmp_path: Path,
) -> None:
    """An acknowledgment push followed by the real analysis answer must
    not be read at the acknowledgment: the wait holds out the quiet
    window and answers with the newest list."""
    client = FakeLspClient()
    manager = LspManager(tmp_path, client)
    target = tmp_path / "probe.py"
    target.write_text("x = 's'\n", encoding="utf-8", newline="\n")
    uri = await manager.ensure_sync(target)

    async def late_push() -> None:
        await asyncio.sleep(0.2)
        client.push_diagnostics(uri, [{"severity": 1, "message": "real"}])

    pusher = asyncio.create_task(late_push())
    try:
        client.push_diagnostics(uri, [])
        diagnostics, fresh = await manager.wait_diagnostics(uri, timeout_s=5.0)
        assert fresh is True
        assert diagnostics == [{"severity": 1, "message": "real"}]
    finally:
        await pusher
        await manager.aclose()


async def test_diagnostics_pull_used_when_advertised(tmp_path: Path) -> None:
    client = FakeLspClient(capabilities={"diagnosticProvider": {}})
    client.request_results["textDocument/documentDiagnostic"] = {
        "kind": "full",
        "items": [{"severity": 1, "message": "pulled"}],
    }
    manager = LspManager(tmp_path, client)
    target = tmp_path / "probe.py"
    target.write_text("x = 1\n", encoding="utf-8", newline="\n")
    uri = await manager.ensure_sync(target)

    diagnostics, fresh = await manager.wait_diagnostics(uri)
    assert fresh is True
    assert diagnostics == [{"severity": 1, "message": "pulled"}]
    assert client.requests[-1][0] == "textDocument/documentDiagnostic"
    await manager.aclose()


async def test_wait_unknown_uri_answers_cached_without_waiting(tmp_path: Path) -> None:
    client = FakeLspClient()
    manager = LspManager(tmp_path, client)
    pushed_uri = path_to_uri(tmp_path / "never-synced.py")
    client.push_diagnostics(pushed_uri, [{"severity": 2, "message": "project"}])
    diagnostics, fresh = await manager.wait_diagnostics(pushed_uri, timeout_s=0.1)
    assert fresh is False
    assert diagnostics == [{"severity": 2, "message": "project"}]
    await manager.aclose()


async def test_request_passthrough_records_on_client(tmp_path: Path) -> None:
    client = FakeLspClient()
    client.request_results["textDocument/definition"] = [{"uri": "file:///x.py"}]
    manager = LspManager(tmp_path, client)
    result = await manager.request("textDocument/definition", {"position": {}})
    assert result == [{"uri": "file:///x.py"}]
    assert client.requests == [("textDocument/definition", {"position": {}})]
    await manager.aclose()


# -- the pool --------------------------------------------------------------


class CountingFactory:
    """client_factory seam: counts starts, hands out fake clients."""

    def __init__(self) -> None:
        self.clients: list[FakeLspClient] = []
        self.roots: list[Path] = []

    async def __call__(self, root: Path) -> FakeLspClient:
        self.roots.append(root)
        client = FakeLspClient()
        self.clients.append(client)
        return client


async def test_pool_returns_same_manager_per_workspace(tmp_path: Path) -> None:
    factory = CountingFactory()
    pool = LspPool(client_factory=factory)
    first = await pool.get(tmp_path)
    second = await pool.get(tmp_path)
    assert first is second
    assert len(factory.clients) == 1
    await pool.aclose_all()


@pytest.mark.skipif(sys.platform != "win32", reason="case folding is a Windows path rule")
async def test_pool_folds_case_of_one_workspace(tmp_path: Path) -> None:
    factory = CountingFactory()
    pool = LspPool(client_factory=factory)
    first = await pool.get(tmp_path)
    variant = str(tmp_path).swapcase()
    second = await pool.get(variant)
    assert first is second
    assert len(factory.clients) == 1
    assert workspace_key(tmp_path) == workspace_key(variant)
    await pool.aclose_all()


async def test_pool_separates_distinct_workspaces(tmp_path: Path) -> None:
    other = tmp_path / "other-ws"
    other.mkdir()
    factory = CountingFactory()
    pool = LspPool(client_factory=factory)
    one = await pool.get(tmp_path)
    two = await pool.get(other)
    assert one is not two
    assert len(pool) == 2
    await pool.aclose_all()
    assert len(pool) == 0
    assert all(client.closed for client in factory.clients)


async def test_pool_recycles_idle_manager(tmp_path: Path) -> None:
    factory = CountingFactory()
    pool = LspPool(client_factory=factory, idle_timeout_s=0.1)
    first = await pool.get(tmp_path)
    # Quiet past the timeout: the manager evicts itself from the pool and
    # its close task then shuts the client down - eviction is observed
    # first, the closed flag a beat later.
    deadline = time.monotonic() + 5.0
    while (len(pool) > 0 or not factory.clients[0].closed) and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    assert len(pool) == 0
    assert factory.clients[0].closed
    assert first.closed

    # The next request builds a fresh manager and a fresh server.
    second = await pool.get(tmp_path)
    assert second is not first
    assert len(factory.clients) == 2
    await pool.aclose_all()


async def test_pool_activity_defers_recycle(tmp_path: Path) -> None:
    factory = CountingFactory()
    pool = LspPool(client_factory=factory, idle_timeout_s=0.3)
    manager = await pool.get(tmp_path)
    for _ in range(8):
        await asyncio.sleep(0.1)
        # Public passthrough refreshes the idle clock each round, so the
        # manager outlives several idle windows while it is being used.
        await manager.request("noop")
    assert len(pool) == 1
    await pool.aclose_all()


async def test_pool_rebuilds_after_two_consecutive_timeout(tmp_path: Path) -> None:
    """A hung server does not hang every later query on the same
    workspace: two consecutive request timeouts evict the manager from
    its pool (a success in between resets the count), and the next
    acquisition builds a fresh client and answers through it."""
    from alkaid.lsp.client import LspTimeoutError

    class FlakyFactory:
        """First client always times out; every later one answers."""

        def __init__(self) -> None:
            self.clients: list[FakeLspClient] = []

        async def __call__(self, root: Path) -> FakeLspClient:
            client = FakeLspClient()
            if not self.clients:
                client.request_results["textDocument/definition"] = LspTimeoutError(
                    "textDocument/definition", 0.01
                )
            else:
                client.request_results["textDocument/definition"] = [{"uri": "file:///x"}]
            self.clients.append(client)
            return client

    factory = FlakyFactory()
    pool = LspPool(client_factory=factory)
    hung = await pool.get(tmp_path)
    for _ in range(2):
        with pytest.raises(LspTimeoutError):
            await hung.request("textDocument/definition")
    deadline = time.monotonic() + 5.0
    while (len(pool) > 0 or not hung.closed) and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    assert hung.closed
    assert len(pool) == 0

    # The third query rides a brand-new client and succeeds.
    fresh = await pool.get(tmp_path)
    assert fresh is not hung
    assert len(factory.clients) == 2
    assert await fresh.request("textDocument/definition") == [{"uri": "file:///x"}]
    await pool.aclose_all()


async def test_single_timeout_keeps_the_manager(tmp_path: Path) -> None:
    """One timeout is the server thinking, not a corpse: the manager
    stays pooled and the next request still uses it."""
    from alkaid.lsp.client import LspTimeoutError

    client = FakeLspClient()

    async def factory(root: Path) -> FakeLspClient:
        return client

    pool = LspPool(client_factory=factory)
    manager = await pool.get(tmp_path)
    client.request_results["textDocument/definition"] = LspTimeoutError(
        "textDocument/definition", 0.01
    )
    with pytest.raises(LspTimeoutError):
        await manager.request("textDocument/definition")
    await asyncio.sleep(0.05)
    assert len(pool) == 1
    assert not manager.closed
    client.request_results["textDocument/definition"] = [{"uri": "file:///x"}]
    assert await manager.request("textDocument/definition") == [{"uri": "file:///x"}]
    await pool.aclose_all()


async def test_default_pool_module_functions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """get_manager/aclose_all_pools drive the module-level default pool."""
    async def fake_factory(root: Path) -> FakeLspClient:
        return FakeLspClient()

    monkeypatch.setattr(manager_module._POOL, "_client_factory", fake_factory)
    manager = await manager_module.get_manager(tmp_path)
    assert manager is await manager_module.get_manager(tmp_path)
    closed = await manager_module.aclose_all_pools()
    assert closed == 1
    assert manager.closed


# -- URI helpers -----------------------------------------------------------


def test_uri_path_roundtrip(tmp_path: Path) -> None:
    target = tmp_path / "模块.py"
    uri = path_to_uri(target)
    assert uri.startswith("file:///")
    assert uri_to_path(uri) == target.resolve()


def test_uri_to_path_rejects_non_file() -> None:
    with pytest.raises(ValueError):
        uri_to_path("https://example.com/x.py")


async def test_exited_server_is_evicted_and_rebuilt_immediately(tmp_path: Path) -> None:
    factory = CountingFactory()
    pool = LspPool(client_factory=factory)
    first = await pool.get(tmp_path)
    factory.clients[0].request_results["textDocument/definition"] = ServerExitedError("gone")
    with pytest.raises(ServerExitedError):
        await first.request("textDocument/definition")

    deadline = time.monotonic() + 5.0
    while (len(pool) > 0 or not first.closed) and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    assert len(pool) == 0
    assert first.closed

    second = await pool.get(tmp_path)
    assert second is not first
    assert len(factory.clients) == 2
    await pool.aclose_all()
