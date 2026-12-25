"""Unit tests for the LSP client against a scripted fake server.

The fake (tests/unit/_fake_lsp_server.py) is a real Python subprocess
speaking real framed JSON-RPC over real pipes - pre-programmed, offline,
deterministic. That buys the things an in-memory stub cannot: genuine
process lifecycles for the shutdown/kill/EOF contracts, genuine pipe
write failures when the server dies first, and genuine out-of-order
delivery for correlation. Each scenario exercises one facet; the real
basedpyright smoke test at the bottom is the only one that needs the
installed wheels, and it skips itself where they are absent.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import pytest

from alkaid.lsp.client import (
    LspClient,
    LspTimeoutError,
    LspUnavailableError,
    ServerExitedError,
    resolve_server_command,
)

FAKE_SERVER = Path(__file__).parent / "_fake_lsp_server.py"


def fake_command(scenario: str) -> list[str]:
    return [sys.executable, str(FAKE_SERVER), scenario]


async def start_fake(
    scenario: str, root: Path, **kwargs: object
) -> LspClient:
    return await LspClient.start(root=root, command=fake_command(scenario), **kwargs)


async def poll_stderr(client: LspClient, marker: str, budget_s: float = 5.0) -> None:
    """Wait until the drain task has absorbed the server's stderr marker."""
    deadline = time.monotonic() + budget_s
    while marker not in client.stderr_tail_text():
        if time.monotonic() > deadline:
            pytest.fail(f"stderr marker {marker!r} never arrived")
        await asyncio.sleep(0.02)


async def test_language_server_does_not_inherit_parent_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ALKAI_API_KEY", "parent-provider-key")
    monkeypatch.setenv("PATH", r"C:\Tools;C:\Windows")
    seen: dict[str, str] = {}

    async def stop_spawn(*_args: object, **kwargs: object):
        seen.update(kwargs["env"])  # type: ignore[arg-type]
        raise OSError("stop after inspecting the spawn environment")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", stop_spawn)
    with pytest.raises(LspUnavailableError):
        await LspClient.start(tmp_path, command=["fake-language-server"])
    assert "ALKAI_API_KEY" not in seen
    assert seen["PATH"] == r"C:\Tools;C:\Windows"


async def test_initialize_handshake(tmp_path: Path) -> None:
    client = await start_fake("handshake", tmp_path)
    try:
        assert client.capabilities == {"definitionProvider": True}
        assert client.server_info["name"] == "fake-lsp"
        received = await client.request("test/received")
    finally:
        await client.aclose()
    assert client.returncode is not None
    assert "initialize" in received
    assert "initialized" in received


async def test_server_requests_are_auto_answered(tmp_path: Path) -> None:
    client = await start_fake("handshake", tmp_path)
    try:
        received = await client.request("test/received")
    finally:
        await client.aclose()
    # The handshake completed only because the client replied to the two
    # server requests; the fake stashed the evidence in server_info.
    # configReply: one (empty) object per requested item; the unknown
    # method declined with -32601.
    init_result = client.server_info
    assert init_result["configReply"] == [{}]
    assert init_result["unknownReqCode"] == -32601
    assert "initialize" in received
    assert "initialized" in received


async def test_concurrent_requests_correlate_under_reversed_replies(
    tmp_path: Path,
) -> None:
    client = await start_fake("out-of-order", tmp_path)
    try:
        # The fake answers all five in reverse arrival order; each
        # caller must still see its own value.
        results = await asyncio.gather(
            *(
                client.request("test/echo", {"value": value})
                for value in range(5)
            )
        )
        assert results == [0, 1, 2, 3, 4]
    finally:
        await client.aclose()


async def test_notification_dispatch_both_routes(tmp_path: Path) -> None:
    fallback: list[dict] = []
    specific: list[dict] = []

    def on_any(params: dict) -> None:
        fallback.append(params)

    def on_diagnostics(params: dict) -> None:
        specific.append(params)

    # The fake pushes diagnostics right after initialized - inside
    # start() - so the constructor's fallback handler must catch it.
    client = await start_fake("handshake", tmp_path, on_notification=on_any)
    try:
        deadline = time.monotonic() + 5.0
        while not fallback and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert fallback, "the startup push never reached the fallback handler"
        assert fallback[0]["uri"] == "file:///fake/opened.py"
        assert fallback[0]["diagnostics"][0]["message"] == "unused variable"

        # A method-specific registration takes priority for later
        # pushes; ask the fake to push again and watch who gets it.
        client.add_notification_handler(
            "textDocument/publishDiagnostics", on_diagnostics
        )
        await client.request("test/push-diagnostics")
        deadline = time.monotonic() + 5.0
        while not specific and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert specific, "the on-demand push never reached the specific handler"
        assert specific[0]["uri"] == "file:///fake/on-demand.py"
        assert len(fallback) == 1
    finally:
        await client.aclose()


async def test_server_exit_fails_pending(tmp_path: Path) -> None:
    client = await start_fake("crash", tmp_path)
    try:
        with pytest.raises(ServerExitedError):
            await client.request("test/never-answered")
    finally:
        await client.aclose()
    assert client.returncode is not None


async def test_request_timeout_is_typed_and_per_call(tmp_path: Path) -> None:
    client = await start_fake("hang", tmp_path)
    try:
        started = time.monotonic()
        with pytest.raises(LspTimeoutError) as caught:
            await client.request("test/frozen", timeout_s=0.3)
        assert caught.value.method == "test/frozen"
        assert caught.value.timeout_s == 0.3
        assert time.monotonic() - started < 5.0
    finally:
        await client.aclose()


async def test_shutdown_sequence_reaps_process(tmp_path: Path) -> None:
    client = await start_fake("handshake", tmp_path)
    await client.aclose()
    assert client.returncode == 0
    # Idempotent: a second close is a no-op, not an error.
    await client.aclose()


async def test_kill_backstop_when_server_ignores_exit(tmp_path: Path) -> None:
    client = await start_fake("ignore-exit", tmp_path)
    started = time.monotonic()
    await client.aclose(grace_s=0.5)
    elapsed = time.monotonic() - started
    assert client.returncode is not None
    assert elapsed < 10.0


async def test_stdin_eof_makes_well_behaved_server_exit(tmp_path: Path) -> None:
    client = await start_fake("eof-exit", tmp_path)
    stdin = client.process.stdin
    assert stdin is not None
    stdin.close()
    try:
        returncode = await asyncio.wait_for(client.process.wait(), timeout=10.0)
    except TimeoutError:
        pytest.fail("server did not exit on stdin EOF")
        return
    assert returncode == 0
    await client.aclose()


async def test_stderr_is_drained_and_retained(tmp_path: Path) -> None:
    client = await start_fake("handshake", tmp_path)
    try:
        await poll_stderr(client, "fake-server-stderr-alive")
        assert "fake-server-stderr-alive" in client.stderr_tail_text()
    finally:
        await client.aclose()


async def test_unavailable_when_server_command_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("alkaid.lsp.client.resolve_server_command", lambda: None)
    with pytest.raises(LspUnavailableError):
        await LspClient.start(root=tmp_path)


@pytest.mark.skipif(
    resolve_server_command() is None,
    reason="basedpyright wheels not installed in this environment",
)
async def test_bundled_server_starts_and_stops_offline(tmp_path: Path) -> None:
    """The real wheel-launched server: handshake and clean shutdown.

    The launch is a direct exec of the wheel-bundled Node and server
    bundle - no PATH resolution, no network. If the wheels move or the
    bundle layout changes, this is the test that says so.
    """
    (tmp_path / "probe.py").write_text("x = 1\n", encoding="utf-8")
    client = await LspClient.start(root=tmp_path)
    try:
        name = client.server_info.get("name", "")
        assert "pyright" in name.lower()
        assert "definitionProvider" in client.capabilities
    finally:
        await client.aclose()
    assert client.returncode == 0
