"""The local-server guard: Host-header rebinding refusal and optional token."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from alkaid.config import get_settings
from alkaid.server.app import create_app


@pytest.fixture(autouse=True)
def _fresh_settings():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


async def _client(app):
    manager = app.router.lifespan_context(app)
    await manager.__aenter__()
    transport = httpx.ASGITransport(app=app)
    client = httpx.AsyncClient(transport=transport, base_url="http://testserver")
    return manager, client


async def test_rebound_host_header_is_refused(tmp_path: Path, workspace: Path):
    """A browser sent by attacker DNS carries the attacker's domain in
    Host even though the connection landed on loopback: refuse it."""
    app = create_app(db_path=tmp_path / "guard.db", workspace=str(workspace))
    manager, client = await _client(app)
    try:
        rebound = await client.get(
            "/api/threads", headers={"Host": "evil.example"}
        )
        assert rebound.status_code == 421
        # Loopback spellings and dotless names keep working.
        for host in ("127.0.0.1:8000", "localhost:8000", "[::1]:8000", "testserver"):
            ok = await client.get("/api/threads", headers={"Host": host})
            assert ok.status_code == 200, host
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_configured_extra_host_is_accepted(
    tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("ALKAI_ALLOWED_HOSTS", "mypc.lan")
    get_settings.cache_clear()
    app = create_app(db_path=tmp_path / "guard.db", workspace=str(workspace))
    manager, client = await _client(app)
    try:
        ok = await client.get("/api/threads", headers={"Host": "mypc.lan"})
        assert ok.status_code == 200
        refused = await client.get("/api/threads", headers={"Host": "other.lan"})
        assert refused.status_code == 421
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)
        get_settings.cache_clear()


async def test_server_token_gates_the_api(
    tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("ALKAI_SERVER_TOKEN", "s3cret-token")
    get_settings.cache_clear()
    app = create_app(db_path=tmp_path / "guard.db", workspace=str(workspace))
    manager, client = await _client(app)
    try:
        anonymous = await client.get("/api/threads")
        assert anonymous.status_code == 401
        wrong = await client.get(
            "/api/threads", headers={"X-Alkaid-Token": "nope"}
        )
        assert wrong.status_code == 401
        by_header = await client.get(
            "/api/threads", headers={"X-Alkaid-Token": "s3cret-token"}
        )
        assert by_header.status_code == 200
        by_bearer = await client.get(
            "/api/threads", headers={"Authorization": "Bearer s3cret-token"}
        )
        assert by_bearer.status_code == 200
        client.cookies.set("alkaid_token", "s3cret-token")
        by_cookie = await client.get("/api/threads")
        assert by_cookie.status_code == 200
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)
        get_settings.cache_clear()


async def test_server_token_gates_every_path(
    tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch
):
    """A token an HTML page hands to anyone who asks is worth nothing:
    every path answers 401 without it, and no response sets the cookie on
    its own."""
    monkeypatch.setenv("ALKAI_SERVER_TOKEN", "s3cret-token")
    get_settings.cache_clear()
    app = create_app(db_path=tmp_path / "guard.db", workspace=str(workspace))
    manager, client = await _client(app)
    try:
        for path in ("/", "/docs", "/api/threads"):
            answer = await client.get(path)
            assert answer.status_code == 401, path
            assert "alkaid_token" not in answer.headers.get("set-cookie", "")
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)
        get_settings.cache_clear()


async def test_query_token_hands_the_browser_its_cookie_once(
    tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch
):
    """A browser cannot set a header on the page it opens, so the entry URL
    carries the token once: the answer redirects to the clean URL with the
    cookie set, and that cookie then rides every later request."""
    monkeypatch.setenv("ALKAI_SERVER_TOKEN", "s3cret-token")
    get_settings.cache_clear()
    app = create_app(db_path=tmp_path / "guard.db", workspace=str(workspace))
    manager, client = await _client(app)
    try:
        opened = await client.get("/?token=s3cret-token", follow_redirects=False)
        assert opened.status_code == 303
        assert "token=" not in opened.headers["location"]
        assert "alkaid_token=s3cret-token" in opened.headers.get("set-cookie", "")
        assert (await client.get("/api/threads")).status_code == 200
        client.cookies.clear()
        wrong = await client.get("/?token=nope", follow_redirects=False)
        assert wrong.status_code == 401
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)
        get_settings.cache_clear()


async def test_non_ascii_token_is_refused_not_crashed(
    tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch
):
    """A header can carry any latin-1 byte; comparing text would raise
    instead of answering 401."""
    monkeypatch.setenv("ALKAI_SERVER_TOKEN", "s3cret-token")
    get_settings.cache_clear()
    app = create_app(db_path=tmp_path / "guard.db", workspace=str(workspace))
    manager, client = await _client(app)
    try:
        answer = await client.get(
            "/api/threads", headers=[(b"x-alkaid-token", b"caf\xe9")]
        )
        assert answer.status_code == 401
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)
        get_settings.cache_clear()
