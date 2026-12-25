"""Unit tests for the web tools: degradation, the SSRF line, extraction,
caps, the content-type filter, the TTL cache, timeouts, and the search
envelope.

The transport and the DNS resolver are stubbed for every test that
would otherwise touch the network: only the private-target cases use the
real resolver, because numeric literals and "localhost" resolve offline.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import time
from typing import NamedTuple

import httpx
import pytest

from alkaid.permissions.policy import WEB_TOOL_NAMES
from alkaid.tools import web
from alkaid.tools.web import (
    WEB_FETCH_TOOL_NAME,
    WEB_SEARCH_TOOL_NAME,
    make_web_tools,
)

PUBLIC_IP = "93.184.216.34"
"""One stable public address (example.com's historical home)."""


class _StubResponse(NamedTuple):
    status_code: int
    headers: dict[str, str]
    body: bytes


class _StubTransport:
    """A counting transport that replays one scripted response per call."""

    def __init__(self, *responses: _StubResponse) -> None:
        self.responses = list(responses)
        self.calls: list[str] = []
        self.pins: list[str] = []

    async def __call__(self, url: str, pinned_ip: str) -> _StubResponse:
        self.calls.append(url)
        self.pins.append(pinned_ip)
        if not self.responses:
            raise AssertionError(f"unexpected extra request to {url}")
        return self.responses.pop(0)


class _SlowTransport:
    """A transport that never answers, for the timeout path."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def __call__(self, url: str, pinned_ip: str) -> _StubResponse:
        self.calls.append(url)
        await asyncio.sleep(30)
        raise AssertionError("the wait_for must cut this short")


def _stub_resolver(monkeypatch: pytest.MonkeyPatch, *addresses: str) -> None:
    """Answer example.com from fixed addresses, everything else for real.

    Numeric hosts (the private redirect targets) resolve offline through
    the real resolver, so no test here needs the network - only the
    public example.com name, whose answer the stub pins."""
    real = web._resolve_addresses

    def fake(host: str) -> list[str]:
        if host == "example.com":
            return list(addresses)
        return real(host)

    monkeypatch.setattr(web, "_resolve_addresses", fake)


def _tools(transport) -> dict:
    return {tool.name: tool for tool in make_web_tools(None, transport=transport)}


def _html_response(body: str, status: int = 200, content_type: str = "text/html") -> _StubResponse:
    return _StubResponse(status, {"content-type": content_type}, body.encode("utf-8"))


async def test_search_without_key_degrades_structurally():
    search, _fetch = make_web_tools(None)
    payload = json.loads(await search.coroutine(query="python tutorial"))
    assert payload["error"]["code"] == "WEB_UNAVAILABLE"
    assert "BOCHA_API_KEY" in payload["error"]["message"]
    # The same holds for a whitespace key, not just a missing one.
    search_blank, _ = make_web_tools("   ")
    payload = json.loads(await search_blank.coroutine(query="python tutorial"))
    assert payload["error"]["code"] == "WEB_UNAVAILABLE"


async def test_search_normalizes_bocha_payload(monkeypatch: pytest.MonkeyPatch):
    """The backend's wire shape is confined to the adapter: a canned
    data.webPages.value list comes back as url/title/snippet results,
    items without a url drop out, and drift-missing fields degrade to
    empty strings instead of failing the call."""
    canned = {
        "code": 200,
        "log_id": "ux_1",
        "data": {
            "webPages": {
                "value": [
                    {
                        "id": "a",
                        "name": "Python Tutorial",
                        "url": "https://docs.python.org/3/tutorial/index.html",
                        "snippet": "The official tutorial",
                        "siteName": "Python.org",
                        "datePublished": "2024-05-01",
                    },
                    {"name": "No URL Entry", "snippet": "dropped"},
                    {
                        "name": "Async Fibonacci",
                        "url": "https://example.com/fib",
                        "summary": "summary fallback fills a missing snippet",
                    },
                ]
            }
        },
    }

    async def fake_search(api_key: str, query: str, count: int) -> dict:
        results = web._bocha_results(canned, count)
        return {"query": query, "count": len(results), "results": results}

    monkeypatch.setattr(web, "_search_web", fake_search)
    search, _fetch = make_web_tools("dummy-not-a-real-key")
    payload = json.loads(await search.coroutine(query="python tutorial", count=5))
    assert payload["query"] == "python tutorial"
    urls = [item["url"] for item in payload["results"]]
    assert urls == [
        "https://docs.python.org/3/tutorial/index.html",
        "https://example.com/fib",
    ]
    first = payload["results"][0]
    assert first["title"] == "Python Tutorial"
    assert first["snippet"] == "The official tutorial"
    assert first["site_name"] == "Python.org"
    assert first["published"] == "2024-05-01"
    second = payload["results"][1]
    assert second["snippet"] == "summary fallback fills a missing snippet"
    assert second["published"] is None
    # The envelope reports how many results survived, not how many came.
    assert payload["count"] == 2


def test_bocha_error_detail_tolerates_non_object_json():
    """A backend error body that is valid JSON but not an object (a list,
    a string, a bare literal, or an empty body) contributes no detail
    instead of raising AttributeError past the error formatter."""
    for content in (b"[1, 2]", b'"refused"', b"null", b""):
        response = httpx.Response(
            403, content=content, headers={"content-type": "application/json"}
        )
        assert web._bocha_error_detail(response) == ""
    refused = httpx.Response(403, json={"message": "quota exceeded"})
    assert web._bocha_error_detail(refused) == ": quota exceeded"


async def test_search_backend_error_maps_to_structured_envelope(
    monkeypatch: pytest.MonkeyPatch,
):
    """A backend refusal - the shape the one live probe answered with:
    HTTP 403 and a message field - becomes a bounded SEARCH_BACKEND_ERROR
    envelope; the failure is reported, never raised past the tool."""

    async def refusing_search(api_key: str, query: str, count: int) -> dict:
        raise web._WebError(
            "SEARCH_BACKEND_ERROR",
            "search backend returned HTTP 403: You do not have enough money "
            "or package quota",
        )

    monkeypatch.setattr(web, "_search_web", refusing_search)
    search, _ = make_web_tools("dummy-not-a-real-key")
    payload = json.loads(await search.coroutine(query="quota probe"))
    assert payload["error"]["code"] == "SEARCH_BACKEND_ERROR"
    assert "403" in payload["error"]["message"]


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://127.0.0.1:8080/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://192.168.1.1/router",
        "http://10.0.0.5/",
        "http://[::1]/",
        "http://localhost/",
        "http://LOCALHOST:8000/",
        "http://192.168.1.1@127.0.0.1/",
        "http://100.100.1.1/",
        "file:///etc/passwd",
        "ftp://example.com/file",
        "not a url",
    ],
)
async def test_fetch_rejects_private_targets(url: str):
    """Every private, loopback, link-local, carrier-grade-NAT, or
    non-http spelling is refused before any request leaves the process."""
    fetch_transport = _StubTransport()  # nothing may be requested at all
    try:
        await web._fetch_page(url, fetch_transport)
        raised = None
    except web._WebError as e:
        raised = e
    assert raised is not None
    assert raised.code in ("PRIVATE_ADDRESS_DENIED", "INVALID_URL")
    assert fetch_transport.calls == []


def test_cgnat_space_is_refused_by_name():
    """100.64.0.0/10 (RFC 6598 carrier-grade NAT) is reachable inside
    overlay networks like Tailscale, yet the ipaddress predicates flag it
    as neither private nor reserved - so the SSRF line refuses the range
    explicitly, boundaries included."""
    for raw in ("100.64.0.1", "100.100.100.100", "100.127.255.255"):
        assert web._is_public_address(ipaddress.ip_address(raw)) is False
    for raw in ("100.63.255.255", "100.128.0.1", "93.184.216.34"):
        assert web._is_public_address(ipaddress.ip_address(raw)) is True


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/\x01",
        "http://example.com/a\x1fb",
        "http://example.com/\x7f",
        "http://example.com/line\nbreak",
    ],
)
async def test_fetch_rejects_control_characters(url: str):
    """Control characters beyond NUL - every C0 code and DEL - are
    refused up front: httpx would otherwise reject them mid-request with
    its own InvalidURL, whose MRO skips the HTTPError family the fetch
    loop already maps, and the bare exception would pierce the envelope."""
    fetch_transport = _StubTransport()
    try:
        await web._fetch_page(url, fetch_transport)
        raised = None
    except web._WebError as e:
        raised = e
    assert raised is not None
    assert raised.code == "INVALID_URL"
    assert "control characters" in raised.message
    assert fetch_transport.calls == []


async def test_fetch_redirect_chain_revalidated(monkeypatch: pytest.MonkeyPatch):
    """A public page that redirects into a private network is refused at
    the hop, after exactly one request was sent."""
    _stub_resolver(monkeypatch, PUBLIC_IP)
    transport = _StubTransport(
        _StubResponse(302, {"location": "http://192.168.0.10/inner"}, b"")
    )
    payload = json.loads(
        await _tools(transport)["web_fetch"].coroutine(url="https://example.com/step1")
    )
    assert payload["error"]["code"] == "PRIVATE_ADDRESS_DENIED"
    assert transport.calls == ["https://example.com/step1"]


async def test_fetch_follows_redirects_to_a_public_target(monkeypatch: pytest.MonkeyPatch):
    _stub_resolver(monkeypatch, PUBLIC_IP)
    transport = _StubTransport(
        _StubResponse(301, {"location": "/final"}, b""),
        _html_response("<html><head><title>Moved</title></head><body><p>landed</p></body></html>"),
    )
    payload = json.loads(
        await _tools(transport)["web_fetch"].ainvoke({"url": "https://example.com/step1"})
    )
    assert payload["url"] == "https://example.com/final"
    assert payload["status"] == 200
    assert payload["title"] == "Moved"
    assert payload["text"] == "landed"
    assert payload["truncated"] is False


async def test_extract_text_drops_scripts_and_styles():
    html = (
        "<html><head><title>T &amp; C</title>"
        "<style>body { color: red }</style>"
        "<script>alert(1)</script></head>"
        "<body><p>First &lt;paragraph&gt;</p>"
        "<noscript>enable js</noscript>"
        "<a href='/x'>read more</a>"
        "<div>Second paragraph</div></body></html>"
    )
    title, text, title_cut = web._extract_text(html)
    assert title_cut is False
    assert title == "T & C"
    assert "alert(1)" not in text
    assert "color: red" not in text
    assert "enable js" not in text
    assert "First <paragraph>" in text  # entities decoded
    assert "Second paragraph" in text
    assert "read more" in text  # link text survives
    assert text.splitlines() == ["First <paragraph>", "read more", "Second paragraph"]


async def test_fetch_title_budget_caps_unclosed_title(monkeypatch: pytest.MonkeyPatch):
    """An attack page whose <title> never closes cannot pour megabytes
    into the envelope: collection stops at the title budget, the field
    is sliced to it, and the cut is disclosed through the truncated
    flag. A stray second <title> and the first block-level tag each end
    an open title, spilling what follows into body text."""
    _stub_resolver(monkeypatch, PUBLIC_IP)
    attack = "<html><head><title>" + "a" * 300_000
    transport = _StubTransport(_html_response(attack))
    payload = json.loads(
        await _tools(transport)["web_fetch"].coroutine(url="https://example.com/title-bomb")
    )
    assert payload["title"] == "a" * web.MAX_TITLE_CHARS
    assert len(payload["title"]) == web.MAX_TITLE_CHARS
    assert payload["truncated"] is True
    assert payload["chars"] == 0  # nothing but the title ever existed

    # A stray second <title> ends the open one; the spill is body text.
    spill = "<html><head><title>Real<title>spill<p>body</p></body></html>"
    transport_two = _StubTransport(_html_response(spill))
    payload_two = json.loads(
        await _tools(transport_two)["web_fetch"].coroutine(url="https://example.com/stray")
    )
    assert payload_two["title"] == "Real"
    assert payload_two["text"] == "spill\nbody"
    assert payload_two["truncated"] is False

    # The first block-level tag ends an open title the same way.
    blocked = "<html><head><title>Real<div>body text"
    transport_three = _StubTransport(_html_response(blocked))
    payload_three = json.loads(
        await _tools(transport_three)["web_fetch"].coroutine(url="https://example.com/blocked")
    )
    assert payload_three["title"] == "Real"
    assert payload_three["text"] == "body text"


async def test_fetch_caps_download_and_text(monkeypatch: pytest.MonkeyPatch):
    """A body past the 2 MB download cap is cut and disclosed; whatever
    survives is capped again at the 40k character envelope limit."""
    _stub_resolver(monkeypatch, PUBLIC_IP)
    huge = "x" * (web.MAX_DOWNLOAD_BYTES + 1024)
    transport = _StubTransport(_StubResponse(200, {"content-type": "text/plain"}, huge.encode()))
    payload = json.loads(
        await _tools(transport)["web_fetch"].coroutine(url="https://example.com/big")
    )
    assert payload["truncated"] is True
    assert payload["chars"] == web.MAX_TEXT_CHARS
    assert len(payload["text"]) == web.MAX_TEXT_CHARS

    # A body under the download cap whose text exceeds the envelope cap
    # is truncated at the text limit alone.
    transport_two = _StubTransport(
        _StubResponse(200, {"content-type": "text/plain"}, ("y" * 50_000).encode())
    )
    payload_two = json.loads(
        await _tools(transport_two)["web_fetch"].coroutine(url="https://example.com/long")
    )
    assert payload_two["truncated"] is True
    assert payload_two["chars"] == web.MAX_TEXT_CHARS


async def test_fetch_content_type_filter(monkeypatch: pytest.MonkeyPatch):
    _stub_resolver(monkeypatch, PUBLIC_IP)
    denied = _StubTransport(_StubResponse(200, {"content-type": "image/png"}, b"\x89PNG"))
    payload = json.loads(
        await _tools(denied)["web_fetch"].coroutine(url="https://example.com/logo")
    )
    assert payload["error"]["code"] == "UNSUPPORTED_CONTENT_TYPE"
    assert denied.calls == ["https://example.com/logo"]

    for allowed_type, body in (
        ("text/plain", "plain body"),
        ("application/json", '{"key": "value"}'),
        ("application/xhtml+xml; charset=utf-8", "<html><body><p>x</p></body></html>"),
        ("application/atom+xml", "<feed><title>t</title></feed>"),
    ):
        transport = _StubTransport(
            _StubResponse(200, {"content-type": allowed_type}, body.encode())
        )
        payload = json.loads(
            await _tools(transport)["web_fetch"].coroutine(url="https://example.com/doc")
        )
        assert "error" not in payload, allowed_type
        assert payload["text"]


async def test_httpx_clients_are_built_trust_env_off(monkeypatch: pytest.MonkeyPatch):
    """Both httpx clients must ignore the environment (trust_env=False):
    with HTTP_PROXY set, a trusting client has the proxy resolve and
    connect on the fetcher's behalf - decoupling the validated
    destination from the dialed one - and would also offer ~/.netrc
    credentials. The stub transports cannot see constructor arguments,
    so the client class itself is replaced with a recorder and the
    constructor kwargs are the assertion."""
    seen: list[dict] = []
    streams: list[dict] = []

    class _StreamResponse:
        status_code = 200
        headers = {"content-type": "text/plain"}

        async def aiter_bytes(self):
            yield b"body"

    class _StreamContext:
        async def __aenter__(self) -> _StreamResponse:
            return _StreamResponse()

        async def __aexit__(self, *exc: object) -> bool:
            return False

    class _PostResponse:
        status_code = 200

        def json(self) -> dict:
            return {"data": {"webPages": {"value": []}}}

    class _RecordingClient:
        def __init__(self, **kwargs: object) -> None:
            seen.append(dict(kwargs))

        def stream(self, method: str, url: str, **kwargs: object) -> _StreamContext:
            streams.append({"url": url, **kwargs})
            return _StreamContext()

        async def post(self, url: str, **kwargs: object) -> _PostResponse:
            return _PostResponse()

        async def __aenter__(self) -> _RecordingClient:
            return self

        async def __aexit__(self, *exc: object) -> bool:
            return False

    monkeypatch.setattr(web.httpx, "AsyncClient", _RecordingClient)
    response = await web._httpx_get("https://example.com/page", "93.184.216.34")
    assert response.status_code == 200
    # The connection pins the validated IP while Host and TLS SNI keep
    # the original name - a rebinding second resolution can never land.
    stream_call = streams[0]
    assert stream_call["url"] == "https://93.184.216.34/page"
    assert stream_call["headers"]["Host"] == "example.com"
    assert stream_call["extensions"]["sni_hostname"] == "example.com"
    envelope = await web._search_web("dummy-not-a-real-key", "query", 5)
    assert envelope["count"] == 0
    assert [kwargs.get("trust_env") for kwargs in seen] == [False, False]


async def test_httpx_invalid_url_becomes_structured_error(monkeypatch: pytest.MonkeyPatch):
    """Whatever still reaches httpx and makes it refuse the URL surfaces
    as the structured invalid-url envelope, never as a bare InvalidURL
    (whose MRO inherits straight from Exception, past the HTTPError
    family the request loop already maps)."""

    class _RefusingStream:
        async def __aenter__(self) -> object:
            raise httpx.InvalidURL("url refused by the client")

        async def __aexit__(self, *exc: object) -> bool:
            return False

    class _RefusingClient:
        def __init__(self, **kwargs: object) -> None:
            pass

        def stream(self, method: str, url: str, **kwargs: object) -> _RefusingStream:
            return _RefusingStream()

        async def __aenter__(self) -> _RefusingClient:
            return self

        async def __aexit__(self, *exc: object) -> bool:
            return False

    monkeypatch.setattr(web.httpx, "AsyncClient", _RefusingClient)
    with pytest.raises(web._WebError) as raised:
        await web._httpx_get("http://example.com/weird", "93.184.216.34")
    assert raised.value.code == "INVALID_URL"


async def test_fetch_honors_declared_charset(monkeypatch: pytest.MonkeyPatch):
    """A page that declares its charset in the content type is decoded
    with it: GBK text comes back readable, and the encoding field names
    the codec actually applied instead of misreporting utf-8."""
    _stub_resolver(monkeypatch, PUBLIC_IP)
    page = "<html><head><title>示例页面</title></head><body><p>你好，世界</p></body></html>"
    transport = _StubTransport(
        _StubResponse(200, {"content-type": "text/html; charset=gbk"}, page.encode("gbk"))
    )
    payload = json.loads(
        await _tools(transport)["web_fetch"].coroutine(url="https://example.com/cn")
    )
    assert payload["title"] == "示例页面"
    assert payload["text"] == "你好，世界"
    assert payload["encoding"] == "gbk"


async def test_fetch_charset_whitelist_and_fallback(monkeypatch: pytest.MonkeyPatch):
    """The declared charset is honored only when codecs.lookup resolves
    it onto the decoder whitelist: a transforming alias (rot13) is
    ignored rather than rewriting the page, and a whitelisted codec that
    cannot decode these bytes falls back to the tolerant decoder, whose
    lossy label the envelope reports honestly."""
    _stub_resolver(monkeypatch, PUBLIC_IP)

    rewritten = _StubTransport(
        _StubResponse(200, {"content-type": "text/plain; charset=rot13"}, b"hello")
    )
    payload = json.loads(
        await _tools(rewritten)["web_fetch"].coroutine(url="https://example.com/rot")
    )
    assert payload["text"] == "hello"  # not "uryyb"
    assert payload["encoding"] == "utf-8"

    undecodable = _StubTransport(
        _StubResponse(200, {"content-type": "text/plain; charset=gbk"}, b"\x80\x80")
    )
    payload_two = json.loads(
        await _tools(undecodable)["web_fetch"].coroutine(url="https://example.com/bad")
    )
    assert payload_two["encoding"] == "utf-8 (lossy replacement)"


async def test_cache_returns_same_envelope_within_ttl(monkeypatch: pytest.MonkeyPatch):
    _stub_resolver(monkeypatch, PUBLIC_IP)
    transport = _StubTransport(
        _html_response("<html><body><p>cached page</p></body></html>"),
        _html_response("<html><body><p>never fetched twice</p></body></html>"),
    )
    fetch = _tools(transport)["web_fetch"]
    first = await fetch.coroutine(url="https://example.com/once")
    second = await fetch.coroutine(url="https://example.com/once")
    assert transport.calls.count("https://example.com/once") == 1
    assert first == second
    # A different URL misses the cache and pays for a request.
    await fetch.coroutine(url="https://example.com/twice")
    assert len(transport.calls) == 2

    # A failed fetch is never cached: the next call re-asks the network.
    failing = _StubTransport(
        _StubResponse(200, {"content-type": "image/png"}, b""),
        _StubResponse(200, {"content-type": "image/png"}, b""),
    )
    fetch_failing = _tools(failing)["web_fetch"]
    await fetch_failing.coroutine(url="https://example.com/broken")
    await fetch_failing.coroutine(url="https://example.com/broken")
    assert len(failing.calls) == 2


async def test_fetch_timeout_raises_web_request_failed(monkeypatch: pytest.MonkeyPatch):
    _stub_resolver(monkeypatch, PUBLIC_IP)
    monkeypatch.setattr(web, "FETCH_TIMEOUT_S", 0.2)
    transport = _SlowTransport()
    payload = json.loads(
        await _tools(transport)["web_fetch"].coroutine(url="https://example.com/slow")
    )
    assert payload["error"]["code"] == "WEB_REQUEST_FAILED"
    assert "timed out" in payload["error"]["message"]


async def test_stalled_resolver_times_out(monkeypatch: pytest.MonkeyPatch):
    """DNS resolution carries its own wall-clock budget, tighter than
    the request's: a resolver that stalls past it is a structured
    request failure, not a fetch hung for minutes per redirect hop."""
    _stub_resolver(monkeypatch, PUBLIC_IP)
    monkeypatch.setattr(web, "RESOLVE_TIMEOUT_S", 0.2)

    def slow(host: str) -> list[str]:
        time.sleep(3)
        return [PUBLIC_IP]

    monkeypatch.setattr(web, "_resolve_addresses", slow)
    started = time.monotonic()
    payload = json.loads(
        await _tools(_StubTransport())["web_fetch"].coroutine(url="https://example.com/slow-dns")
    )
    assert payload["error"]["code"] == "WEB_REQUEST_FAILED"
    assert "timed out" in payload["error"]["message"]
    assert time.monotonic() - started < 2.5


async def test_fetch_rejects_blank_urls():
    payload = json.loads(await _tools(_StubTransport())["web_fetch"].coroutine(url="   "))
    assert payload["error"]["code"] == "INVALID_URL"


def test_web_tool_names_match_the_policy_registry():
    assert {WEB_SEARCH_TOOL_NAME, WEB_FETCH_TOOL_NAME} == set(WEB_TOOL_NAMES)


async def test_fetch_pins_the_validated_ip_and_resolves_once(monkeypatch: pytest.MonkeyPatch):
    """DNS rebinding closed: the hop resolves exactly once, and the
    transport receives the validated IP - a second answer (the attacker's
    private address) can never reach the connection."""
    resolutions: list[str] = []

    def rebinding_resolver(host: str) -> list[str]:
        resolutions.append(host)
        if len(resolutions) == 1:
            return [PUBLIC_IP]
        return ["127.0.0.1"]

    monkeypatch.setattr(web, "_resolve_addresses", rebinding_resolver)
    transport = _StubTransport(_html_response("<html><body>ok</body></html>"))
    tools = _tools(transport)
    result = await tools["web_fetch"].ainvoke({"url": "https://example.com/page"})
    assert "error" not in result
    assert resolutions == ["example.com"]  # one resolution, no second chance
    assert transport.pins == [PUBLIC_IP]


async def test_redirect_hop_repins_the_new_target(monkeypatch: pytest.MonkeyPatch):
    """Every redirect hop resolves and pins anew: the landing address is
    validated and handed to the transport, never re-resolved by it."""
    def resolver(host: str) -> list[str]:
        if host == "example.com":
            return [PUBLIC_IP]
        if host == "redirect.example":
            return ["93.184.216.35"]
        raise AssertionError(f"unexpected host {host}")

    monkeypatch.setattr(web, "_resolve_addresses", resolver)
    redirect = _StubResponse(302, {"location": "https://redirect.example/landing"}, b"")
    transport = _StubTransport(redirect, _html_response("<html><body>landed</body></html>"))
    tools = _tools(transport)
    result = await tools["web_fetch"].ainvoke({"url": "https://example.com/start"})
    assert "error" not in result
    assert transport.pins == [PUBLIC_IP, "93.184.216.35"]

class _FirstAddressDown:
    """Fails the first pinned address, answers the second."""

    def __init__(self, response: _StubResponse) -> None:
        self.response = response
        self.pins: list[str] = []

    async def __call__(self, url: str, pinned_ip: str) -> _StubResponse:
        self.pins.append(pinned_ip)
        if len(self.pins) == 1:
            raise web._WebError("WEB_REQUEST_FAILED", "request failed: ConnectError")
        return self.response


async def test_fetch_falls_back_to_the_next_validated_address(
    monkeypatch: pytest.MonkeyPatch,
):
    """Pinning keeps the rebinding window closed; a host whose first
    validated address is unreachable must still be fetched through the next
    one instead of failing the request."""
    _stub_resolver(monkeypatch, PUBLIC_IP, "93.184.216.35")
    transport = _FirstAddressDown(_html_response("<html><body>ok</body></html>"))
    result = await _tools(transport)["web_fetch"].ainvoke({"url": "https://example.com/page"})
    assert "error" not in result
    assert transport.pins == [PUBLIC_IP, "93.184.216.35"]


async def test_fetch_reports_the_last_failure_when_every_address_fails(
    monkeypatch: pytest.MonkeyPatch,
):
    _stub_resolver(monkeypatch, PUBLIC_IP, "93.184.216.35")

    class _AllDown:
        def __init__(self) -> None:
            self.pins: list[str] = []

        async def __call__(self, url: str, pinned_ip: str) -> _StubResponse:
            self.pins.append(pinned_ip)
            raise web._WebError("WEB_REQUEST_FAILED", "request failed: ConnectError")

    transport = _AllDown()
    payload = json.loads(
        await _tools(transport)["web_fetch"].coroutine(url="https://example.com/page")
    )
    assert payload["error"]["code"] == "WEB_REQUEST_FAILED"
    assert transport.pins == [PUBLIC_IP, "93.184.216.35"]


async def test_a_refused_url_is_not_retried_on_another_address(
    monkeypatch: pytest.MonkeyPatch,
):
    """Only failures another address could fix move on: a URL the
    transport refuses is the answer."""
    _stub_resolver(monkeypatch, PUBLIC_IP, "93.184.216.35")

    class _Refuses:
        def __init__(self) -> None:
            self.pins: list[str] = []

        async def __call__(self, url: str, pinned_ip: str) -> _StubResponse:
            self.pins.append(pinned_ip)
            raise web._WebError("INVALID_URL", "httpx refused the url: bad")

    transport = _Refuses()
    payload = json.loads(
        await _tools(transport)["web_fetch"].coroutine(url="https://example.com/page")
    )
    assert payload["error"]["code"] == "INVALID_URL"
    assert transport.pins == [PUBLIC_IP]
