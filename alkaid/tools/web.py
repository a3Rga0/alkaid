"""Web tools: one search backend and one SSRF-guarded page fetcher.

web_search adapts the Bocha web-search API. Every wire-format dependency
lives in the search functions below, so a backend schema drift touches
nothing else; the API key rides the Authorization header and never
appears in an envelope, a log line, or an error message. Without a key
the tool degrades to a structured WEB_UNAVAILABLE envelope instead of
vanishing from the toolset.

web_fetch retrieves one public http(s) page as readable text. Its
guardrails live in the tool itself, so no permission verdict - not yolo,
not a remembered allowance - can bypass them:

- every URL (each redirect hop included) must name an http(s) host whose
  resolved addresses are all public: loopback, RFC1918, link-local (the
  cloud metadata address included), unique-local, reserved, multicast,
  and carrier-grade-NAT targets are refused before any request is sent;
- the response content type must be textual (text/*, json, xml, +xml);
  scripts and binaries are refused;
- the download is capped at 2 MB, the returned text at 40k chars, and
  the page title at 500 chars, each cut disclosed through the envelope's
  truncated flag;
- redirects are followed manually (at most three) and every hop passes
  the same public-host check again. Both httpx clients are built with
  trust_env=False: a proxy configured through the environment would
  resolve and connect on the fetcher's behalf, decoupling the validated
  destination from the dialed one, and would also offer ~/.netrc
  credentials.

Extraction is pure standard library: an html.parser subclass drops
script/style/noscript/template/svg/iframe subtrees, keeps block-level
structure and link text, and decodes entities; the shared tolerant
decoder handles bytes. A small TTL cache dedupes repeated fetches of one
URL within a conversation. Errors follow the shared wire format,
returned as message content (a degradation is a successful call that
reports its own unavailability):

    {"error": {"code": "WEB_UNAVAILABLE", "message": "..."}}

Residual risks, recorded rather than fixed: a redirect that downgrades
https to http is followed (the envelope's final url discloses it), and
the landing host of a redirect passes the public-address gate but not
the permission gate again - the in-tool SSRF line is the backstop. DNS
rebinding is closed by pinning: each hop resolves once, validates every
answer, and the transport connects to the validated IP itself (Host
header and TLS SNI keep the original name), so a second resolution can
never swap the target. The fetch cache keys the url exactly as given,
without normalization - conservative, so it can only miss, never
cross-hit.
"""

from __future__ import annotations

import asyncio
import codecs
import ipaddress
import json
import re
import socket
import time
from collections.abc import Awaitable, Callable, Mapping
from html.parser import HTMLParser
from typing import NamedTuple
from urllib.parse import urljoin, urlparse, urlunparse

import httpx
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from alkaid.tools._cage import decode, error_payload

WEB_SEARCH_TOOL_NAME = "web_search"
"""Name of the search tool this module builds."""

WEB_FETCH_TOOL_NAME = "web_fetch"
"""Name of the fetch tool this module builds."""

BOCHA_SEARCH_URL = "https://api.bochaai.com/v1/web-search"
"""The search backend endpoint; the only place the backend is named."""

SEARCH_TIMEOUT_S = 30.0
"""Wall-clock budget for one search request."""

FETCH_TIMEOUT_S = 30.0
"""Wall-clock budget for one page request (each redirect hop its own)."""

RESOLVE_TIMEOUT_S = 10.0
"""Wall-clock budget for one DNS resolution, so a resolver that stalls
cannot hold a fetch past its own request budget."""

MAX_REDIRECTS = 3
"""How many redirect hops one fetch may follow; the fourth is refused."""

MAX_URL_CHARS = 2048
"""Upper bound for the url argument itself."""

MAX_DOWNLOAD_BYTES = 2 * 1024 * 1024
"""Download cap per page: the transport stops reading past this."""

MAX_TEXT_CHARS = 40_000
"""Character cap on the text field of the fetch envelope."""

MAX_TITLE_CHARS = 500
"""Character budget for the page title, so an unclosed <title> element
cannot pour megabytes of otherwise unlimited text into the envelope."""

MAX_RESULT_CHARS = 500
"""Per-field cap on normalized search results, guarding schema drift."""

CACHE_TTL_S = 600.0
"""How long a fetched envelope stays reusable for the same URL."""

CACHE_MAX_ENTRIES = 64
"""How many URLs the fetch cache keeps at once."""

USER_AGENT = "AlkaidAgent/0.9 (+https://github.com/a3Rga0/alkaid)"
"""Announced client identity: some hosts refuse unnamed clients outright."""

REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
"""Response statuses whose Location header the fetch loop follows."""

DENIED_CONTENT_TYPES = frozenset(
    {"application/javascript", "text/javascript", "application/x-javascript"}
)
"""Script types refused by name even though they carry a text/ prefix."""

_SKIP_TAGS = frozenset({"script", "style", "noscript", "template", "svg", "iframe"})
"""Subtrees that hold no readable text (code, styling, or widgets)."""

_BLOCK_TAGS = frozenset(
    {
        "address", "article", "aside", "blockquote", "br", "caption", "center",
        "dd", "div", "dl", "dt", "fieldset", "figcaption", "figure", "footer",
        "form", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "li",
        "main", "nav", "ol", "p", "pre", "section", "table", "tbody", "td",
        "tfoot", "th", "thead", "tr", "ul",
    }
)
"""Tags that start or end a block of text, keeping the extracted body
structured as one line per block instead of one glued stream."""

_TITLE_END_MARKER = re.compile(
    r"<(title|body|" + "|".join(sorted(_BLOCK_TAGS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
"""A stray second <title>, the <body> boundary, or the first block-level
tag: whichever appears first inside collected title text ends the title.
Real title text never contains a tag opener, so the cut is safe - and
because the underlying parser hands title content over as one raw data
lump (it recognizes no tags inside an unclosed title), the marker has to
be looked for in that text itself."""


class _WebError(Exception):
    """One structured failure: an error code plus a human-readable message.

    Raised by the helpers below and converted to the shared error wire
    format at the tool boundary, so the helpers can compose freely.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class WebResponse(NamedTuple):
    """One completed page request, as the fetch loop wants to see it.

    ``headers`` carries lowercase names; ``body`` is already capped at
    the download limit plus one byte, so the caller can tell a truncated
    download from a complete one.
    """

    status_code: int
    headers: Mapping[str, str]
    body: bytes


WebTransport = Callable[[str, str], Awaitable[WebResponse]]
"""One page request: the validated URL and one public IP it resolved to.

The transport MUST connect to the pinned IP, never re-resolve the name:
the validation and the connection share one resolution, which is what
closes the DNS-rebinding window."""
"""One GET request without redirect following: URL in, response out.
The default speaks httpx; tests substitute a stub through the factory."""


# ---------------------------------------------------------------------------
# The SSRF line
# ---------------------------------------------------------------------------

def _resolve_addresses(host: str) -> list[str]:
    """Every address the host name resolves to.

    Module-level on purpose: the fetch path reads it by name at call
    time, so tests can substitute a resolver instead of touching DNS.
    """
    infos = socket.getaddrinfo(host, 0, family=socket.AF_UNSPEC, type=socket.SOCK_STREAM)
    return [str(info[4][0]) for info in infos]


def _parsed_address(raw: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """One textual address as an ipaddress object, scope suffix dropped.

    None for anything the resolver should never have produced; the
    caller treats that as non-public rather than crash.
    """
    try:
        return ipaddress.ip_address(raw.split("%", 1)[0])
    except ValueError:
        return None


_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
"""Carrier-grade NAT space (RFC 6598): the ipaddress predicates flag it
as neither private nor global, yet overlay networks (Tailscale and
alike) make it reachable - a page fetch has no business there."""


def _is_public_address(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Whether one address is anywhere a page fetch may connect to.

    The explicit blacklist covers loopback, RFC1918, link-local (the
    cloud metadata address included), unique-local, reserved, multicast,
    and carrier-grade NAT space; an IPv4-mapped IPv6 address is judged
    by the IPv4 it carries, so the mapped spelling cannot launder a
    private target.
    """
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or ip in _CGNAT_NETWORK
    )


def _validated_url(url: str) -> str:
    """The URL stripped and shape-checked: http(s) scheme, host present.

    Everything else - private hosts, odd ports - is refused later by the
    address check, so a relative redirect target can pass through here
    and be judged once joined to its base.
    """
    if not isinstance(url, str) or not url.strip():
        raise _WebError("INVALID_URL", "url must be a non-empty string")
    candidate = url.strip()
    if any(ord(character) < 0x20 or ord(character) == 0x7F for character in candidate):
        raise _WebError(
            "INVALID_URL",
            "url contains control characters (NUL, DEL, or another C0 code)",
        )
    if len(candidate) > MAX_URL_CHARS:
        raise _WebError("INVALID_URL", f"url is longer than {MAX_URL_CHARS} characters")
    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in ("http", "https"):
        raise _WebError(
            "INVALID_URL",
            f"only http and https URLs are supported, got {parsed.scheme or 'no scheme'!r}",
        )
    try:
        port = parsed.port
    except ValueError as e:
        raise _WebError("INVALID_URL", f"invalid port in url: {e}") from None
    del port  # the access itself is the validation; any port may be asked for
    if not parsed.hostname:
        raise _WebError("INVALID_URL", "url has no host")
    return candidate


async def _assert_public_host(url: str) -> tuple[str, ...]:
    """Refuse the URL unless its host resolves to public addresses only.

    One private address among the results is a refusal: DNS round-robin
    must not leave the fetcher a private target to land on. Resolution
    runs off the event loop (getaddrinfo blocks) under its own wall-clock
    budget - a hostile resolver stalling for minutes is a failed request,
    not a hung fetch - and reads the module's resolver by name, so tests
    substitute it without touching DNS. Returns every validated IP (scope
    suffix normalized away, duplicates dropped) for the transport to pin:
    connecting to one of these exact addresses is what makes a second,
    rebinding resolution impossible, and keeping the rest lets a hop fall
    back when the first address is unreachable.
    """
    host = urlparse(url).hostname or ""
    try:
        addresses = await asyncio.wait_for(
            asyncio.to_thread(_resolve_addresses, host), RESOLVE_TIMEOUT_S
        )
    except TimeoutError:
        raise _WebError(
            "WEB_REQUEST_FAILED",
            f"resolving host {host!r} timed out after {RESOLVE_TIMEOUT_S}s",
        ) from None
    except (socket.gaierror, OSError, UnicodeError) as e:
        raise _WebError("WEB_REQUEST_FAILED", f"cannot resolve host {host!r}: {e}") from None
    if not addresses:
        raise _WebError("WEB_REQUEST_FAILED", f"host {host!r} resolved to no addresses")
    pinned: list[str] = []
    for raw in addresses:
        ip = _parsed_address(raw)
        if ip is None or not _is_public_address(ip):
            raise _WebError(
                "PRIVATE_ADDRESS_DENIED",
                f"host {host!r} resolves to the non-public address {raw}; "
                "web_fetch reaches public hosts only",
            )
        text = str(ip)
        if text not in pinned:
            pinned.append(text)
    return tuple(pinned)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

class _ReadableTextParser(HTMLParser):
    """Collect the page title and the visible text, block by block.

    Subtrees that hold no readable text are skipped with their nesting
    tracked; block boundaries become newlines so the output keeps the
    document's paragraph structure. Entities are decoded by the parser
    itself (convert_charrefs), which is why the collected data needs no
    second unescape pass. Title collection carries a character budget:
    an unclosed <title> ends at a stray second <title>, at the first
    block-level tag or <body> boundary, or when the budget fills - the
    cut is reported so the envelope can disclose it, and the markup past
    the end marker is parked for a second parse pass, because the parser
    hands an unclosed title's content over as raw text it can no longer
    see tags in.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title: str | None = None
        self._skip_depth = 0
        self._in_title = False
        self._title_parts: list[str] = []
        self._title_cut = False
        self._pending: list[str] = []
        self._parts: list[str] = []

    def _end_title(self) -> None:
        """Close an open title; data past this point is body text."""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: object) -> None:
        if self._skip_depth:
            if tag in _SKIP_TAGS:
                self._skip_depth += 1
            return
        if tag in _SKIP_TAGS:
            self._skip_depth = 1
            return
        if tag == "title":
            # A second <title> while one is open ends the first instead
            # of reopening collection - a stray reopen is a title end.
            if self._in_title:
                self._end_title()
            else:
                self._in_title = True
            return
        if tag in _BLOCK_TAGS:
            self._end_title()  # the first block-level tag ends an open title
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self._skip_depth:
            if tag in _SKIP_TAGS:
                self._skip_depth -= 1
            return
        if tag == "title":
            self._end_title()
            return
        if tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._in_title:
            self._absorb_title_data(data)
            return
        self._parts.append(data)

    def _absorb_title_data(self, data: str) -> None:
        """Collect one lump of title text under the budget, ending the
        title at the first end marker it contains."""
        marker = _TITLE_END_MARKER.search(data)
        if marker is not None:
            remainder = data[marker.start() :]
            data = data[: marker.start()]
            if marker.group(1).lower() == "title":
                # The stray reopen is consumed as the terminator itself,
                # so it cannot swallow the spill into yet another title.
                arrow = remainder.find(">")
                remainder = remainder[arrow + 1 :] if arrow >= 0 else ""
            self._pending.append(remainder)
            self._end_title()
        room = MAX_TITLE_CHARS - sum(len(part) for part in self._title_parts)
        if room <= 0:
            self._title_cut = True
            return
        if len(data) > room:
            self._title_cut = True
            data = data[:room]
        self._title_parts.append(data)


def _extract_text(html: str) -> tuple[str | None, str, bool]:
    """The page's title, its readable text, and whether the title hit
    its budget - all whitespace-normalized where text is involved.

    A malformed page must never fail the fetch: whatever the parser
    collected before choking is the readable text, and the raw string
    stays the last resort. Whitespace collapses per line and blank lines
    drop, leaving one line per block of the source document.
    """
    parser = _ReadableTextParser()
    try:
        parser.feed(html)
        parser.close()
    except Exception:
        pass  # tolerant by contract; the partial collect is the answer
    parts = parser._parts
    if parser._pending:
        # Markup parked past an unclosed title's end marker: a fresh
        # pass reads its tags, which the title-swallowing first pass
        # could only see as literal text.
        tail = _ReadableTextParser()
        try:
            tail.feed("".join(parser._pending))
            tail.close()
        except Exception:
            pass
        parts = [*parts, *tail._parts]
    title = " ".join("".join(parser._title_parts).split()) or None
    if title is not None:
        title = title[:MAX_TITLE_CHARS]
    collapsed = re.sub(r"[^\S\n]+", " ", "".join(parts))
    lines = [line.strip() for line in collapsed.split("\n")]
    return title, "\n".join(line for line in lines if line), parser._title_cut


def _looks_like_html(text: str) -> bool:
    """A best-effort sniff for pages whose server sent no content type."""
    head = text[:256].lstrip().lower()
    return head.startswith("<!doctype html") or head.startswith("<html")


def _content_type_allowed(media_type: str | None) -> bool:
    """Whether one media type carries text worth reading.

    Missing means allowed: plenty of servers omit the header, and the
    tolerant decoder makes garbage harmless. Script types are refused by
    name even though they wear the text/ prefix - code is not prose.
    """
    if media_type is None:
        return True
    if media_type in DENIED_CONTENT_TYPES:
        return False
    if media_type.startswith("text/"):
        return True
    return media_type in (
        "application/json",
        "application/xml",
        "application/xhtml+xml",
    ) or media_type.endswith("+xml") or media_type.endswith("+json")


_ALLOWED_CODECS = frozenset(
    {
        "ascii",
        "big5",
        "big5hkscs",
        "cp1250",
        "cp1251",
        "cp1252",
        "cp1254",
        "cp932",
        "cp949",
        "euc-jp",
        "euc-kr",
        "gb18030",
        "gb2312",
        "gbk",
        "iso8859-1",
        "iso8859-2",
        "iso8859-15",
        "shift_jis",
    }
)
"""Codec names a server-declared charset may resolve to. The header is
attacker-controlled text, so its declaration is honored only after
codecs.lookup normalizes the name onto this list of real text decoders -
anything else (unknown names, and aliases that transform rather than
decode, rot13 among them) falls back to the shared tolerant decoder."""


def _declared_codec(content_type: str) -> str | None:
    """The codec a content-type header's charset parameter names, or None.

    None when the parameter is absent, unparsable, unknown, or off the
    whitelist, and for the utf-8 spellings too: the shared tolerant
    decoder already owns that path, BOM handling included.
    """
    match = re.search(r"charset\s*=\s*[\"']?([^\s;\"']+)", content_type, re.IGNORECASE)
    if match is None:
        return None
    try:
        normalized = codecs.lookup(match.group(1).strip()).name
    except (LookupError, ValueError):
        return None
    if normalized in ("utf-8", "utf-8-sig"):
        return None
    return normalized if normalized in _ALLOWED_CODECS else None


def _decode_body(body: bytes, codec: str | None) -> tuple[str, str]:
    """Decode the download, honoring a whitelisted server-declared codec.

    The declared codec wins when it decodes these bytes cleanly; an
    absent, off-whitelist, or failing declaration falls back to the
    shared tolerant decoder. The returned label always names the codec
    actually applied, so the envelope never misreports the encoding.
    """
    if codec is not None:
        try:
            return body.decode(codec), codec
        except (UnicodeDecodeError, LookupError):
            pass
    return decode(body)


# ---------------------------------------------------------------------------
# The fetch loop
# ---------------------------------------------------------------------------

async def _httpx_get(url: str, pinned_ip: str) -> WebResponse:
    """The default transport: one httpx GET to the PINNED IP, body capped.

    The URL's host is replaced by the validated address, the original
    authority rides the Host header, and TLS keeps the original name via
    sni_hostname (which httpcore also verifies the certificate against),
    so the connection can never re-resolve the name into a rebinding
    answer. Redirects stay off: the fetch loop validates every hop.

    The stream is abandoned the moment the cap is passed, so a giant
    response costs the connection, not the download. The client ignores
    the environment on purpose (trust_env=False): proxy variables would
    have the proxy resolve and connect instead of this process, quietly
    voiding the public-address validation, and would also send ~/.netrc
    credentials along. httpx's own failures surface as the shared
    request-failure code, named by exception type only - the message
    never carries request headers; a URL httpx itself refuses is the
    invalid-url code instead.
    """
    parsed = urlparse(url)
    authority = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
    if parsed.port is not None:
        authority = f"{authority}:{parsed.port}"
    ip_url = urlunparse(parsed._replace(netloc=authority))
    headers = {"Host": parsed.netloc}
    extensions = {"sni_hostname": parsed.hostname} if parsed.scheme == "https" else {}
    try:
        async with httpx.AsyncClient(
            follow_redirects=False,
            timeout=httpx.Timeout(FETCH_TIMEOUT_S),
            headers={"User-Agent": USER_AGENT},
            trust_env=False,
        ) as client:
            async with client.stream(
                "GET", ip_url, headers=headers, extensions=extensions
            ) as response:
                chunks: list[bytes] = []
                total = 0
                async for chunk in response.aiter_bytes():
                    chunks.append(chunk)
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        break
                return WebResponse(
                    status_code=response.status_code,
                    headers={name.lower(): value for name, value in response.headers.items()},
                    body=b"".join(chunks)[: MAX_DOWNLOAD_BYTES + 1],
                )
    except httpx.InvalidURL as e:
        raise _WebError("INVALID_URL", f"httpx refused the url: {e}") from None
    except httpx.HTTPError as e:
        raise _WebError("WEB_REQUEST_FAILED", f"request failed: {type(e).__name__}") from None


async def _request(
    url: str, addresses: tuple[str, ...], transport: WebTransport
) -> WebResponse:
    """One hop against the validated addresses, in order.

    Pinning is what closes the rebinding window and every address in the
    tuple passed the same public-only check, so moving on to the next one
    after a transport failure is safe: a dual-stack or round-robin host stays
    reachable when its first answer is down. Only failures another address
    could fix move on - a URL the transport refuses is the answer.
    """
    last: _WebError | None = None
    for address in addresses:
        try:
            return await asyncio.wait_for(transport(url, address), FETCH_TIMEOUT_S)
        except TimeoutError:
            last = _WebError(
                "WEB_REQUEST_FAILED",
                f"request to {url} timed out after {FETCH_TIMEOUT_S}s",
            )
        except _WebError as exc:
            if exc.code != "WEB_REQUEST_FAILED":
                raise
            last = exc
        except (httpx.HTTPError, OSError) as e:
            last = _WebError(
                "WEB_REQUEST_FAILED",
                f"request to {url} failed: {type(e).__name__}",
            )
    assert last is not None  # a validated host always has one address
    raise last

async def _fetch_page(url: str, transport: WebTransport) -> dict:
    """Fetch one URL to the wire envelope, raising _WebError on failure.

    Every hop of the redirect chain is validated before the request is
    sent - the address check never depends on what the server answers,
    only on where the URL points. The envelope reports the final URL,
    the last status, the extracted title and text, and every truncation.
    """
    current = _validated_url(url)
    pinned = await _assert_public_host(current)
    redirects = 0
    while True:
        response = await _request(current, pinned, transport)
        location = (
            str(response.headers.get("location", ""))
            if response.status_code in REDIRECT_STATUSES
            else ""
        )
        if not location:
            break
        redirects += 1
        if redirects > MAX_REDIRECTS:
            raise _WebError(
                "WEB_REQUEST_FAILED",
                f"more than {MAX_REDIRECTS} redirects starting from {url!r}",
            )
        target = _validated_url(urljoin(current, location))
        pinned = await _assert_public_host(target)
        current = target

    media_type = str(response.headers.get("content-type", "")).split(";", 1)[0]
    media_type = media_type.strip().lower() or None
    if not _content_type_allowed(media_type):
        raise _WebError(
            "UNSUPPORTED_CONTENT_TYPE",
            f"content type {media_type!r} is not textual; web_fetch reads text pages only",
        )
    download_truncated = len(response.body) > MAX_DOWNLOAD_BYTES
    body = response.body[:MAX_DOWNLOAD_BYTES]
    declared = _declared_codec(str(response.headers.get("content-type", "")))
    text, codec = _decode_body(body, declared)
    is_html = media_type in ("text/html", "application/xhtml+xml") or (
        media_type is None and _looks_like_html(text)
    )
    title: str | None = None
    title_cut = False
    if is_html:
        title, text, title_cut = _extract_text(text)
    truncated = download_truncated or title_cut
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS]
        truncated = True
    return {
        "url": current,
        "status": response.status_code,
        "title": title,
        "content_type": media_type,
        "chars": len(text),
        "truncated": truncated,
        "encoding": codec,
        "text": text,
    }


# ---------------------------------------------------------------------------
# The search backend
# ---------------------------------------------------------------------------

def _capped(value: object) -> str:
    """One backend field as a bounded string: drift-proof display text."""
    return str(value or "").strip()[:MAX_RESULT_CHARS]


def _bocha_results(data: object, count: int) -> list[dict]:
    """Normalize the backend's page list, tolerating missing fields.

    The wire shape lives here and nowhere else: the value array under
    data.webPages, each item carrying name/url/snippet/siteName and a
    publication date under either of its two spellings. Items without a
    URL are dropped; anything else missing degrades to an empty string.
    """
    if not isinstance(data, dict) or not isinstance(data.get("data"), dict):
        return []
    web_pages = data["data"].get("webPages")
    value = web_pages.get("value") if isinstance(web_pages, dict) else None
    if not isinstance(value, list):
        return []
    results: list[dict] = []
    for item in value[:count]:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url:
            continue
        published = _capped(item.get("datePublished") or item.get("datePublishedDisplay"))
        results.append(
            {
                "title": _capped(item.get("name")),
                "url": url[:MAX_URL_CHARS],
                "snippet": _capped(item.get("snippet") or item.get("summary")),
                "site_name": _capped(item.get("siteName")),
                "published": published or None,
            }
        )
    return results


def _bocha_error_detail(response: httpx.Response) -> str:
    """The backend's own refusal message, bounded and header-free.

    The body's JSON is not assumed to be an object: a list, a string, or
    a bare literal (schema drift, or a proxy in front of the backend)
    contributes no message instead of raising.
    """
    try:
        payload = response.json()
    except ValueError:
        payload = None
    message = payload.get("message") if isinstance(payload, dict) else None
    detail = _capped(message)
    return f": {detail}" if detail else ""


async def _search_web(api_key: str, query: str, count: int) -> dict:
    """One Bocha web-search call, normalized to the results envelope."""
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(SEARCH_TIMEOUT_S),
            trust_env=False,
        ) as client:
            response = await client.post(
                BOCHA_SEARCH_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json={"query": query, "count": count},
            )
    except httpx.HTTPError as e:
        raise _WebError("WEB_REQUEST_FAILED", f"search request failed: {type(e).__name__}") from None
    if response.status_code != 200:
        raise _WebError(
            "SEARCH_BACKEND_ERROR",
            f"search backend returned HTTP {response.status_code}{_bocha_error_detail(response)}",
        )
    try:
        data = response.json()
    except ValueError:
        raise _WebError("SEARCH_BACKEND_ERROR", "search backend returned a non-JSON body") from None
    results = _bocha_results(data, count)
    return {"query": query, "count": len(results), "results": results}


# ---------------------------------------------------------------------------
# The cache and the factory
# ---------------------------------------------------------------------------

class _TtlCache:
    """A time-based cache of fetched envelopes, oldest-first eviction.

    Written on success only: a failed fetch re-asks the network, so a
    transient error never sticks for the TTL. Tests reach the same tool
    instance for both calls, which is the dedupe this exists for.
    """

    def __init__(self, ttl_s: float, max_entries: int) -> None:
        self._ttl_s = ttl_s
        self._max_entries = max_entries
        self._entries: dict[str, tuple[float, str]] = {}

    def get(self, key: str) -> str | None:
        """The cached payload while fresh; None (and dropped) otherwise."""
        hit = self._entries.get(key)
        if hit is None:
            return None
        stored_at, value = hit
        if time.monotonic() - stored_at > self._ttl_s:
            self._entries.pop(key, None)
            return None
        return value

    def put(self, key: str, value: str) -> None:
        """Store one payload, first dropping expired entries, then the
        oldest until the entry ceiling holds."""
        now = time.monotonic()
        for stale in [k for k, (at, _) in self._entries.items() if now - at > self._ttl_s]:
            del self._entries[stale]
        self._entries[key] = (now, value)
        while len(self._entries) > self._max_entries:
            del self._entries[next(iter(self._entries))]


class _SearchArgs(BaseModel):
    query: str = Field(description="the search query: a few keywords or one question")
    count: int = Field(default=5, ge=1, le=10, description="how many results to return (1-10)")


class _FetchArgs(BaseModel):
    url: str = Field(description="absolute http(s) URL of the page to read")


def make_web_tools(
    bocha_api_key: str | None, *, transport: WebTransport | None = None
) -> list[StructuredTool]:
    """Build the web tool pair.

    The API key, the transport (httpx unless substituted), and the fetch
    cache are captured in a closure, so the model-facing schemas stay
    free of infrastructure arguments - the same discipline the other
    tool factories follow. An empty key still registers web_search: the
    call degrades to a structured envelope saying the backend is not
    configured. web_fetch needs no key and is always fully functional.
    """
    key = (bocha_api_key or "").strip()
    fetch_transport: WebTransport = transport if transport is not None else _httpx_get
    cache = _TtlCache(CACHE_TTL_S, CACHE_MAX_ENTRIES)

    async def web_search(query: str, count: int = 5) -> str:
        """Search the public web and return ranked results.

        Returns a JSON object: {"query", "count", "results": [{"title",
        "url", "snippet", "site_name", "published"}]} - every result's
        url is the source to cite, and the url to pass to web_fetch when
        a page must be read in full - or {"error": {"code", "message"}}
        (WEB_UNAVAILABLE when no search key is configured,
        WEB_REQUEST_FAILED on network trouble, SEARCH_BACKEND_ERROR when
        the backend refuses; report the code honestly).
        """
        if not key:
            return error_payload(
                "WEB_UNAVAILABLE",
                "web search is not configured: set BOCHA_API_KEY (or "
                "ALKAI_BOCHA_API_KEY) in the environment or the .env file",
            )
        if not query.strip():
            return error_payload("INVALID_ARGUMENT", "query must not be empty")
        try:
            envelope = await asyncio.wait_for(
                _search_web(key, query.strip(), count), SEARCH_TIMEOUT_S
            )
        except TimeoutError:
            return error_payload(
                "WEB_REQUEST_FAILED",
                f"web search timed out after {SEARCH_TIMEOUT_S}s",
            )
        except _WebError as e:
            return error_payload(e.code, e.message)
        return json.dumps(envelope, ensure_ascii=False)

    async def web_fetch(url: str) -> str:
        """Fetch one public web page and return its readable text.

        Up to three redirects are followed and every hop revalidated;
        only public hosts are reachable and only textual content types
        are accepted. Returns a JSON object: {"url" (final after
        redirects), "status", "title", "content_type", "chars",
        "truncated", "text"} or {"error": {"code", "message"}}
        (INVALID_URL, PRIVATE_ADDRESS_DENIED, UNSUPPORTED_CONTENT_TYPE,
        WEB_REQUEST_FAILED). Cite the page's url when you use its text.
        """
        target = url.strip() if isinstance(url, str) else ""
        cached = cache.get(target)
        if cached is not None:
            return cached
        try:
            envelope = await _fetch_page(target, fetch_transport)
        except _WebError as e:
            return error_payload(e.code, e.message)
        payload = json.dumps(envelope, ensure_ascii=False)
        cache.put(target, payload)
        return payload

    search_tool = StructuredTool(
        name=WEB_SEARCH_TOOL_NAME,
        description=(
            "Search the public web (Bocha backend) for fresh results. Returns "
            "a JSON object: {\"query\", \"count\", \"results\": [{\"title\", "
            "\"url\", \"snippet\", \"site_name\", \"published\"}]} or "
            "{\"error\": {\"code\", \"message\"}}. Every result's url is the "
            "source to cite and the page to read with web_fetch."
        ),
        args_schema=_SearchArgs,
        coroutine=web_search,
        handle_tool_error=True,
    )
    fetch_tool = StructuredTool(
        name=WEB_FETCH_TOOL_NAME,
        description=(
            "Fetch one public http(s) web page and return its readable text "
            "(SSRF-guarded, redirects followed, size-capped). Returns a JSON "
            "object: {\"url\", \"status\", \"title\", \"content_type\", "
            "\"chars\", \"truncated\", \"text\"} or {\"error\": {\"code\", "
            "\"message\"}}."
        ),
        args_schema=_FetchArgs,
        coroutine=web_fetch,
        handle_tool_error=True,
    )
    return [search_tool, fetch_tool]
