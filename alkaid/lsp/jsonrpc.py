"""Content-Length framing for LSP JSON-RPC messages over a byte stream.

The LSP transport wraps every JSON message in a small header block
terminated by an empty line, where ``Content-Length`` counts BODY BYTES
of the UTF-8 encoding - never the character count: a body of three
Chinese characters is nine bytes on the wire, and a header that counted
characters would desynchronize the stream on the first non-ASCII
message. Writing is one pure function; reading is a stateful parser fed
arbitrary byte chunks, because a stream socket delivers frames split at
whatever boundaries the pipe chooses - half a frame, three frames, or
three and a half.

Both CRLF and bare-LF header line endings are accepted (servers differ;
the ones this package writes always use CRLF). The body is always UTF-8.

Anything malformed is refused, never guessed at: a header block without
a Content-Length header, a length that is not a plain non-negative
integer, a non-UTF-8 charset declaration, a header block or body over
the sanity caps, or a body that does not decode into a JSON object each
raise :class:`FrameError` naming the offense. Parsing cannot resume
after an error - the position in the stream is no longer trustworthy -
so the caller treats the connection as lost, which for a language server
means the process died or corrupted its output.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

HEADER_TERMINATORS = (b"\r\n\r\n", b"\n\n")
"""Ends of a header block, in the order checked; the earliest match wins."""

MAX_HEADER_BYTES = 64 * 1024
"""Sanity cap on one header block. Real headers are two short lines; a
stream without a terminator past this bound is garbage, and buffering it
further would only hide the failure."""

MAX_BODY_BYTES = 64 * 1024 * 1024
"""Sanity cap on one frame body. Initialize responses and diagnostic
bursts are kilobytes; a length field past this bound is a corrupt or
hostile stream, not a message worth allocating."""


class FrameError(ValueError):
    """A byte stream that is not a valid sequence of framed messages.

    The exception message names what was wrong. The parser holds no
    recoverable position after raising: the framing of everything that
    follows is unknown.
    """


def encode_message(message: Mapping[str, Any]) -> bytes:
    """Serialize one message as a complete frame, ready for the pipe.

    The body is compact JSON (no insignificant whitespace) with
    non-ASCII characters emitted as-is rather than escaped, then encoded
    UTF-8; the header advertises exactly the byte count of that encoding.
    """

    body = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    return b"Content-Length: %d\r\n\r\n" % len(body) + body


class FrameParser:
    """Incremental parser turning arbitrary byte chunks into messages.

    Feed it whatever arrived and it returns the list of messages that
    became complete in that chunk (often empty), holding the remainder
    internally for the next feed. Pure bookkeeping, no I/O - the caller
    owns the stream - which keeps every framing rule unit-testable
    without a process on the other end.
    """

    def __init__(self) -> None:
        self._buffer = bytearray()

    def feed(self, data: bytes) -> list[dict]:
        """Absorb one chunk; return every message it completed, in order."""
        self._buffer += data
        messages: list[dict] = []
        while True:
            message = self._pop_one()
            if message is None:
                return messages
            messages.append(message)

    @property
    def pending_bytes(self) -> int:
        """Bytes held for frames that are not complete yet."""
        return len(self._buffer)

    def _pop_one(self) -> dict | None:
        """Pop one complete message off the buffer head, or None.

        None means the buffer holds only a partial frame - more bytes
        must arrive before anything else is complete.
        """
        header_end: int | None = None
        terminator_len = 0
        for terminator in HEADER_TERMINATORS:
            idx = self._buffer.find(terminator)
            if idx != -1 and (header_end is None or idx < header_end):
                header_end = idx
                terminator_len = len(terminator)
        if header_end is None:
            if len(self._buffer) > MAX_HEADER_BYTES:
                raise FrameError(
                    f"no header terminator within {MAX_HEADER_BYTES} bytes; "
                    "the stream is not framed messages"
                )
            return None
        if header_end > MAX_HEADER_BYTES:
            raise FrameError(
                f"header block is {header_end} bytes, above the "
                f"{MAX_HEADER_BYTES}-byte cap"
            )
        header_block = bytes(self._buffer[:header_end])
        length = self._content_length(header_block)
        if length > MAX_BODY_BYTES:
            raise FrameError(
                f"Content-Length {length} is above the {MAX_BODY_BYTES}-byte cap"
            )
        body_start = header_end + terminator_len
        total = body_start + length
        if len(self._buffer) < total:
            return None
        body = bytes(self._buffer[body_start:total])
        del self._buffer[:total]
        try:
            message = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise FrameError(f"frame body is not valid UTF-8 JSON: {e}") from None
        if not isinstance(message, dict):
            raise FrameError("frame body is not a JSON object")
        return message

    @staticmethod
    def _content_length(header_block: bytes) -> int:
        """The declared body length, after validating every header line.

        Content-Length is required and must be a plain non-negative
        integer; a Content-Type declaring any charset other than UTF-8 is
        refused (only UTF-8 bodies are ever decoded here); unknown header
        names are ignored, as the protocol allows. A line without a
        colon is not a header at all and is refused rather than skipped.
        """
        length: int | None = None
        for raw_line in header_block.split(b"\n"):
            line = raw_line.rstrip(b"\r")
            if not line:
                continue
            name, sep, value = line.partition(b":")
            if not sep:
                raise FrameError(f"malformed header line: {line[:120]!r}")
            lowered = name.strip().lower()
            if lowered == b"content-length":
                text = value.strip()
                if not text.isdigit():
                    raise FrameError(
                        f"Content-Length is not a non-negative integer: {text[:120]!r}"
                    )
                length = int(text)
            elif lowered == b"content-type":
                lowered_value = value.strip().lower()
                if b"charset=" in lowered_value:
                    charset = lowered_value.split(b"charset=", 1)[1].strip()
                    if charset not in (b"utf-8", b"utf8"):
                        raise FrameError(
                            f"Content-Type declares charset {charset!r}; "
                            "only UTF-8 bodies are supported"
                        )
        if length is None:
            raise FrameError(
                "header block has no Content-Length header: "
                f"{header_block[:120]!r}"
            )
        return length
