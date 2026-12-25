"""Unit tests for the Content-Length framing layer.

Everything here is bytes-in bytes-out against the pure parser and
encoder: no process, no pipe. The recurring object under test is the
multi-byte body - a header that counts characters instead of UTF-8
bytes would pass every ASCII test and silently corrupt the first
Chinese identifier, so the Chinese round-trips are the load-bearing
cases, and the malformed-input cases pin down that a corrupt stream is
refused, not best-effort parsed.
"""

from __future__ import annotations

import json

import pytest

from alkaid.lsp.jsonrpc import FrameError, FrameParser, encode_message

CHINESE_MESSAGE = {
    "jsonrpc": "2.0",
    "id": 7,
    "method": "textDocument/didOpen",
    "params": {"textDocument": {"uri": "file:///c:/仓库/模块.py", "text": "变量 = '值'\n"}},
}


def test_roundtrip_unicode_body_exact() -> None:
    frame = encode_message(CHINESE_MESSAGE)
    parsed = FrameParser().feed(frame)
    assert parsed == [CHINESE_MESSAGE]


def test_header_counts_bytes_not_characters() -> None:
    frame = encode_message(CHINESE_MESSAGE)
    header, _, body = frame.partition(b"\r\n\r\n")
    declared = int(header.split(b":", 1)[1].strip())
    assert declared == len(body)
    # The Chinese text makes the body longer than its character count;
    # a character-counting header would disagree with the byte count.
    assert declared > len(body.decode("utf-8"))


def test_multiple_frames_parse_from_one_chunk() -> None:
    first = {"jsonrpc": "2.0", "method": "a", "params": {"x": 1}}
    second = {"jsonrpc": "2.0", "id": 2, "method": "b", "params": {"文本": "汉字"}}
    third = {"jsonrpc": "2.0", "id": 3, "result": None}
    blob = encode_message(first) + encode_message(second) + encode_message(third)
    assert FrameParser().feed(blob) == [first, second, third]


def test_partial_chunks_resolve_only_on_completion() -> None:
    frame = encode_message({"jsonrpc": "2.0", "method": "m", "params": {"t": "三"}})
    parser = FrameParser()
    # Half the header block: nothing complete yet.
    assert parser.feed(frame[:12]) == []
    # Rest of the header plus half the body: still nothing.
    assert parser.feed(frame[12:40]) == []
    # The tail completes it, and the next frame arrives whole.
    tail = frame[40:]
    followup = encode_message({"jsonrpc": "2.0", "id": 9, "result": "汉字"})
    assert parser.feed(tail + followup) == [
        {"jsonrpc": "2.0", "method": "m", "params": {"t": "三"}},
        {"jsonrpc": "2.0", "id": 9, "result": "汉字"},
    ]


def test_byte_at_a_time_feed_is_lossless() -> None:
    messages = [
        {"jsonrpc": "2.0", "method": "one", "params": {"text": "中文内容"}},
        {"jsonrpc": "2.0", "id": 5, "result": ["值"]},
    ]
    blob = encode_message(messages[0]) + encode_message(messages[1])
    parser = FrameParser()
    collected: list[dict] = []
    for i in range(len(blob)):
        collected.extend(parser.feed(blob[i : i + 1]))
    assert collected == messages


def test_missing_content_length_raises() -> None:
    parser = FrameParser()
    with pytest.raises(FrameError, match="Content-Length"):
        parser.feed(b"Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n\r\n{}")


def test_non_integer_length_raises() -> None:
    with pytest.raises(FrameError, match="non-negative integer"):
        FrameParser().feed(b"Content-Length: twelve\r\n\r\n{}")


def test_bad_json_body_raises() -> None:
    body = b"{not json at all"
    frame = b"Content-Length: %d\r\n\r\n" % len(body) + body
    with pytest.raises(FrameError, match="not valid UTF-8 JSON"):
        FrameParser().feed(frame)


def test_non_object_body_raises() -> None:
    frame = b"Content-Length: 3\r\n\r\n123"
    with pytest.raises(FrameError, match="not a JSON object"):
        FrameParser().feed(frame)


def test_malformed_header_line_raises() -> None:
    with pytest.raises(FrameError, match="malformed header line"):
        FrameParser().feed(b"XGarbage\r\nContent-Length: 2\r\n\r\n{}")


def test_non_utf8_charset_refused() -> None:
    frame = (
        b"Content-Length: 2\r\n"
        b"Content-Type: application/vscode-jsonrpc; charset=utf-16\r\n\r\n{}"
    )
    with pytest.raises(FrameError, match="charset"):
        FrameParser().feed(frame)


def test_lf_only_header_endings_accepted() -> None:
    message = {"jsonrpc": "2.0", "method": "m", "params": {"t": "汉"}}
    body = json.dumps(message, ensure_ascii=False).encode("utf-8")
    frame = b"Content-Length: %d\n\n" % len(body) + body
    assert FrameParser().feed(frame) == [message]


def test_header_cap_refuses_terminatorless_stream() -> None:
    from alkaid.lsp.jsonrpc import MAX_HEADER_BYTES

    parser = FrameParser()
    with pytest.raises(FrameError, match="no header terminator"):
        parser.feed(b"x" * (MAX_HEADER_BYTES + 1))
