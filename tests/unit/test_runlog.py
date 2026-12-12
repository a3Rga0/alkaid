"""Unit tests for the structured run log."""

import json
import logging
import sys

from alkaid.runlog import JsonFormatter, ev, setup_logging


def _record(msg: str, level: int = logging.INFO, exc_info=None) -> logging.LogRecord:
    return logging.LogRecord("alkaid.test", level, __file__, 1, msg, None, exc_info)


def test_json_formatter_merges_event_fields():
    rec = _record("tool.started")
    rec.event = {"type": "tool.started", "tool_name": "read_file", "seq": 7}
    payload = json.loads(JsonFormatter().format(rec))
    assert payload["type"] == "tool.started"
    assert payload["tool_name"] == "read_file"
    assert payload["seq"] == 7
    assert payload["level"] == "INFO"
    assert "ts" in payload


def test_envelope_keys_win_over_event_fields():
    """Colliding event fields must not corrupt the ts/level/msg envelope."""
    rec = _record("real message")
    rec.event = {"type": "t.collide", "msg": "collision", "level": "FAKE", "ts": 0}
    payload = json.loads(JsonFormatter().format(rec))
    assert payload["msg"] == "real message"
    assert payload["level"] == "INFO"
    assert payload["ts"] != 0
    assert payload["type"] == "t.collide"


def test_json_formatter_includes_exception():
    try:
        raise ValueError("boom")
    except ValueError:
        rec = _record("failed", level=logging.ERROR, exc_info=sys.exc_info())
    payload = json.loads(JsonFormatter().format(rec))
    assert "ValueError: boom" in payload["exc"]


def test_ev_type_field_is_authoritative(caplog):
    caplog.set_level(logging.INFO)
    ev(logging.getLogger("alkaid.evtest"), "llm.error", type="api")
    rec = caplog.records[-1]
    assert rec.event["type"] == "llm.error"


def test_ev_writes_json_line_to_file(tmp_path):
    logfile = tmp_path / "run.jsonl"
    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    try:
        setup_logging(logfile)
        ev(logging.getLogger("alkaid.run"), "run.started", thread_id="t-1", seq=0)
        for handler in root.handlers:
            handler.flush()
    finally:
        for handler in root.handlers:
            handler.close()
        root.handlers[:] = saved_handlers
    lines = [line for line in logfile.read_text(encoding="utf-8").splitlines() if line.strip()]
    payload = json.loads(lines[-1])
    assert payload["type"] == "run.started"
    assert payload["thread_id"] == "t-1"
    assert payload["seq"] == 0
