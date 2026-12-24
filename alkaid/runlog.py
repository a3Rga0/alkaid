"""Structured JSON run logging.

Every log record is emitted as a single JSON object per line, making the log
machine-parseable for tests, monitoring, and post-hoc analysis. Use ev() to
write structured events with a discriminating "type" field.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_MAX_BYTES = 5_000_000
"""Rotation threshold for the file handler (5 MB)."""

LOG_BACKUP_COUNT = 3
"""Rotated files kept beyond the active one."""


class JsonFormatter(logging.Formatter):
    """Format a LogRecord as one JSON line; an `event` extra dict is merged in.

    Envelope keys (ts/level/logger/msg/exc) take precedence over same-named
    event fields, so a colliding field can never corrupt the envelope that
    consumers filter on.
    """

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = dict(getattr(record, "event", None) or {})
        payload.update(
            {
                "ts": round(time.time(), 3),
                "level": record.levelname,
                "logger": record.name,
                "msg": record.getMessage(),
            }
        )
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(logfile: Path | None = None, level: int = logging.INFO) -> None:
    """Install JSON handlers on the root logger (stderr + optional file)."""
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    fmt = JsonFormatter()
    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(fmt)
    root.addHandler(stream)
    if logfile is not None:
        logfile.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            logfile,
            maxBytes=LOG_MAX_BYTES,
            backupCount=LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)


def prune_log_dir(directory: Path, keep: int = 50, pattern: str = "run_once-*.jsonl") -> int:
    """Delete the oldest per-run log files beyond ``keep``; return the count removed."""
    if not directory.is_dir():
        return 0
    files = sorted(
        (p for p in directory.glob(pattern) if p.is_file()),
        key=lambda p: p.stat().st_mtime,
    )
    removed = 0
    for stale in files[: max(0, len(files) - keep)]:
        try:
            stale.unlink()
            removed += 1
        except OSError:
            continue
    return removed


def ev(logger: logging.Logger, event_type: str, **fields: object) -> None:
    """Log a structured event, e.g. ev(log, "tool.started", tool_name="read_file").

    event_type is authoritative: a `type` keyword cannot override it.
    """
    fields.pop("type", None)
    logger.info(event_type, extra={"event": {"type": event_type, **fields}})
