"""Structured logging: one JSON object per line on stdout."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

LOGGER_NAME = "workshop_worker"


class JsonFormatter(logging.Formatter):
    """Format a log record as one JSON line: ts, level, logger, msg and any extra fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update(fields)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(level: str = "INFO") -> None:
    """Send every log record (ours and libraries') to stdout as JSON lines."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    # httpx logs every request at INFO; with a 2 s heartbeat that drowns everything else.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


_log = logging.getLogger(LOGGER_NAME)


def log(level: int, msg: str, **fields: Any) -> None:
    """Log `msg` with structured `fields` (they become top-level keys of the JSON line)."""
    _log.log(level, msg, extra={"fields": fields})


def info(msg: str, **fields: Any) -> None:
    """Log at INFO with structured fields."""
    log(logging.INFO, msg, **fields)


def warning(msg: str, **fields: Any) -> None:
    """Log at WARNING with structured fields."""
    log(logging.WARNING, msg, **fields)


def error(msg: str, **fields: Any) -> None:
    """Log at ERROR with structured fields."""
    log(logging.ERROR, msg, **fields)
