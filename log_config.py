"""Structured JSON logging configuration.

Sets up Python's ``logging`` module with a ``JsonFormatter`` that emits one
JSON object per log line.  Every record includes:
    timestamp  — ISO-8601 UTC
    level      — DEBUG | INFO | WARNING | ERROR | CRITICAL
    run_id     — populated when set via ``logging.LoggerAdapter``
    step       — current tool name or phase
    status     — success | failed | None
    duration_ms — milliseconds (when available)
    message    — human-readable message text

Log level is configurable via the ``LOG_LEVEL`` environment variable
(defaults to ``INFO``).
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from typing import Any


class JsonFormatter(logging.Formatter):
    """Format each log record as a single JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            # Optional structured extras (populated by agent_core / tools)
            "run_id": getattr(record, "run_id", None),
            "step": getattr(record, "step", None),
            "status": getattr(record, "status", None),
            "duration_ms": getattr(record, "duration_ms", None),
        }
        # Strip None values to keep output compact
        payload = {k: v for k, v in payload.items() if v is not None}

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload)


def setup_logging(level: str | None = None) -> None:
    """Configure the root logger with JSON formatting.

    Args:
        level: Override log level string (e.g. ``"DEBUG"``).  If ``None``,
               reads ``LOG_LEVEL`` environment variable, defaulting to
               ``"INFO"``.
    """
    log_level_str = level or os.environ.get("LOG_LEVEL", "INFO")
    log_level = getattr(logging, log_level_str.upper(), logging.INFO)

    root = logging.getLogger()
    root.setLevel(log_level)

    # Avoid duplicate handlers when called multiple times (e.g. in tests)
    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JsonFormatter())
        root.addHandler(handler)

    # Silence overly verbose third-party loggers
    for noisy in ("httpx", "httpcore", "urllib3", "googleapiclient"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
