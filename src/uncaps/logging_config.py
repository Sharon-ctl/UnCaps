"""Structured logging setup with automatic secret redaction."""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

_NOISY_LOGGERS = (
    "discord.http",
    "discord.gateway",
    "discord.client",
    "httpx",
    "httpcore",
)


def _redact(text: str, secrets: tuple[str, ...]) -> str:
    if not secrets or not text:
        return text
    result = text
    for secret in secrets:
        if secret and secret in result:
            result = result.replace(secret, "[REDACTED]")
    return result


class _RedactingConsoleFormatter(logging.Formatter):
    def __init__(self, secrets: tuple[str, ...]) -> None:
        super().__init__(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        self._secrets = secrets

    def format(self, record: logging.LogRecord) -> str:
        return _redact(super().format(record), self._secrets)


class _RedactingJsonFormatter(logging.Formatter):
    def __init__(self, secrets: tuple[str, ...]) -> None:
        super().__init__()
        self._secrets = secrets

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": _redact(record.getMessage(), self._secrets),
        }
        if record.exc_info:
            payload["exception"] = _redact(self.formatException(record.exc_info), self._secrets)
        for key in ("provider", "model", "status_code", "latency_ms", "guild_id", "channel_id", "user_id"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(
    level: str = "INFO",
    log_format: str = "console",
    secrets: Iterable[str] = (),
) -> None:
    """Configure root logging with optional JSON output and secret redaction."""
    secret_tuple = tuple(sorted({s for s in secrets if s and len(s) >= 6}, key=len, reverse=True))
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    if log_format.lower() == "json":
        handler.setFormatter(_RedactingJsonFormatter(secret_tuple))
    else:
        handler.setFormatter(_RedactingConsoleFormatter(secret_tuple))

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(numeric_level)
    root.addHandler(handler)

    if numeric_level > logging.DEBUG:
        for name in _NOISY_LOGGERS:
            logging.getLogger(name).setLevel(logging.WARNING)
