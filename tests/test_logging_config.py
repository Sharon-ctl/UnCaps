from __future__ import annotations

import json
import logging

from uncaps.logging_config import _RedactingConsoleFormatter, _RedactingJsonFormatter


def test_console_formatter_redacts_secrets() -> None:
    fmt = _RedactingConsoleFormatter(("super-secret-token-123",))
    record = logging.LogRecord(
        name="uncaps.test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Failed using token %s",
        args=("super-secret-token-123",),
        exc_info=None,
    )
    output = fmt.format(record)
    assert "super-secret-token-123" not in output
    assert "[REDACTED]" in output


def test_json_formatter_redacts_secrets_and_emits_valid_json() -> None:
    fmt = _RedactingJsonFormatter(("api-key-99999",))
    record = logging.LogRecord(
        name="uncaps.providers",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Key was api-key-99999",
        args=(),
        exc_info=None,
    )
    record.provider = "cerebras"
    record.latency_ms = 123
    parsed = json.loads(fmt.format(record))
    assert parsed["message"] == "Key was [REDACTED]"
    assert parsed["provider"] == "cerebras"
    assert parsed["latency_ms"] == 123
