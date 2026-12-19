"""!
@file logging.py
@brief Structured logging setup.
@details
Log records carry optional structured fields passed through ``extra={"data": {...}}``.
In JSON mode every record is emitted as one JSON object per line, which makes
retrieval and generation stages easy to grep or ship to a log aggregator.
@author nitya
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime

_CONFIGURED = False


class JsonFormatter(logging.Formatter):
    """! @brief Formats each record as one JSON object per line, merging the structured "data" fields."""

    def format(self, record: logging.LogRecord) -> str:
        """!
        @brief Serialise a record to JSON.
        @param record The log record; an optional dict in record.data is merged into the payload.
        @return JSON string with ts, level, logger, message, the data fields and any exception text.
        """
        payload = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        data = getattr(record, "data", None)
        if isinstance(data, dict):
            payload.update(data)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class KeyValueFormatter(logging.Formatter):
    """! @brief Human-readable formatter that appends the structured "data" fields as key=value pairs."""

    def format(self, record: logging.LogRecord) -> str:
        """!
        @brief Format a record as text, followed by " | key=value ..." when it carries data.
        @param record The log record.
        @return The formatted line.
        """
        base = super().format(record)
        data = getattr(record, "data", None)
        if isinstance(data, dict) and data:
            fields = " ".join(f"{key}={value}" for key, value in data.items())
            return f"{base} | {fields}"
        return base


def configure_logging(level: str = "INFO", json_logs: bool = False) -> None:
    """!
    @brief Configure the root logger once (idempotent).
    @details Logs go to stdout; chatty third-party loggers are capped at WARNING.
    @param level Root log level name, e.g. "INFO".
    @param json_logs True for JSON lines, False for the key=value text format.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return
    handler = logging.StreamHandler(sys.stdout)
    if json_logs:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(KeyValueFormatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())
    for noisy in ("httpx", "httpcore", "urllib3", "sentence_transformers", "filelock", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """!
    @brief Return a named logger.
    @param name Logger name, usually __name__.
    @return The logging.Logger for that name.
    """
    return logging.getLogger(name)
