"""Structured logging configuration for GD Analyzer.

Provides:
- **Console handler**: colored output with ``[HH:MM:SS] [LEVEL] [module] message``.
- **File handler**: JSON-formatted log entries to ``logs/session_{date}.log``.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import date, datetime
from pathlib import Path

# ── Log directory ────────────────────────────────────────────────────────────

_LOGS_DIR = Path(__file__).resolve().parent.parent / "logs"
_LOGS_DIR.mkdir(exist_ok=True)

# ── Color codes (ANSI) ──────────────────────────────────────────────────────

_COLORS = {
    "DEBUG": "\033[36m",     # Cyan
    "INFO": "\033[32m",      # Green
    "WARNING": "\033[33m",   # Yellow
    "ERROR": "\033[31m",     # Red
    "CRITICAL": "\033[1;31m",  # Bold Red
}
_RESET = "\033[0m"

# ── Custom formatters ────────────────────────────────────────────────────────


class ColoredConsoleFormatter(logging.Formatter):
    """Console formatter with ANSI colors and ``[HH:MM:SS] [LEVEL] [module]`` format."""

    def format(self, record: logging.LogRecord) -> str:
        color = _COLORS.get(record.levelname, "")
        ts = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
        msg = record.getMessage()
        return (
            f"{color}[{ts}] [{record.levelname:<8}] "
            f"[{record.name}]{_RESET} {msg}"
        )


class JSONFileFormatter(logging.Formatter):
    """File formatter that outputs one JSON object per line.

    Each entry includes ``timestamp``, ``level``, ``module``, ``message``,
    and an optional ``extra`` dict for structured data.
    """

    def format(self, record: logging.LogRecord) -> str:
        entry: dict = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "module": record.name,
            "message": record.getMessage(),
        }
        # Include exception info if present
        if record.exc_info and record.exc_info[1] is not None:
            entry["exception"] = self.formatException(record.exc_info)

        # Include any extra fields passed via logger.info("msg", extra={...})
        for key in ("extra",):
            val = getattr(record, key, None)
            if val is not None:
                entry[key] = val

        return json.dumps(entry, default=str)


# ── Singleton setup lock ─────────────────────────────────────────────────────

_configured = False


def _configure_root() -> None:
    """Configure the root logger with console + file handlers (once)."""
    global _configured  # noqa: PLW0603
    if _configured:
        return
    _configured = True

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    # ── Console handler ──────────────────────────────────────────────────
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(ColoredConsoleFormatter())
    root.addHandler(console)

    # ── File handler ─────────────────────────────────────────────────────
    log_file = _LOGS_DIR / f"session_{date.today().isoformat()}.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(JSONFileFormatter())
    root.addHandler(file_handler)


# ── Public API ───────────────────────────────────────────────────────────────


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger instance.

    On first call, sets up the root logger with colored console output
    and JSON file output.

    Args:
        name: Logger name, typically ``__name__`` of the calling module.
        level: Logging level (default: ``logging.INFO``).

    Returns:
        A ``logging.Logger`` ready to use.
    """
    _configure_root()
    logger = logging.getLogger(name)
    logger.setLevel(level)
    return logger
