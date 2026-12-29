"""Logging configuration for Find Merkato AI."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional


def get_logger(
    name: str,
    log_file: Optional[Path | str] = None,
    level: Optional[str] = None,
) -> logging.Logger:
    """Create or retrieve a configured logger instance.

    Args:
        name: Logger name, typically ``__name__``.
        log_file: Optional path to a log file. Parent directories are created automatically.
        level: Optional logging level string (e.g. ``"INFO"``, ``"DEBUG"``).
            Defaults to the ``LOG_LEVEL`` environment variable or ``"INFO"``.

    Returns:
        Configured ``logging.Logger`` instance.
    """
    resolved_level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    resolved_level = getattr(logging, resolved_level_name, logging.INFO)

    logger = logging.getLogger(name)
    logger.setLevel(resolved_level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not logger.handlers:
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(resolved_level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        existing_file_paths = {
            Path(h.baseFilename).resolve()
            for h in logger.handlers
            if isinstance(h, logging.FileHandler)
        }
        if log_path.resolve() not in existing_file_paths:
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setLevel(resolved_level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    logger.propagate = False
    return logger
