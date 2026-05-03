"""
Structured logging for the reconstruction pipeline.

Two handlers:
  - Console: colored, short format
  - File: timestamped, full format with module/line info
"""

import logging
import sys
from pathlib import Path


_COLORS = {
    "DEBUG": "\033[36m",     # cyan
    "INFO": "\033[32m",      # green
    "WARNING": "\033[33m",   # yellow
    "ERROR": "\033[31m",     # red
    "CRITICAL": "\033[1;31m",  # bold red
}
_RESET = "\033[0m"


class _ColorFormatter(logging.Formatter):
    def format(self, record):
        color = _COLORS.get(record.levelname, "")
        record.levelname = f"{color}{record.levelname:<8}{_RESET}"
        return super().format(record)


def setup_logging(log_dir: str, level: str = "INFO") -> logging.Logger:
    """
    Create and return the pipeline root logger.

    Args:
        log_dir: Directory for the log file.
        level: Logging level string (DEBUG, INFO, WARNING, ERROR, CRITICAL).

    Returns:
        Configured root pipeline logger.
    """
    logger = logging.getLogger("pipeline")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()

    # --- Console handler ---
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG)
    cfmt = _ColorFormatter("%(levelname)s %(message)s")
    console.setFormatter(cfmt)
    logger.addHandler(console)

    # --- File handler ---
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_path / "pipeline.log", mode="a")
    fh.setLevel(logging.DEBUG)
    ffmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh.setFormatter(ffmt)
    logger.addHandler(fh)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Get a child logger under the pipeline root."""
    return logging.getLogger(f"pipeline.{name}")
