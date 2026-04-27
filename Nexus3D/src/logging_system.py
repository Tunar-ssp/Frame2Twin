"""
Advanced Logging System for Nexus3D
====================================

Features:
- Multi-level structured logging
- File and console output
- Performance metrics tracking
- Error aggregation
- Thread-safe operations
"""

import logging
import logging.handlers
import os
import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any


class StructuredFormatter(logging.Formatter):
    """Structured JSON formatter for log entries."""

    def __init__(self, include_timestamp=True):
        super().__init__()
        self.include_timestamp = include_timestamp

    def format(self, record: logging.LogRecord) -> str:
        log_obj = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        if self.include_timestamp:
            log_obj["timestamp"] = datetime.utcnow().isoformat()

        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)

        if hasattr(record, "metrics"):
            log_obj["metrics"] = record.metrics

        return json.dumps(log_obj)


class PerformanceTracker:
    """Track performance metrics in real-time."""

    def __init__(self):
        self.metrics: Dict[str, Any] = {}
        self.lock = threading.Lock()

    def record(self, key: str, value: Any):
        """Record a metric."""
        with self.lock:
            self.metrics[key] = value

    def get_metrics(self) -> Dict[str, Any]:
        """Get all metrics."""
        with self.lock:
            return self.metrics.copy()

    def increment(self, key: str, amount: float = 1.0):
        """Increment a metric."""
        with self.lock:
            if key not in self.metrics:
                self.metrics[key] = 0
            self.metrics[key] += amount


_performance_tracker = PerformanceTracker()
_loggers: Dict[str, logging.Logger] = {}
_logger_lock = threading.Lock()


def setup_logging(
    log_dir: str = "logs",
    level: str = "INFO",
    include_file: bool = True,
) -> None:
    """
    Initialize logging system.

    Args:
        log_dir: Directory for log files
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        include_file: Whether to write to file
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    # Root logger configuration
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level))

    # Clear existing handlers
    root_logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, level))
    console_formatter = logging.Formatter(
        "[%(asctime)s] %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)

    # File handler (JSON structured logs)
    if include_file:
        log_file = os.path.join(
            log_dir, f"nexus3d_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )
        file_handler = logging.handlers.RotatingFileHandler(
            log_file, maxBytes=50 * 1024 * 1024, backupCount=5
        )
        file_handler.setLevel(getattr(logging, level))
        file_formatter = StructuredFormatter(include_timestamp=True)
        file_handler.setFormatter(file_formatter)
        root_logger.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance.

    Args:
        name: Logger name (typically module name)

    Returns:
        Configured logger instance
    """
    with _logger_lock:
        if name not in _loggers:
            logger = logging.getLogger(name)
            _loggers[name] = logger
        return _loggers[name]


def record_metric(key: str, value: Any) -> None:
    """Record performance metric."""
    _performance_tracker.record(key, value)


def increment_metric(key: str, amount: float = 1.0) -> None:
    """Increment performance metric."""
    _performance_tracker.increment(key, amount)


def get_metrics() -> Dict[str, Any]:
    """Get all recorded metrics."""
    return _performance_tracker.get_metrics()


def log_performance_summary(logger: logging.Logger) -> None:
    """Log performance summary."""
    metrics = get_metrics()
    logger.info(f"Performance Summary: {json.dumps(metrics, indent=2)}")
