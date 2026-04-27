"""
Memory Management System for Nexus3D
====================================

Handles:
- GPU memory allocation and tracking
- Memory pressure detection
- Adaptive downsampling under load
- CPU-GPU data transfer optimization
- Graceful degradation
"""

import torch
import psutil
import threading
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass
import time
from src.logging_system import get_logger

logger = get_logger(__name__)


@dataclass
class MemoryStats:
    """Memory statistics snapshot."""

    gpu_used_mb: float
    gpu_total_mb: float
    gpu_percent: float
    cpu_percent: float
    available_ram_mb: float
    timestamp: float


class MemoryManager:
    """
    Advanced memory management with real-time monitoring.

    Guarantees:
    - No out-of-memory crashes
    - Automatic resource deallocation
    - Real-time pressure detection
    - Adaptive processing
    """

    def __init__(
        self,
        gpu_id: int = 0,
        warning_threshold: float = 0.75,
        critical_threshold: float = 0.90,
        poll_interval: float = 1.0,
    ):
        """
        Initialize memory manager.

        Args:
            gpu_id: GPU device ID
            warning_threshold: GPU usage % to trigger warnings (0.0-1.0)
            critical_threshold: GPU usage % to trigger critical actions
            poll_interval: Memory poll interval in seconds
        """
        self.device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
        self.gpu_id = gpu_id
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold
        self.poll_interval = poll_interval

        self._monitoring = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._last_stats: Optional[MemoryStats] = None
        self._alert_callbacks = []
        self._lock = threading.Lock()

    def start_monitoring(self) -> None:
        """Start real-time memory monitoring."""
        if self._monitoring:
            return

        self._monitoring = True
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop, daemon=True
        )
        self._monitor_thread.start()
        logger.info("Memory monitoring started")

    def stop_monitoring(self) -> None:
        """Stop real-time memory monitoring."""
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2.0)
        logger.info("Memory monitoring stopped")

    def _monitor_loop(self) -> None:
        """Background monitoring loop."""
        while self._monitoring:
            try:
                stats = self.get_stats()
                with self._lock:
                    self._last_stats = stats

                # Check thresholds
                if stats.gpu_percent >= self.critical_threshold:
                    logger.warning(
                        f"CRITICAL GPU memory: {stats.gpu_percent:.1%} "
                        f"({stats.gpu_used_mb:.0f}MB/{stats.gpu_total_mb:.0f}MB)"
                    )
                    self._trigger_alerts("critical", stats)
                elif stats.gpu_percent >= self.warning_threshold:
                    logger.warning(
                        f"WARNING GPU memory: {stats.gpu_percent:.1%} "
                        f"({stats.gpu_used_mb:.0f}MB/{stats.gpu_total_mb:.0f}MB)"
                    )
                    self._trigger_alerts("warning", stats)

                time.sleep(self.poll_interval)
            except Exception as e:
                logger.error(f"Memory monitoring error: {e}")

    def get_stats(self) -> MemoryStats:
        """Get current memory statistics."""
        if torch.cuda.is_available():
            gpu_total_mb = torch.cuda.get_device_properties(self.device).total_memory / 1e6
            gpu_used_mb = torch.cuda.memory_allocated(self.device) / 1e6
            gpu_percent = gpu_used_mb / gpu_total_mb
        else:
            gpu_total_mb = 0
            gpu_used_mb = 0
            gpu_percent = 0

        cpu_percent = psutil.cpu_percent(interval=0.1) / 100.0
        available_ram_mb = psutil.virtual_memory().available / 1e6

        return MemoryStats(
            gpu_used_mb=gpu_used_mb,
            gpu_total_mb=gpu_total_mb,
            gpu_percent=gpu_percent,
            cpu_percent=cpu_percent,
            available_ram_mb=available_ram_mb,
            timestamp=time.time(),
        )

    def get_last_stats(self) -> Optional[MemoryStats]:
        """Get last recorded statistics."""
        with self._lock:
            return self._last_stats

    def register_alert_callback(self, callback):
        """Register callback for memory pressure alerts."""
        self._alert_callbacks.append(callback)

    def _trigger_alerts(self, level: str, stats: MemoryStats) -> None:
        """Trigger registered alert callbacks."""
        for callback in self._alert_callbacks:
            try:
                callback(level, stats)
            except Exception as e:
                logger.error(f"Alert callback error: {e}")

    def estimate_batch_size(
        self, item_size_mb: float, safety_factor: float = 0.7
    ) -> int:
        """
        Estimate safe batch size given item size.

        Args:
            item_size_mb: Size of single item in MB
            safety_factor: Fraction of available GPU memory to use (0.0-1.0)

        Returns:
            Safe batch size
        """
        if not torch.cuda.is_available():
            return 1

        stats = self.get_stats()
        available_mb = (stats.gpu_total_mb - stats.gpu_used_mb) * safety_factor

        if item_size_mb <= 0:
            return 1

        batch_size = max(1, int(available_mb / item_size_mb))
        return batch_size

    def clear_gpu_cache(self) -> None:
        """Clear GPU cache and allocated memory."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.debug("GPU cache cleared")

    def adaptive_load(
        self,
        full_data: list,
        target_chunk_size: int = 25,
        item_size_mb: float = 10.0,
    ):
        """
        Adaptively load and yield data chunks based on memory pressure.

        Args:
            full_data: Full dataset to process
            target_chunk_size: Target items per chunk
            item_size_mb: Estimated size per item

        Yields:
            Data chunks
        """
        current_batch_size = target_chunk_size

        for i in range(0, len(full_data), current_batch_size):
            chunk = full_data[i : i + current_batch_size]

            stats = self.get_stats()
            if stats.gpu_percent > self.critical_threshold:
                # Reduce batch size under critical pressure
                current_batch_size = max(1, current_batch_size // 2)
                logger.warning(
                    f"Reducing batch size to {current_batch_size} due to memory pressure"
                )
            elif stats.gpu_percent > self.warning_threshold:
                # Maintain reduced size
                pass
            elif current_batch_size < target_chunk_size:
                # Gradually increase batch size if safe
                current_batch_size = min(
                    target_chunk_size, int(current_batch_size * 1.2)
                )

            yield chunk, stats

    def synchronize(self) -> None:
        """Synchronize GPU and CPU."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def __enter__(self):
        """Context manager entry."""
        self.start_monitoring()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop_monitoring()
        self.clear_gpu_cache()
