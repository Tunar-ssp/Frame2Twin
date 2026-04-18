"""
GPU & System Resource Management.

Provides VRAM monitoring, automatic cleanup, and hardware capability detection.
Designed for 8GB VRAM GPUs (RTX 4060) but adapts to any hardware.
"""

import gc
import os
import torch
import psutil

from . import config
from .logger import log


class VRAMWatchdog:
    """
    Monitors GPU VRAM usage and triggers cleanup when threshold is exceeded.
    Prevents OOM crashes by proactively freeing memory.
    """

    def __init__(self, threshold=None):
        self.threshold = threshold or config.VRAM_WATCHDOG_THRESHOLD
        self.device = torch.cuda.current_device() if torch.cuda.is_available() else None

        if self.device is not None:
            props = torch.cuda.get_device_properties(self.device)
            log.info(f"[GPU] Watchdog initialized on {props.name} "
                     f"({props.total_memory / 1024**3:.1f} GB, threshold: {self.threshold * 100:.0f}%)")
        else:
            log.warning("[GPU] No CUDA device. Watchdog disabled.")

    def get_vram_usage(self):
        """Returns current VRAM usage as a fraction [0.0, 1.0]."""
        if self.device is None:
            return 0.0
        allocated = torch.cuda.memory_allocated(self.device)
        total = torch.cuda.get_device_properties(self.device).total_memory
        return allocated / total if total > 0 else 0.0

    def get_vram_mb(self):
        """Returns (allocated_mb, total_mb) tuple."""
        if self.device is None:
            return 0.0, 0.0
        allocated = torch.cuda.memory_allocated(self.device) / (1024 ** 2)
        total = torch.cuda.get_device_properties(self.device).total_memory / (1024 ** 2)
        return allocated, total

    def check_and_clean(self, force=False):
        """Check VRAM usage and trigger cleanup if threshold exceeded."""
        usage = self.get_vram_usage()

        if force or usage > self.threshold:
            if not force:
                alloc, total = self.get_vram_mb()
                log.warning(f"[GPU] High VRAM: {alloc:.0f}/{total:.0f} MB ({usage * 100:.1f}%). Cleaning...")

            torch.cuda.empty_cache()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            new_usage = self.get_vram_usage()
            if not force:
                new_alloc, total = self.get_vram_mb()
                log.info(f"[GPU] Cleanup done: {new_alloc:.0f}/{total:.0f} MB ({new_usage * 100:.1f}%)")

        return usage

    def log_status(self):
        """Log current GPU + system RAM status."""
        if self.device is not None:
            alloc, total = self.get_vram_mb()
            log.info(f"[GPU] VRAM: {alloc:.0f}/{total:.0f} MB ({self.get_vram_usage() * 100:.1f}%)"
                     f" | RAM: {psutil.virtual_memory().percent:.1f}%")
        else:
            log.info(f"[GPU] No GPU | RAM: {psutil.virtual_memory().percent:.1f}%")


def flush_vram():
    """Thorough GPU memory cleanup."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def get_system_info():
    """Return a dict of system hardware capabilities."""
    info = {
        "cpu_count": os.cpu_count(),
        "ram_total_gb": psutil.virtual_memory().total / (1024 ** 3),
        "ram_available_gb": psutil.virtual_memory().available / (1024 ** 3),
        "gpu_available": torch.cuda.is_available(),
    }

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_vram_gb"] = props.total_memory / (1024 ** 3)
        info["gpu_compute_capability"] = f"{props.major}.{props.minor}"

    return info
