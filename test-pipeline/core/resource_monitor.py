"""
VRAM, RAM, GPU utilization monitor — runs as a daemon thread.

Polls GPU memory/utilization/temperature/power and system RAM at a
configurable interval. Fires callbacks when headroom is violated.
Logs history to CSV and supports JSON snapshots for debugging.

pynvml is initialized ONCE on first use (not per-poll).
"""

import csv
import gc
import json
import os
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from utils.logging_setup import get_logger

log = get_logger("resource_monitor")

# ─── NVML singleton ──────────────────────────────────────────────────────────

_HAS_PYNVML = False
_NVML_INITIALIZED = False
_NVML_LOCK = threading.Lock()

try:
    import pynvml
    _HAS_PYNVML = True
except ImportError:
    pass

_HAS_PSUTIL = False
try:
    import psutil
    _HAS_PSUTIL = True
except ImportError:
    pass


def _ensure_nvml():
    """Initialize pynvml exactly once (thread-safe)."""
    global _NVML_INITIALIZED
    if not _HAS_PYNVML or _NVML_INITIALIZED:
        return
    with _NVML_LOCK:
        if not _NVML_INITIALIZED:
            try:
                pynvml.nvmlInit()
                _NVML_INITIALIZED = True
            except Exception:
                pass


def _nvml_handle(device_index: int = 0):
    """Get NVML device handle."""
    _ensure_nvml()
    if not _NVML_INITIALIZED:
        return None
    try:
        return pynvml.nvmlDeviceGetHandleByIndex(device_index)
    except Exception:
        return None


# ─── Public query functions ──────────────────────────────────────────────────

def get_gpu_free_mb(device_index: int = 0) -> float:
    """Return free GPU memory in MB."""
    handle = _nvml_handle(device_index)
    if handle:
        try:
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return info.free / (1024 * 1024)
        except Exception:
            pass

    # Fallback: parse nvidia-smi
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free",
             "--format=csv,nounits,noheader", f"--id={device_index}"],
            capture_output=True, text=True, timeout=5,
        )
        return float(result.stdout.strip())
    except Exception:
        return float("inf")


def get_gpu_used_mb(device_index: int = 0) -> float:
    """Return used GPU memory in MB."""
    handle = _nvml_handle(device_index)
    if handle:
        try:
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return info.used / (1024 * 1024)
        except Exception:
            pass
    return 0.0


def get_gpu_total_mb(device_index: int = 0) -> float:
    """Return total GPU memory in MB."""
    handle = _nvml_handle(device_index)
    if handle:
        try:
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return info.total / (1024 * 1024)
        except Exception:
            pass
    return 8192.0  # assume 8GB if can't detect


def get_gpu_utilization(device_index: int = 0) -> float:
    """Return GPU compute utilization (0-100%)."""
    handle = _nvml_handle(device_index)
    if handle:
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            return float(util.gpu)
        except Exception:
            pass
    return 0.0


def get_gpu_temperature(device_index: int = 0) -> float:
    """Return GPU temperature in °C."""
    handle = _nvml_handle(device_index)
    if handle:
        try:
            return float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
        except Exception:
            pass
    return 0.0


def get_gpu_power_watts(device_index: int = 0) -> float:
    """Return GPU power draw in watts."""
    handle = _nvml_handle(device_index)
    if handle:
        try:
            return pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # mW → W
        except Exception:
            pass
    return 0.0


def get_gpu_name(device_index: int = 0) -> str:
    """Return GPU name string."""
    handle = _nvml_handle(device_index)
    if handle:
        try:
            name = pynvml.nvmlDeviceGetName(handle)
            return name.decode() if isinstance(name, bytes) else str(name)
        except Exception:
            pass
    return "Unknown GPU"


def get_ram_free_mb() -> float:
    """Return free system RAM in MB."""
    if _HAS_PSUTIL:
        mem = psutil.virtual_memory()
        return mem.available / (1024 * 1024)
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024
    except Exception:
        pass
    return float("inf")


def get_ram_total_mb() -> float:
    """Return total system RAM in MB."""
    if _HAS_PSUTIL:
        return psutil.virtual_memory().total / (1024 * 1024)
    return 16384.0


def get_cpu_percent() -> float:
    """Return CPU utilization (0-100%, all cores)."""
    if _HAS_PSUTIL:
        return psutil.cpu_percent(interval=0)
    return 0.0


def get_disk_free_mb(path: str = ".") -> float:
    """Return free disk space in MB for the given path."""
    try:
        stat = os.statvfs(path)
        return (stat.f_bavail * stat.f_frsize) / (1024 * 1024)
    except Exception:
        return float("inf")


# ─── ResourceMonitor class ───────────────────────────────────────────────────

class ResourceMonitor:
    """
    Background thread that polls GPU/RAM/disk every N seconds.

    Features:
    - Fires callbacks when resources drop below configured headroom
    - Writes full usage history to CSV for post-mortem analysis
    - Supports JSON snapshot dumps at any point
    - Tracks peak VRAM/RAM/GPU utilization
    - GPU temperature throttle warning (>85°C)
    """

    def __init__(
        self,
        vram_headroom_mb: int = 512,
        ram_headroom_mb: int = 1024,
        poll_interval_sec: float = 2.0,
        log_dir: Optional[str] = None,
        gpu_index: int = 0,
        on_vram_critical: Optional[Callable] = None,
        on_ram_critical: Optional[Callable] = None,
    ):
        self.vram_headroom = vram_headroom_mb
        self.ram_headroom = ram_headroom_mb
        self.poll_sec = poll_interval_sec
        self.gpu_index = gpu_index

        self._on_vram_critical = on_vram_critical or self._default_vram_handler
        self._on_ram_critical = on_ram_critical or self._default_ram_handler

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._log_dir = log_dir

        # Stats tracking
        self.peak_vram_used_mb = 0.0
        self.peak_ram_used_mb = 0.0
        self.peak_gpu_util = 0.0
        self.peak_gpu_temp = 0.0
        self._vram_critical_count = 0
        self._ram_critical_count = 0

        # CSV log
        self._csv_path = None
        self._csv_file = None
        self._csv_writer = None

    def start(self):
        """Start the monitoring thread."""
        if self._running:
            return
        self._running = True

        # Initialize NVML once
        _ensure_nvml()

        # Log GPU info
        gpu_name = get_gpu_name(self.gpu_index)
        gpu_total = get_gpu_total_mb(self.gpu_index)
        gpu_free = get_gpu_free_mb(self.gpu_index)
        log.info(f"GPU: {gpu_name} ({gpu_total:.0f}MB total, {gpu_free:.0f}MB free)")

        if self._log_dir:
            log_path = Path(self._log_dir)
            log_path.mkdir(parents=True, exist_ok=True)
            self._csv_path = log_path / "resource_log.csv"
            self._csv_file = open(self._csv_path, "w", newline="")
            self._csv_writer = csv.writer(self._csv_file)
            self._csv_writer.writerow([
                "timestamp", "elapsed_sec",
                "vram_free_mb", "vram_used_mb", "vram_total_mb",
                "ram_free_mb", "ram_used_mb",
                "gpu_util_pct", "gpu_temp_c", "gpu_power_w",
                "cpu_util_pct", "disk_free_mb",
            ])

        self._start_time = time.time()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        log.info(
            f"ResourceMonitor started: VRAM headroom={self.vram_headroom}MB, "
            f"RAM headroom={self.ram_headroom}MB, poll={self.poll_sec}s"
        )

    def stop(self):
        """Stop the monitoring thread."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=self.poll_sec + 1)
        if self._csv_file:
            self._csv_file.close()
            self._csv_file = None

        log.info(
            f"ResourceMonitor stopped. "
            f"Peak VRAM: {self.peak_vram_used_mb:.0f}MB, "
            f"Peak RAM: {self.peak_ram_used_mb:.0f}MB, "
            f"Peak GPU util: {self.peak_gpu_util:.0f}%, "
            f"Peak GPU temp: {self.peak_gpu_temp:.0f}°C, "
            f"VRAM critical events: {self._vram_critical_count}"
        )

    def get_snapshot(self) -> dict:
        """Get current resource state as a dictionary."""
        vram_free = get_gpu_free_mb(self.gpu_index)
        vram_total = get_gpu_total_mb(self.gpu_index)
        ram_free = get_ram_free_mb()
        ram_total = get_ram_total_mb()
        return {
            "vram_free_mb": round(vram_free, 1),
            "vram_used_mb": round(vram_total - vram_free, 1),
            "vram_total_mb": round(vram_total, 1),
            "vram_pct": round((vram_total - vram_free) / max(vram_total, 1) * 100, 1),
            "ram_free_mb": round(ram_free, 1),
            "ram_used_mb": round(ram_total - ram_free, 1),
            "ram_total_mb": round(ram_total, 1),
            "gpu_util_pct": get_gpu_utilization(self.gpu_index),
            "gpu_temp_c": get_gpu_temperature(self.gpu_index),
            "gpu_power_w": get_gpu_power_watts(self.gpu_index),
            "cpu_util_pct": get_cpu_percent(),
            "peak_vram_mb": round(self.peak_vram_used_mb, 1),
            "peak_ram_mb": round(self.peak_ram_used_mb, 1),
        }

    def dump_snapshot(self, label: str = ""):
        """Log a JSON snapshot (useful for debugging specific pipeline stages)."""
        snap = self.get_snapshot()
        snap["label"] = label
        snap["timestamp"] = time.time()
        log.info(f"RESOURCE SNAPSHOT [{label}]: {json.dumps(snap)}")

        if self._log_dir:
            snap_path = Path(self._log_dir) / "resource_snapshots.jsonl"
            with open(snap_path, "a") as f:
                f.write(json.dumps(snap) + "\n")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()

    # --- internals ---

    def _poll_loop(self):
        while self._running:
            try:
                vram_free = get_gpu_free_mb(self.gpu_index)
                vram_total = get_gpu_total_mb(self.gpu_index)
                ram_free = get_ram_free_mb()
                ram_total = get_ram_total_mb()
                gpu_util = get_gpu_utilization(self.gpu_index)
                gpu_temp = get_gpu_temperature(self.gpu_index)
                gpu_power = get_gpu_power_watts(self.gpu_index)
                cpu_util = get_cpu_percent()

                vram_used = vram_total - vram_free
                ram_used = ram_total - ram_free

                self.peak_vram_used_mb = max(self.peak_vram_used_mb, vram_used)
                self.peak_ram_used_mb = max(self.peak_ram_used_mb, ram_used)
                self.peak_gpu_util = max(self.peak_gpu_util, gpu_util)
                self.peak_gpu_temp = max(self.peak_gpu_temp, gpu_temp)

                # CSV log
                if self._csv_writer:
                    elapsed = time.time() - self._start_time
                    disk_free = get_disk_free_mb()
                    self._csv_writer.writerow([
                        f"{time.time():.2f}", f"{elapsed:.1f}",
                        f"{vram_free:.0f}", f"{vram_used:.0f}", f"{vram_total:.0f}",
                        f"{ram_free:.0f}", f"{ram_used:.0f}",
                        f"{gpu_util:.0f}", f"{gpu_temp:.0f}", f"{gpu_power:.0f}",
                        f"{cpu_util:.0f}", f"{disk_free:.0f}",
                    ])
                    self._csv_file.flush()

                # Temperature throttle warning
                if gpu_temp > 85:
                    log.warning(f"GPU temperature {gpu_temp}°C — throttling likely!")

                # VRAM critical
                if vram_free < self.vram_headroom:
                    self._vram_critical_count += 1
                    log.critical(
                        f"VRAM CRITICAL: {vram_free:.0f}MB free "
                        f"(need {self.vram_headroom}MB) "
                        f"[event #{self._vram_critical_count}]"
                    )
                    self._on_vram_critical()

                # RAM critical
                if ram_free < self.ram_headroom:
                    self._ram_critical_count += 1
                    log.critical(f"RAM CRITICAL: {ram_free:.0f}MB free (need {self.ram_headroom}MB)")
                    self._on_ram_critical()

            except Exception as e:
                log.debug(f"Monitor poll error: {e}")

            time.sleep(self.poll_sec)

    @staticmethod
    def _default_vram_handler():
        """Emergency VRAM cleanup."""
        try:
            import torch
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        except Exception:
            pass
        gc.collect()

    @staticmethod
    def _default_ram_handler():
        """Emergency RAM cleanup."""
        gc.collect()
