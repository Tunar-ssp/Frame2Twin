import torch
import gc
import psutil
import os
from . import config

class VRAMWatchdog:
    """
    Utility to monitor and manage VRAM on 8GB GPUs (RTX 4060).
    Aggressively clears cache and triggers garbage collection to prevent OOM.
    """
    def __init__(self, threshold=config.VRAM_WATCHDOG_THRESHOLD):
        self.threshold = threshold
        self.device = torch.cuda.current_device() if torch.cuda.is_available() else None
        print(f"[GPU] Watchdog initialized. Threshold: {self.threshold * 100}%")

    def get_vram_usage(self):
        """Returns current VRAM usage fraction."""
        if self.device is None:
            return 0.0
        
        # Using torch's memory stats
        allocated = torch.cuda.memory_allocated(self.device)
        total = torch.cuda.get_device_properties(self.device).total_memory
        return allocated / total

    def check_and_clean(self, force=False):
        """Checks if usage exceeds threshold and triggers cleanup."""
        usage = self.get_vram_usage()
        
        if force or usage > self.threshold:
            if not force:
                print(f"[GPU] WARNING: High VRAM usage detected ({usage * 100:.1f}%). Cleaning up...")
            
            # 1. Clear torch internal cache
            torch.cuda.empty_cache()
            
            # 2. Python garbage collection
            gc.collect()
            
            # 3. Synchronize device
            torch.cuda.synchronize()
            
            new_usage = self.get_vram_usage()
            if not force:
                print(f"[GPU] Cleanup complete. VRAM: {new_usage * 100:.1f}%")
        
        return usage

    def log_status(self):
        """Standard logging for the pipeline status."""
        usage = self.get_vram_usage()
        # System RAM too
        ram = psutil.virtual_memory().percent
        print(f"[GPU] VRAM: {usage * 100:.1f}% | RAM: {ram:.1f}%")

def flush_vram():
    """Alias for thorough cleanup."""
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

class SubBatcher:
    """
    Helper for DA3 inference to handle sub-batching 
    and avoid memory spikes.
    """
    def __init__(self, full_batch_size):
        self.full_batch_size = full_batch_size
        self.sub_size = config.SUB_BATCH_SIZE
        
    def get_ranges(self):
        for i in range(0, self.full_batch_size, self.sub_size):
            yield (i, min(i + self.sub_size, self.full_batch_size))
