import time
import threading
import psutil
import torch
from utils.logger import logger
from config.settings import PipelineConfig

class HardwareMonitor:
    """
    Background monitor to watch system RAM and GPU VRAM.
    If thresholds are exceeded, it can force a cache clear.
    """
    def __init__(self):
        self._stop_event = threading.Event()
        self._thread = None
        
    def start(self):
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        logger.info("HardwareMonitor started.")
        
    def stop(self):
        if self._thread is not None:
            self._stop_event.set()
            self._thread.join()
            self._thread = None
            logger.info("HardwareMonitor stopped.")
            
    def check_memory_once(self, auto_flush=True):
        """
        Check memory manually and optionally flush cache if limits are breached.
        Returns (vram_percent, ram_percent)
        """
        # RAM
        ram_percent = psutil.virtual_memory().percent
        
        # VRAM
        vram_percent = 0.0
        if torch.cuda.is_available():
            # Returns (free, total) in bytes
            free_mem, total_mem = torch.cuda.mem_get_info()
            used_mem = total_mem - free_mem
            vram_percent = (used_mem / total_mem) * 100.0
            
        if auto_flush:
            self._handle_thresholds(vram_percent, ram_percent)
            
        return vram_percent, ram_percent
        
    def _handle_thresholds(self, vram_percent, ram_percent):
        cleared = False
        if vram_percent > PipelineConfig.VRAM_CRITICAL_PERCENT:
            logger.warning(f"CRITICAL: VRAM at {vram_percent:.1f}% (Limit: {PipelineConfig.VRAM_CRITICAL_PERCENT}%). Flushing CUDA cache.")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            cleared = True
            
        if ram_percent > PipelineConfig.RAM_CRITICAL_PERCENT:
            logger.warning(f"CRITICAL: RAM at {ram_percent:.1f}% (Limit: {PipelineConfig.RAM_CRITICAL_PERCENT}%). Triggering garbage collection.")
            import gc
            gc.collect()
            cleared = True
            
        if cleared:
            # Re-check after clearing
            if torch.cuda.is_available():
                free_mem, total_mem = torch.cuda.mem_get_info()
                new_vram = ((total_mem - free_mem) / total_mem) * 100.0
                logger.info(f"After flush: VRAM {new_vram:.1f}%")
            
    def _monitor_loop(self):
        while not self._stop_event.is_set():
            vram_p, ram_p = self.check_memory_once(auto_flush=True)
            # Log periodically if it's getting high, but not critical yet
            if vram_p > (PipelineConfig.VRAM_CRITICAL_PERCENT - 10.0) or ram_p > (PipelineConfig.RAM_CRITICAL_PERCENT - 10.0):
                logger.info(f"Memory approaching limits - VRAM: {vram_p:.1f}%, RAM: {ram_p:.1f}%")
                
            time.sleep(PipelineConfig.MONITOR_INTERVAL_SEC)
