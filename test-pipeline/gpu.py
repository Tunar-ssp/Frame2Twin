import torch
import gc
import logging

logger = logging.getLogger("3D-Recon")

def clear_gpu():
    """Aggressively clear PyTorch CUDA cache and run garbage collection."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

def log_gpu(tag=""):
    """Log current VRAM usage statistics."""
    if not torch.cuda.is_available():
        return
        
    props = torch.cuda.get_device_properties(0)
    total = props.total_memory / (1024**3)
    reserved = torch.cuda.memory_reserved(0) / (1024**3)
    allocated = torch.cuda.memory_allocated(0) / (1024**3)
    free = total - reserved
    
    logger.info(
        f"{tag} VRAM [Total: {total:.1f}GB | Reserved: {reserved:.1f}GB | "
        f"Allocated: {allocated:.1f}GB | Free(Phys): {free:.1f}GB]"
    )

def vram_watchdog(threshold_pct):
    """
    Returns True if current memory usage is safe.
    Threshold_pct: Percentage of TOTAL VRAM reserved by PyTorch.
    """
    if not torch.cuda.is_available():
        return True
        
    props = torch.cuda.get_device_properties(0)
    total = props.total_memory
    reserved = torch.cuda.memory_reserved(0)
    
    usage_pct = (reserved / total) * 100
    if usage_pct > threshold_pct:
        logger.warning(f"VRAM Watchdog: High usage ({usage_pct:.1f}%)")
        clear_gpu()
        # Check again after clearing
        reserved = torch.cuda.memory_reserved(0)
        usage_pct = (reserved / total) * 100
        if usage_pct > threshold_pct:
            return False
            
    return True

def check_gpu_safe(min_free_gb=1.0):
    """Ensure there is at least X GB of physical VRAM free."""
    if not torch.cuda.is_available():
        return True
        
    props = torch.cuda.get_device_properties(0)
    total = props.total_memory / (1024**3)
    reserved = torch.cuda.memory_reserved(0) / (1024**3)
    free_phys = total - reserved
    
    return free_phys >= min_free_gb
