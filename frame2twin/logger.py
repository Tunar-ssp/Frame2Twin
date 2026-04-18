import logging
import os
import sys

def get_logger(name="Frame2Twin", log_dir=None):
    """
    Returns a configured logger that outputs to both console and a file.
    Console receives INFO and above.
    File receives DEBUG and above.
    """
    logger = logging.getLogger(name)
    
    # Avoid adding handlers multiple times if instantiated multiple times
    if logger.hasHandlers():
        return logger

    logger.setLevel(logging.DEBUG)
    
    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-7s | [%(name)s] %(message)s',
        datefmt='%H:%M:%S'
    )

    # Console Handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File Handler
    if log_dir is None:
        log_dir = os.path.dirname(os.path.abspath(__file__))
    
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "frame2twin.log")
    
    fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger

# Global instance for easy import
log = get_logger()
