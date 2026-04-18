import cv2
import os
import glob
from . import config
from .logger import log


def _resize_preserve_aspect(frame, max_dim):
    """Resize so the longest edge equals max_dim, preserving aspect ratio."""
    h, w = frame.shape[:2]
    if max(h, w) <= max_dim:
        return frame
    if w >= h:
        new_w = max_dim
        new_h = int(h * max_dim / w)
    else:
        new_h = max_dim
        new_w = int(w * max_dim / h)
    # Ensure even dimensions for video codec compatibility
    new_w = new_w if new_w % 2 == 0 else new_w + 1
    new_h = new_h if new_h % 2 == 0 else new_h + 1
    return cv2.resize(frame, (new_w, new_h))


class InputStreamer:
    """
    Modular Input Orchestrator.
    Generates a unified stream of frames regardless of whether the source 
    is a Webcam (Live), an MP4 (Video), or a directory of photos (Unstructured).
    """
    def __init__(self, source):
        self.source = source
        self.mode = self._determine_mode(source)
        self.cap = None
        self.photo_list = []
        self.photo_idx = 0

        log.info(f"[Streamer] Initialized in Mode: {self.mode.upper()}")
        
        if self.mode == "live" or self.mode == "video":
            self.cap = cv2.VideoCapture(source)
            if not self.cap.isOpened():
                raise ValueError(f"Failed to open video source: {source}")
        elif self.mode == "photo":
            exts = ('*.jpg', '*.jpeg', '*.png')
            for ext in exts:
                self.photo_list.extend(glob.glob(os.path.join(source, ext)))
                self.photo_list.extend(glob.glob(os.path.join(source, ext.upper())))
            self.photo_list.sort()
            
            if not self.photo_list:
                raise ValueError(f"No valid photos found in directory: {source}")

    def _determine_mode(self, source):
        """Auto-detects the input modality"""
        if isinstance(source, int) or str(source).isdigit():
            return "live"
        elif os.path.isfile(source) and str(source).lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
            return "video"
        elif os.path.isdir(source):
            return "photo"
        else:
            raise ValueError(f"Unknown source type: {source}")

    def get_stream(self, start_frame=0):
        """Generator that yields formatted (ID, RGB_Image) tuples respecting TARGET_FPS."""
        frame_id = 0
        
        if self.mode in ["live", "video"]:
            try:
                if self.mode == "video":
                    native_fps = self.cap.get(cv2.CAP_PROP_FPS)
                    if native_fps <= 0: native_fps = 30
                    target_fps = config.TARGET_FPS
                    skip_frames = max(1, int(native_fps / target_fps))
                    log.info(f"[Streamer] Video FPS: {native_fps:.1f}. Target: {target_fps}. Processing 1 in {skip_frames} frames.")
                    
                    raw_frame_count = 0
                    while True:
                        ret, frame = self.cap.read()
                        if not ret: break
                        
                        if raw_frame_count % skip_frames == 0:
                            if frame_id >= start_frame:
                                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                frame_resized = _resize_preserve_aspect(frame_rgb, config.MAX_IMAGE_DIM)
                                yield frame_id, frame_resized
                            frame_id += 1
                            
                        raw_frame_count += 1
                        
                elif self.mode == "live":
                    import time
                    frame_interval_sec = 1.0 / config.TARGET_FPS
                    last_frame_time = time.time() - frame_interval_sec
                    
                    log.info(f"[Streamer] Live input throttled to {config.TARGET_FPS} FPS.")
                    while True:
                        ret, frame = self.cap.read()
                        if not ret: break
                        
                        current_time = time.time()
                        if current_time - last_frame_time >= frame_interval_sec:
                            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            frame_resized = _resize_preserve_aspect(frame_rgb, config.MAX_IMAGE_DIM)
                            yield frame_id, frame_resized
                            frame_id += 1
                            last_frame_time = current_time
            finally:
                if self.cap is not None:
                    self.cap.release()
                    log.info("[Streamer] Camera/Video resource released.")
            
        elif self.mode == "photo":
            for path in self.photo_list:
                if frame_id < start_frame:
                    frame_id += 1
                    continue
                    
                frame = cv2.imread(path)
                if frame is None: continue
                    
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_resized = _resize_preserve_aspect(frame_rgb, config.MAX_IMAGE_DIM)
                
                yield frame_id, frame_resized
                frame_id += 1
