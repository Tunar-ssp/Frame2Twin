import os
import json
from utils.logger import logger
from config.settings import PipelineConfig

class CheckpointManager:
    """
    Manages state to avoid re-running expensive operations (like COLMAP)
    if the input and settings haven't changed.
    """
    def __init__(self):
        self.checkpoint_file = os.path.join(PipelineConfig.OUTPUT_DIR, "checkpoint.json")
        self.state = self._load_state()

    def _load_state(self):
        if os.path.exists(self.checkpoint_file):
            try:
                with open(self.checkpoint_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Could not load checkpoint file: {e}")
        return {}

    def _save_state(self):
        try:
            with open(self.checkpoint_file, 'w') as f:
                json.dump(self.state, f, indent=4)
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}")

    def should_run_colmap(self, input_dir: str):
        """
        Checks if COLMAP needs to be run.
        """
        # We consider it done if the input dir matches and colmap_done is True
        last_input = self.state.get("colmap_input_dir")
        is_done = self.state.get("colmap_done", False)
        
        # Also check if the actual output txt directory exists
        txt_dir = os.path.join(PipelineConfig.COLMAP_WORKSPACE, "sparse_txt")
        has_output = os.path.exists(txt_dir) and len(os.listdir(txt_dir)) > 0
        
        if last_input == input_dir and is_done and has_output:
            logger.info("Checkpoint matched: Skipping COLMAP global pose estimation.")
            return False
            
        return True

    def mark_colmap_done(self, input_dir: str):
        self.state["colmap_input_dir"] = input_dir
        self.state["colmap_done"] = True
        self._save_state()
        logger.info("Checkpoint updated: COLMAP marked as done.")
