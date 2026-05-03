"""
Hash-based checkpoint manager with rich resume summaries.

Each phase writes a config_hash.txt and per-unit done.marker files.
Before running, check if the hash matches AND all outputs exist.
If both match → skip. If either differs → re-run.

On resume, prints a compact summary of cached data so operators
can see what exists without re-running.
"""

import json
import time
from pathlib import Path

from utils.logging_setup import get_logger

log = get_logger("ckpt")


class CheckpointManager:
    """
    Manages checkpoint state for one phase.

    Usage:
        ckpt = CheckpointManager(work_dir / "phase1", phase_hash)
        if ckpt.phase_complete():
            ckpt.print_resume_summary()
        else:
            for i, chunk in enumerate(chunks):
                if ckpt.unit_complete(f"chunk_{i:03d}"):
                    continue
                process(chunk)
                ckpt.mark_unit_done(f"chunk_{i:03d}", {"frames": 15})
            ckpt.mark_phase_done({"total_frames": 233})
    """

    def __init__(self, phase_dir: str | Path, expected_hash: str):
        self.phase_dir = Path(phase_dir)
        self.expected_hash = expected_hash
        self._hash_file = self.phase_dir / "config_hash.txt"
        self._meta_file = self.phase_dir / "checkpoint_meta.json"

    def phase_complete(self) -> bool:
        """Check if the entire phase is done with the current config."""
        if not self._hash_file.exists():
            return False
        stored_hash = self._hash_file.read_text().strip()
        if stored_hash != self.expected_hash:
            log.info(
                f"{self.phase_dir.name}: config changed "
                f"({stored_hash[:8]}→{self.expected_hash[:8]})"
            )
            return False
        if not (self.phase_dir / "done.marker").exists():
            log.info(f"{self.phase_dir.name}: partial (hash ok, incomplete)")
            return False
        return True

    def unit_complete(self, unit_name: str) -> bool:
        """Check if a specific sub-unit (e.g. chunk_003) is done with current config."""
        if not self._hash_matches():
            return False
        marker = self.phase_dir / unit_name / "done.marker"
        return marker.exists()

    def mark_unit_done(self, unit_name: str, meta: dict | None = None):
        """Mark a sub-unit as complete with optional metadata."""
        unit_dir = self.phase_dir / unit_name
        unit_dir.mkdir(parents=True, exist_ok=True)
        marker_data = {"done": True, "ts": time.time()}
        if meta:
            marker_data.update(meta)
        (unit_dir / "done.marker").write_text(json.dumps(marker_data) + "\n")
        self._write_hash()

    def mark_phase_done(self, meta: dict | None = None):
        """Mark the entire phase as complete with optional metadata."""
        self.phase_dir.mkdir(parents=True, exist_ok=True)
        self._write_hash()
        # Save rich metadata
        ckpt_meta = {
            "hash": self.expected_hash,
            "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "completed_units": self.get_completed_units(),
        }
        if meta:
            ckpt_meta.update(meta)
        with open(self._meta_file, "w") as f:
            json.dump(ckpt_meta, f, indent=2, default=str)
        (self.phase_dir / "done.marker").write_text("done\n")
        log.info(f"{self.phase_dir.name}: ✓ done (hash={self.expected_hash[:8]})")

    def print_resume_summary(self):
        """Print a compact summary of what this checkpoint contains."""
        phase = self.phase_dir.name
        meta = self._load_meta()
        if not meta:
            log.info(f"{phase}: cached (no metadata)")
            return

        parts = [f"{phase}: cached"]
        if "completed_at" in meta:
            parts.append(f"at {meta['completed_at']}")
        if "completed_units" in meta:
            n = len(meta["completed_units"])
            parts.append(f"{n} units")

        # Phase-specific summaries
        for key in ["total_frames", "accepted", "rejected", "gaps",
                     "n_chunks", "n_clouds", "n_pairs", "n_aligned"]:
            if key in meta:
                parts.append(f"{key}={meta[key]}")

        log.info(" | ".join(parts))

        # Print output files summary
        self._print_output_files()

    def clean_stale(self):
        """Remove outputs from a previous config run (hash mismatch)."""
        if self._hash_file.exists():
            stored = self._hash_file.read_text().strip()
            if stored != self.expected_hash:
                log.warning(f"{self.phase_dir.name}: config changed → cleaning markers")
                for marker in self.phase_dir.rglob("done.marker"):
                    marker.unlink()
                self._hash_file.unlink(missing_ok=True)
                if self._meta_file.exists():
                    self._meta_file.unlink()

    def get_completed_units(self) -> list[str]:
        """List all sub-units that have done.marker (with matching hash)."""
        if not self._hash_matches():
            return []
        completed = []
        for marker in self.phase_dir.rglob("done.marker"):
            if marker.parent != self.phase_dir:
                completed.append(marker.parent.name)
        return sorted(completed)

    # --- internal ---

    def _hash_matches(self) -> bool:
        if not self._hash_file.exists():
            return False
        return self._hash_file.read_text().strip() == self.expected_hash

    def _write_hash(self):
        self.phase_dir.mkdir(parents=True, exist_ok=True)
        self._hash_file.write_text(self.expected_hash + "\n")

    def _load_meta(self) -> dict | None:
        if self._meta_file.exists():
            try:
                with open(self._meta_file) as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                return None
        return None

    def _print_output_files(self):
        """Compact summary of key output files in the phase directory."""
        key_extensions = {".npz", ".npy", ".ply", ".json"}
        counts = {}
        total_size = 0
        for f in self.phase_dir.rglob("*"):
            if f.is_file() and f.suffix in key_extensions:
                counts[f.suffix] = counts.get(f.suffix, 0) + 1
                total_size += f.stat().st_size
        if counts:
            parts = [f"{n}×{ext}" for ext, n in sorted(counts.items())]
            size_mb = total_size / (1024 * 1024)
            log.info(f"  files: {', '.join(parts)} ({size_mb:.1f}MB)")
