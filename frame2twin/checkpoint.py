import os
import json
import hashlib
import logging
import tempfile
import time
import numpy as np

logger = logging.getLogger("Frame2Twin")


def _sha256_file(filepath):
    """Compute SHA-256 hash of a file in 64KB chunks to avoid loading huge files into RAM."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while True:
            block = f.read(65536)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _atomic_json_write(filepath, data):
    """
    Write JSON to disk atomically.
    Writes to a temporary file in the same directory, then os.replace() to the
    final path. This guarantees the file is never half-written if the process
    is killed mid-write.
    """
    parent = os.path.dirname(filepath)
    fd, tmp_path = tempfile.mkstemp(dir=parent, suffix=".tmp", prefix=".ckpt_")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, filepath)
    except Exception:
        # Clean up the temp file if replace fails
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


class CacheManager:
    """
    Hardened disk cache and checkpoint system for the dual-mode pipeline.

    Responsibilities:
        1. Save RGB frames and depth maps to a `_cache/` directory during live capture.
        2. Maintain a manifest.json with SHA-256 hashes for every cached file.
        3. Track live (rough) poses from sequential tracking.
        4. Support atomic writes so crashes never leave corrupt state.
        5. Verify cache integrity before post-processing.

    Manifest Schema (v2):
    {
        "version": 2,
        "status": "in_progress" | "live_complete",
        "total_frames": int,
        "last_frame_id": int,
        "intrinsics": { "width": int, "height": int, "fx": float, "fy": float, "cx": float, "cy": float },
        "frames": {
            "0": { "rgb_file": "rgb_0.npz", "depth_file": "depth_0.npz", "rgb_sha256": "...", "depth_sha256": "..." },
            ...
        },
        "live_poses": {
            "0": [[4x4 list]], ...
        },
        "created_at": "ISO timestamp",
        "updated_at": "ISO timestamp"
    }
    """

    MANIFEST_VERSION = 2

    def __init__(self, output_dir, cache_dir_name="_cache"):
        self.output_dir = output_dir
        self.cache_dir = os.path.join(output_dir, cache_dir_name)
        self.manifest_path = os.path.join(self.cache_dir, "manifest.json")
        os.makedirs(self.cache_dir, exist_ok=True)

        self._manifest = None  # Lazy-loaded

    # ------------------------------------------------------------------
    # Manifest I/O
    # ------------------------------------------------------------------

    def _new_manifest(self):
        return {
            "version": self.MANIFEST_VERSION,
            "status": "in_progress",
            "total_frames": 0,
            "last_frame_id": -1,
            "intrinsics": None,
            "frames": {},
            "live_poses": {},
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }

    def _load_manifest(self):
        if self._manifest is not None:
            return self._manifest

        if os.path.exists(self.manifest_path):
            try:
                with open(self.manifest_path, "r") as f:
                    self._manifest = json.load(f)
                v = self._manifest.get("version", 1)
                if v != self.MANIFEST_VERSION:
                    print(f"[Cache] Warning: Manifest version mismatch (got {v}, expected {self.MANIFEST_VERSION}). Starting fresh.")
                    self._manifest = self._new_manifest()
            except (json.JSONDecodeError, KeyError) as e:
                print(f"[Cache] Corrupt manifest detected ({e}). Starting fresh.")
                self._manifest = self._new_manifest()
        else:
            self._manifest = self._new_manifest()

        return self._manifest

    def _save_manifest(self):
        m = self._load_manifest()
        m["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        _atomic_json_write(self.manifest_path, m)

    # ------------------------------------------------------------------
    # Intrinsics
    # ------------------------------------------------------------------

    def save_intrinsics(self, intrinsics):
        """Store camera intrinsics in the manifest (Open3D PinholeCameraIntrinsic)."""
        m = self._load_manifest()
        mat = intrinsics.intrinsic_matrix
        m["intrinsics"] = {
            "width": intrinsics.width,
            "height": intrinsics.height,
            "fx": float(mat[0, 0]),
            "fy": float(mat[1, 1]),
            "cx": float(mat[0, 2]),
            "cy": float(mat[1, 2]),
        }
        self._save_manifest()

    def load_intrinsics(self):
        """Reconstruct Open3D intrinsics from the manifest. Returns None if not stored."""
        import open3d as o3d
        m = self._load_manifest()
        intr = m.get("intrinsics")
        if intr is None:
            return None
        return o3d.camera.PinholeCameraIntrinsic(
            intr["width"], intr["height"],
            intr["fx"], intr["fy"], intr["cx"], intr["cy"]
        )

    # ------------------------------------------------------------------
    # Frame Caching (Live Mode)
    # ------------------------------------------------------------------

    def cache_frame(self, frame_id, rgb, depth, pose=None):
        """
        Save one RGB + depth pair to disk with SHA-256 integrity tracking.

        Args:
            frame_id: Integer frame index.
            rgb:      numpy uint8 array (H, W, 3).
            depth:    numpy float32 array (H, W).
            pose:     Optional 4x4 numpy array (live rough pose).
        """
        fid = str(frame_id)
        rgb_name = f"rgb_{frame_id}.npz"
        depth_name = f"depth_{frame_id}.npz"

        rgb_path = os.path.join(self.cache_dir, rgb_name)
        depth_path = os.path.join(self.cache_dir, depth_name)

        # Save compressed numpy arrays
        np.savez_compressed(rgb_path, data=rgb)
        np.savez_compressed(depth_path, data=depth)

        # Compute SHA-256
        rgb_hash = _sha256_file(rgb_path)
        depth_hash = _sha256_file(depth_path)

        # Update manifest
        m = self._load_manifest()
        m["frames"][fid] = {
            "rgb_file": rgb_name,
            "depth_file": depth_name,
            "rgb_sha256": rgb_hash,
            "depth_sha256": depth_hash,
        }
        if pose is not None:
            m["live_poses"][fid] = pose.tolist()

        m["last_frame_id"] = frame_id
        m["total_frames"] = len(m["frames"])

        # Periodic manifest flush (every 10 frames to reduce I/O)
        if frame_id % 10 == 0:
            self._save_manifest()

    def flush(self):
        """Force-write the manifest to disk. Call at end of live capture."""
        m = self._load_manifest()
        m["status"] = "live_complete"
        self._save_manifest()
        print(f"[Cache] Manifest finalized. {m['total_frames']} frames cached.")

    # ------------------------------------------------------------------
    # Resume Support (Live Mode)
    # ------------------------------------------------------------------

    def get_resume_point(self):
        """
        Returns (start_frame, T_cumulative) for resuming live capture.
        If no valid checkpoint exists, returns (0, eye(4)).
        """
        m = self._load_manifest()
        last = m.get("last_frame_id", -1)

        if last < 0:
            return 0, np.eye(4)

        fid = str(last)
        pose_list = m.get("live_poses", {}).get(fid)
        T = np.array(pose_list) if pose_list is not None else np.eye(4)

        # Resume from the NEXT frame
        resume_frame = last + 1
        print(f"[Cache] Resuming from frame {resume_frame} (last cached: {last})")
        return resume_frame, T

    # ------------------------------------------------------------------
    # Cache Reading (Post-Process Mode)
    # ------------------------------------------------------------------

    def load_frame(self, frame_id):
        """Load a cached RGB + depth pair. Returns (rgb, depth) numpy arrays."""
        fid = str(frame_id)
        m = self._load_manifest()
        entry = m["frames"].get(fid)
        if entry is None:
            raise FileNotFoundError(f"Frame {frame_id} not found in manifest.")

        # Ignore names in manifest to prevent directory traversal attacks
        rgb_path = os.path.join(self.cache_dir, f"rgb_{frame_id}.npz")
        depth_path = os.path.join(self.cache_dir, f"depth_{frame_id}.npz")

        rgb = np.load(rgb_path)["data"]
        depth = np.load(depth_path)["data"]
        return rgb, depth

    def get_live_pose(self, frame_id):
        """Get the rough live pose for a frame (used as initial guess for PGO)."""
        m = self._load_manifest()
        pose_list = m.get("live_poses", {}).get(str(frame_id))
        if pose_list is None:
            return np.eye(4)
        return np.array(pose_list)

    def get_frame_ids(self):
        """Returns sorted list of all cached frame IDs (as integers)."""
        m = self._load_manifest()
        return sorted(int(k) for k in m["frames"].keys())

    def get_total_frames(self):
        m = self._load_manifest()
        return m.get("total_frames", 0)

    # ------------------------------------------------------------------
    # Integrity Verification (Post-Process Mode)
    # ------------------------------------------------------------------

    def verify_cache(self):
        """
        Re-hash every cached file and compare against manifest.
        Returns (valid_count, corrupted_frames, missing_frames).
        """
        m = self._load_manifest()
        frames = m.get("frames", {})

        valid = 0
        corrupted = []
        missing = []

        print(f"[Cache] Verifying integrity of {len(frames)} cached frames...")

        for fid, entry in frames.items():
            # Generate paths natively to avoid path traversal
            rgb_path = os.path.join(self.cache_dir, f"rgb_{fid}.npz")
            depth_path = os.path.join(self.cache_dir, f"depth_{fid}.npz")

            # Check existence
            if not os.path.exists(rgb_path) or not os.path.exists(depth_path):
                missing.append(int(fid))
                continue

            # Check hashes
            try:
                actual_rgb_hash = _sha256_file(rgb_path)
                actual_depth_hash = _sha256_file(depth_path)

                if actual_rgb_hash != entry["rgb_sha256"] or actual_depth_hash != entry["depth_sha256"]:
                    corrupted.append(int(fid))
                else:
                    valid += 1
            except Exception as e:
                print(f"[Cache] Error verifying frame {fid}: {e}")
                corrupted.append(int(fid))

        print(f"[Cache] Verification complete: {valid} valid, {len(corrupted)} corrupted, {len(missing)} missing")
        return valid, sorted(corrupted), sorted(missing)

    # ------------------------------------------------------------------
    # Optimized Poses (Post-Process writes these)
    # ------------------------------------------------------------------

    def save_optimized_poses(self, poses_dict):
        """
        Save PGO-optimized poses to a separate file (not the manifest).
        poses_dict: { frame_id (int): 4x4 numpy array }
        """
        path = os.path.join(self.cache_dir, "optimized_poses.json")
        serializable = {str(k): v.tolist() for k, v in poses_dict.items()}
        _atomic_json_write(path, serializable)
        print(f"[Cache] Saved {len(poses_dict)} optimized poses.")

    def load_optimized_poses(self):
        """Load PGO-optimized poses. Returns dict { frame_id (int): 4x4 numpy array }."""
        path = os.path.join(self.cache_dir, "optimized_poses.json")
        if not os.path.exists(path):
            return None
        with open(path, "r") as f:
            raw = json.load(f)
        return {int(k): np.array(v) for k, v in raw.items()}

    # ------------------------------------------------------------------
    # Chunk Management (Post-Process)
    # ------------------------------------------------------------------

    def get_chunks_dir(self):
        d = os.path.join(self.output_dir, "chunks")
        os.makedirs(d, exist_ok=True)
        return d

    def get_all_chunk_files(self):
        """Returns sorted list of chunk PLY files."""
        d = self.get_chunks_dir()
        chunks = []
        for f in os.listdir(d):
            if f.startswith("chunk_") and f.endswith(".ply"):
                chunks.append(os.path.join(d, f))
        return sorted(chunks)
