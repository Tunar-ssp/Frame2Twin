"""
Sliding window chunk planner.

Splits a list of images into overlapping chunks for DA3 inference.
Handles gap markers (from Phase 0) by forcing chunk boundaries at gaps.
Enforces a minimum step to prevent degenerate near-duplicate chunks.
"""

from dataclasses import dataclass
from utils.logging_setup import get_logger

log = get_logger("chunk_planner")

# Abbreviations: CS=ChunkSize, OL=Overlap, ST=Step, GI=GapIndex
# These are printed in phase summaries for compact debugging


@dataclass
class Chunk:
    """One inference chunk."""
    chunk_id: int
    frame_indices: list[int]       # indices into the master image list
    image_paths: list[str]         # actual file paths
    overlap_with_prev: int         # how many frames shared with previous chunk


def plan_chunks(
    image_paths: list[str],
    chunk_size: int,
    overlap: int,
    gap_indices: list[int] | None = None,
    min_step: int = 4,
) -> list[Chunk]:
    """
    Split image_paths into overlapping chunks.

    Args:
        image_paths: Ordered list of image file paths.
        chunk_size: Number of images per DA3 forward pass.
        overlap: Number of shared frames between consecutive chunks.
        gap_indices: Indices where a spatial gap was detected (from Phase 0).
                     Forces a chunk boundary at these positions.
        min_step: Minimum step between chunk starts. Prevents degenerate
                  near-duplicate chunks when gaps are close together.

    Returns:
        List of Chunk objects.
    """
    n = len(image_paths)
    if n == 0:
        return []

    step = chunk_size - overlap
    assert step >= 1, f"chunk_size ({chunk_size}) - overlap ({overlap}) must be >= 1"

    gap_set = set(gap_indices or [])
    # Count gap-forced boundaries for summary
    gap_splits = 0
    chunks = []
    start = 0
    chunk_id = 0

    while start < n:
        end = min(start + chunk_size, n)
        frame_indices = list(range(start, end))
        paths = [image_paths[i] for i in frame_indices]

        # How many frames overlap with previous chunk
        if chunk_id == 0:
            olap = 0
        else:
            prev_end = chunks[-1].frame_indices[-1]
            olap = max(0, prev_end - start + 1)

        chunks.append(Chunk(
            chunk_id=chunk_id,
            frame_indices=frame_indices,
            image_paths=paths,
            overlap_with_prev=olap,
        ))

        # Find next start position
        next_start = start + step

        # Check for gap markers — if there's a gap between current end and next start,
        # force the next chunk to start right after the gap
        for gap_idx in sorted(gap_set):
            if start < gap_idx <= next_start:
                # Gap detected within the overlap zone — force boundary
                # But enforce minimum step to avoid near-duplicate chunks
                candidate = max(gap_idx, start + min_step)
                if candidate != next_start:
                    next_start = candidate
                    gap_splits += 1
                    log.debug(f"  GI={gap_idx}: boundary at {next_start}")
                break

        # Enforce absolute minimum step
        next_start = max(next_start, start + min_step)

        # Handle tail: if remaining frames < min_step, merge with current chunk
        remaining = n - next_start
        if 0 < remaining < min_step:
            # Extend current chunk to include the tail
            extended_end = min(next_start + remaining, n)
            extra_indices = list(range(end, extended_end))
            extra_paths = [image_paths[i] for i in extra_indices]
            chunks[-1].frame_indices.extend(extra_indices)
            chunks[-1].image_paths.extend(extra_paths)
            log.debug(f"  Merged {remaining} tail into chunk {chunk_id}")
            break

        start = next_start
        chunk_id += 1

    log.info(
        f"Planned {len(chunks)} chunks from {n} images "
        f"(CS={chunk_size}, OL={overlap}, ST={step}, "
        f"gaps={len(gap_set)}, gap_splits={gap_splits})"
    )

    return chunks
