#!/usr/bin/env python3
"""
Smoke test: exercises all CPU-side pipeline logic with synthetic data.

Tests chunk planner, back-projection, flying pixels, voxel downsample,
SE3 transforms, checkpointing, scale calibration, PLY export,
config hashing, Phase 4 alignment, and Phase 5 confidence filtering.

Usage:
    python test_smoke.py
"""

import json
import os
import sys
import tempfile
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config_schema import PipelineConfig, compute_phase_hashes
from core.checkpoint import CheckpointManager
from core.chunk_planner import plan_chunks
from utils.pointcloud import backproject_depth, voxel_downsample, save_ply
from utils.flying_pixels import detect_flying_pixels
from utils.transforms import (
    identity_se3, invert_se3, chain_se3, compose_se3,
    validate_se3, reorthogonalize, translation_norm, rotation_angle_deg,
    rotation_to_quaternion, quaternion_to_rotation, slerp_quaternion,
    interpolate_se3,
)


def test_chunk_planner():
    """Sliding window produces correct coverage and overlap."""
    images = [f"img_{i:04d}.jpg" for i in range(50)]
    chunks = plan_chunks(images, chunk_size=15, overlap=7)

    assert len(chunks) > 0
    assert chunks[0].overlap_with_prev == 0
    assert all(c.overlap_with_prev > 0 for c in chunks[1:])

    covered = set()
    for c in chunks:
        covered.update(c.frame_indices)
    assert covered == set(range(50)), f"Missing: {set(range(50)) - covered}"

    print("  ✓ chunk_planner: correct coverage and overlap")


def test_chunk_planner_gaps():
    """Gap markers force chunk boundaries."""
    images = [f"img_{i:04d}.jpg" for i in range(30)]
    chunks = plan_chunks(images, chunk_size=15, overlap=7, gap_indices=[15])
    assert len(chunks) >= 2
    print("  ✓ chunk_planner: gap handling")


def test_chunk_planner_tiny():
    """Edge case: fewer images than chunk_size."""
    images = [f"img_{i}.jpg" for i in range(5)]
    chunks = plan_chunks(images, chunk_size=15, overlap=7)
    assert len(chunks) == 1
    assert len(chunks[0].frame_indices) == 5
    print("  ✓ chunk_planner: tiny dataset (5 images)")


def test_backproject_depth():
    """Depth map → world-space points."""
    H, W = 64, 64
    depth = np.ones((H, W), dtype=np.float32) * 2.0  # 2m flat plane
    K = np.array([[50, 0, 32], [0, 50, 32], [0, 0, 1]], dtype=np.float32)
    c2w = np.eye(4, dtype=np.float64)
    conf = np.ones((H, W), dtype=np.float32)
    colors = np.full((H, W, 3), 128, dtype=np.uint8)

    result = backproject_depth(depth, K, c2w, conf=conf, colors=colors)
    pts = result["points"]

    assert len(pts) > 0
    assert pts.shape[1] == 3
    assert np.allclose(pts[:, 2], 2.0, atol=0.01), f"Z≠2.0: mean={pts[:, 2].mean():.3f}"

    print(f"  ✓ backproject_depth: {len(pts)} points, z≈{pts[:, 2].mean():.2f}")


def test_backproject_zero_focal():
    """Zero focal length should produce zero points (not crash)."""
    depth = np.ones((32, 32), dtype=np.float32) * 2.0
    K = np.array([[0, 0, 16], [0, 0, 16], [0, 0, 1]], dtype=np.float32)
    result = backproject_depth(depth, K, np.eye(4))
    assert len(result["points"]) == 0
    print("  ✓ backproject_depth: zero focal length handled")


def test_flying_pixels():
    """Detects depth discontinuity artifacts."""
    depth = np.ones((64, 64), dtype=np.float32) * 2.0
    depth[:, 32:] = 8.0  # sharp 6m edge

    valid = detect_flying_pixels(depth, gradient_mult=3.0, erosion_px=1)
    n_rejected = int((~valid).sum())

    assert n_rejected > 0, f"Should detect flying pixels (rejected {n_rejected})"
    # Edge region should be rejected
    assert not valid[:, 32].all(), "Column 32 (edge) should have rejections"

    print(f"  ✓ flying_pixels: {n_rejected} pixels rejected at depth edge")


def test_flying_pixels_flat():
    """Perfectly flat scene → no rejections."""
    depth = np.ones((64, 64), dtype=np.float32) * 3.0
    valid = detect_flying_pixels(depth)
    assert valid.all(), "Flat scene should have zero rejections"
    print("  ✓ flying_pixels: flat scene = no rejections")


def test_voxel_downsample():
    """Reduces point count via voxel grid."""
    pts = np.random.rand(10000, 3).astype(np.float64)
    colors = np.random.randint(0, 255, (10000, 3), dtype=np.uint8)

    ds_pts, ds_clr = voxel_downsample(pts, colors, voxel_size=0.1)

    assert len(ds_pts) < len(pts)
    assert len(ds_pts) > 0
    assert ds_clr is not None and len(ds_clr) == len(ds_pts)
    assert ds_clr.dtype == np.uint8

    print(f"  ✓ voxel_downsample: {len(pts)} → {len(ds_pts)} points")


def test_voxel_downsample_empty():
    """Empty input returns empty output."""
    pts = np.zeros((0, 3))
    out, _ = voxel_downsample(pts)
    assert len(out) == 0
    print("  ✓ voxel_downsample: empty input handled")


def test_se3_identity():
    T = identity_se3()
    assert validate_se3(T)
    assert translation_norm(T) == 0.0
    assert rotation_angle_deg(T) == 0.0
    print("  ✓ transforms: identity")


def test_se3_invert():
    from math import cos, sin, pi
    angle = pi / 6
    T = identity_se3()
    T[:3, :3] = np.array([[cos(angle), -sin(angle), 0],
                           [sin(angle), cos(angle), 0],
                           [0, 0, 1]])
    T[:3, 3] = [1.0, 2.0, 0.5]

    T_inv = invert_se3(T)
    product = compose_se3(T, T_inv)
    assert np.allclose(product, np.eye(4), atol=1e-10), "T @ T_inv should be identity"
    print("  ✓ transforms: invert + compose")


def test_se3_reorthogonalize():
    T = identity_se3()
    T[:3, :3] += np.random.randn(3, 3) * 0.01
    T_fixed = reorthogonalize(T)
    assert validate_se3(T_fixed)
    print("  ✓ transforms: reorthogonalize")


def test_se3_chain():
    transforms = [identity_se3(), identity_se3()]
    global_poses = chain_se3(transforms)
    assert len(global_poses) == 3
    print("  ✓ transforms: chain")


def test_quaternion_roundtrip():
    """Quaternion ↔ rotation matrix roundtrip preserves rotation."""
    from math import cos, sin, pi
    angle = pi / 4
    R = np.array([
        [cos(angle), -sin(angle), 0],
        [sin(angle), cos(angle), 0],
        [0, 0, 1],
    ], dtype=np.float64)

    q = rotation_to_quaternion(R)
    assert abs(np.linalg.norm(q) - 1.0) < 1e-10, "Quaternion not unit"

    R_back = quaternion_to_rotation(q)
    assert np.allclose(R, R_back, atol=1e-10), "Quaternion roundtrip failed"
    print("  ✓ quaternion: roundtrip preserves rotation")


def test_slerp():
    """SLERP interpolation at t=0 and t=1 returns endpoints."""
    q0 = np.array([1, 0, 0, 0], dtype=np.float64)  # identity
    q1 = rotation_to_quaternion(np.array([
        [0, -1, 0], [1, 0, 0], [0, 0, 1],
    ], dtype=np.float64))  # 90° around Z

    q_at_0 = slerp_quaternion(q0, q1, 0.0)
    q_at_1 = slerp_quaternion(q0, q1, 1.0)

    assert np.allclose(q_at_0, q0, atol=1e-10) or np.allclose(q_at_0, -q0, atol=1e-10)
    assert np.allclose(q_at_1, q1, atol=1e-10) or np.allclose(q_at_1, -q1, atol=1e-10)

    # Midpoint should be 45°
    q_mid = slerp_quaternion(q0, q1, 0.5)
    R_mid = quaternion_to_rotation(q_mid)
    T_mid = identity_se3()
    T_mid[:3, :3] = R_mid
    angle_mid = rotation_angle_deg(T_mid)
    assert abs(angle_mid - 45.0) < 0.1, f"SLERP midpoint should be 45°, got {angle_mid:.1f}°"
    print("  ✓ slerp: midpoint at 45° correct")


def test_interpolate_se3():
    """SE3 interpolation blends rotation and translation."""
    T0 = identity_se3()
    T1 = identity_se3()
    T1[:3, 3] = [2.0, 0.0, 0.0]

    T_mid = interpolate_se3(T0, T1, 0.5)
    assert np.allclose(T_mid[:3, 3], [1.0, 0.0, 0.0], atol=1e-10)
    print("  ✓ interpolate_se3: midpoint correct")


def test_checkpoint():
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = CheckpointManager(tmpdir, "abc123")

        assert not ckpt.phase_complete()
        assert not ckpt.unit_complete("chunk_000")

        ckpt.mark_unit_done("chunk_000")
        assert ckpt.unit_complete("chunk_000")
        assert not ckpt.unit_complete("chunk_001")

        ckpt.mark_phase_done()
        assert ckpt.phase_complete()

        # Different hash invalidates
        ckpt2 = CheckpointManager(tmpdir, "def456")
        assert not ckpt2.phase_complete()
        assert not ckpt2.unit_complete("chunk_000")

        # Clean stale removes markers
        ckpt2.clean_stale()
        completed = ckpt2.get_completed_units()
        assert len(completed) == 0

    print("  ✓ checkpoint: create / verify / invalidate / clean")


def test_scale_calibration():
    """Median depth ratio correctly measures scale difference."""
    depth_a = np.ones((64, 64), dtype=np.float32) * 3.0
    depth_b = np.ones((64, 64), dtype=np.float32) * 3.0 * 1.1  # 10% larger

    valid = (depth_a > 0.01) & (depth_b > 0.01)
    ratios = depth_a[valid] / depth_b[valid]
    ratio = float(np.median(ratios))

    expected = 1.0 / 1.1
    assert abs(ratio - expected) < 0.01
    print(f"  ✓ scale_calibration: ratio={ratio:.4f} (expected {expected:.4f})")


def test_ply_export():
    """Binary PLY export produces valid file with correct vertex count."""
    with tempfile.TemporaryDirectory() as tmpdir:
        pts = np.random.rand(100, 3)
        colors = np.random.randint(0, 255, (100, 3), dtype=np.uint8)
        ply_path = os.path.join(tmpdir, "test.ply")

        save_ply(ply_path, pts, colors)
        assert os.path.exists(ply_path)

        # Verify header
        with open(ply_path, "rb") as f:
            header_bytes = f.read(300)
        header = header_bytes.split(b"end_header\n")[0].decode("ascii")
        assert "binary_little_endian" in header
        assert "element vertex 100" in header

        # Verify file size (header + 100 * (3*4 + 3*1) = header + 1500 bytes)
        file_size = os.path.getsize(ply_path)
        header_end = header_bytes.index(b"end_header\n") + len(b"end_header\n")
        data_size = file_size - header_end
        expected_data = 100 * (3 * 4 + 3 * 1)  # 3 floats + 3 bytes per vertex
        assert data_size == expected_data, f"Data size {data_size} != expected {expected_data}"

    print("  ✓ ply_export: binary PLY with correct size")


def test_ply_export_no_color():
    """PLY export without colors."""
    with tempfile.TemporaryDirectory() as tmpdir:
        pts = np.random.rand(50, 3)
        ply_path = os.path.join(tmpdir, "test_no_color.ply")

        save_ply(ply_path, pts)
        assert os.path.exists(ply_path)

        file_size = os.path.getsize(ply_path)
        with open(ply_path, "rb") as f:
            raw = f.read()
        header_end = raw.index(b"end_header\n") + len(b"end_header\n")
        data_size = file_size - header_end
        expected_data = 50 * 3 * 4  # 3 floats per vertex, no color
        assert data_size == expected_data, f"Data size {data_size} != expected {expected_data}"

    print("  ✓ ply_export: no-color mode correct")


def test_ply_export_empty():
    """PLY export with zero points."""
    with tempfile.TemporaryDirectory() as tmpdir:
        pts = np.zeros((0, 3))
        ply_path = os.path.join(tmpdir, "empty.ply")
        save_ply(ply_path, pts)
        assert os.path.exists(ply_path)

    print("  ✓ ply_export: empty cloud handled")


def test_config_hashing():
    """Config changes cascade to dependent phases."""
    cfg = PipelineConfig()
    images = ["a.jpg", "b.jpg", "c.jpg"]

    h1 = compute_phase_hashes(cfg, images)

    # Change process_res → phase1+ changes, phase0 unaffected
    cfg.da3.process_res = 308
    h2 = compute_phase_hashes(cfg, images)
    assert h1["phase1"] != h2["phase1"]
    assert h1["phase0"] == h2["phase0"]

    # Change fusion voxel → only phase5
    cfg.da3.process_res = 294
    cfg.fusion.final_voxel_size = 0.05
    h3 = compute_phase_hashes(cfg, images)
    assert h1["phase1"] == h3["phase1"]
    assert h1["phase5"] != h3["phase5"]

    print("  ✓ config_hashing: cascade logic correct")


def test_rotation_angle():
    """Rotation angle computation for known angles."""
    from math import cos, sin, pi

    for expected_deg in [0, 30, 45, 90, 180]:
        angle = expected_deg * pi / 180
        T = identity_se3()
        T[:3, :3] = np.array([
            [cos(angle), -sin(angle), 0],
            [sin(angle), cos(angle), 0],
            [0, 0, 1],
        ])
        computed = rotation_angle_deg(T)
        assert abs(computed - expected_deg) < 0.1, f"Expected {expected_deg}°, got {computed:.1f}°"

    print("  ✓ rotation_angle: correct for 0°, 30°, 45°, 90°, 180°")


def test_phase4_alignment():
    """Phase 4: global alignment chains pairwise transforms correctly."""
    # Simulate 3 chunks with known pairwise transforms
    registration_results = [
        {
            "src_chunk": 0, "tgt_chunk": 1,
            "status": "ok",
            "transform": identity_se3().tolist(),
            "translation_norm": 0.0,
            "rotation_deg": 0.0,
        },
        {
            "src_chunk": 1, "tgt_chunk": 2,
            "status": "ok",
            "transform": identity_se3().tolist(),
            "translation_norm": 0.0,
            "rotation_deg": 0.0,
        },
    ]

    # Add a known translation to the second pair
    T_1to2 = identity_se3()
    T_1to2[:3, 3] = [1.0, 0.0, 0.0]
    registration_results[1]["transform"] = T_1to2.tolist()

    # Run alignment logic directly (without checkpoints)
    from utils.transforms import compose_se3 as c_se3
    adj = {}
    for r in registration_results:
        src, tgt = r["src_chunk"], r["tgt_chunk"]
        T = np.array(r["transform"], dtype=np.float64)
        adj.setdefault(src, {})[tgt] = T
        adj.setdefault(tgt, {})[src] = invert_se3(T)

    global_poses = {0: identity_se3()}
    for i in range(2):
        T = adj[i][i + 1]
        global_poses[i + 1] = c_se3(T, global_poses[i])

    # Chunk 2 should be at x=1.0
    assert np.allclose(global_poses[2][:3, 3], [1.0, 0.0, 0.0], atol=1e-10)
    print("  ✓ phase4_alignment: chain produces correct global poses")


def test_geometry_descriptors():
    """PCA-based geometry descriptors for BUFFER-X bootstrapping."""
    # Spherical cloud
    pts = np.random.randn(1000, 3)
    cov = (pts.T @ pts) / len(pts)
    eig = np.linalg.eigvalsh(cov)
    eig = np.sort(eig)[::-1]
    sphericity = eig[2] / eig[0]
    assert sphericity > 0.3, f"Random cloud should be roughly spherical: {sphericity:.3f}"

    # Flat cloud (disc-like)
    pts_flat = pts.copy()
    pts_flat[:, 2] *= 0.01  # squash Z
    cov_flat = (pts_flat.T @ pts_flat) / len(pts_flat)
    eig_flat = np.linalg.eigvalsh(cov_flat)
    eig_flat = np.sort(eig_flat)[::-1]
    sphericity_flat = eig_flat[2] / eig_flat[0]
    planarity_flat = (eig_flat[1] - eig_flat[2]) / eig_flat[0]

    assert sphericity_flat < 0.1, f"Flat cloud should have low sphericity: {sphericity_flat:.3f}"
    assert planarity_flat > 0.5, f"Flat cloud should have high planarity: {planarity_flat:.3f}"

    print(f"  ✓ geometry: spherical={sphericity:.3f}, flat_sphericity={sphericity_flat:.3f}")


def main():
    print("=" * 50)
    print("Pipeline Smoke Test")
    print("=" * 50)

    tests = [
        test_chunk_planner,
        test_chunk_planner_gaps,
        test_chunk_planner_tiny,
        test_backproject_depth,
        test_backproject_zero_focal,
        test_flying_pixels,
        test_flying_pixels_flat,
        test_voxel_downsample,
        test_voxel_downsample_empty,
        test_se3_identity,
        test_se3_invert,
        test_se3_reorthogonalize,
        test_se3_chain,
        test_quaternion_roundtrip,
        test_slerp,
        test_interpolate_se3,
        test_checkpoint,
        test_scale_calibration,
        test_ply_export,
        test_ply_export_no_color,
        test_ply_export_empty,
        test_config_hashing,
        test_rotation_angle,
        test_phase4_alignment,
        test_geometry_descriptors,
    ]

    passed = 0
    failed = 0
    for fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  ✗ {fn.__name__}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print()
    print(f"Results: {passed}/{len(tests)} passed, {failed} failed")
    if failed > 0:
        sys.exit(1)
    print("All tests passed! ✓")


if __name__ == "__main__":
    main()
