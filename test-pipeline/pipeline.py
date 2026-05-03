#!/usr/bin/env python3
"""
Pipeline Orchestrator — Large-Scale 3D Reconstruction.

Runs all phases in sequence with resource monitoring, checkpointing,
and automatic model switching between DA3 and BUFFER-X.

Usage:
    python pipeline.py --config config.yaml
    python pipeline.py --config config.yaml --phase 3   # resume from phase 3
"""

import argparse
import json
import os
import sys
import time
import traceback
from glob import glob
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Parent for DA3/BUFFER-X imports
PLAYGROUND_ROOT = PROJECT_ROOT.parent
if str(PLAYGROUND_ROOT) not in sys.path:
    sys.path.insert(0, str(PLAYGROUND_ROOT))

from config_schema import PipelineConfig, load_config, compute_phase_hashes
from core.resource_monitor import ResourceMonitor, get_gpu_free_mb, get_disk_free_mb
from core.gpu_manager import GPUManager
from core.chunk_planner import plan_chunks
from utils.logging_setup import setup_logging, get_logger


def main():
    parser = argparse.ArgumentParser(
        description="3D Reconstruction Pipeline (DA3 + BUFFER-X)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Phases:\n"
            "  0  Image Preprocessing (blur/exposure/duplicate filtering)\n"
            "  1  DA3 Depth Inference (chunked, GPU)\n"
            "  2  Point Cloud Building (back-projection, CPU)\n"
            "  3  Pairwise Registration (BUFFER-X, GPU)\n"
            "  4  Global Alignment (pose chaining, CPU)\n"
            "  5  Fusion & Export (merge + voxel downsample, CPU)\n"
        ),
    )
    parser.add_argument("--config", default="config.yaml", help="Config YAML path")
    parser.add_argument("--phase", type=int, default=0, help="Resume from this phase (0-5)")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--dry-run", action="store_true", help="Validate config and exit")
    args = parser.parse_args()

    cfg = load_config(args.config)

    log_dir = Path(cfg.output.work_dir) / "logs"
    setup_logging(str(log_dir), level=args.log_level)
    log = get_logger("main")

    log.info("=" * 60)
    log.info("3D Reconstruction Pipeline")
    log.info("=" * 60)
    log.info(f"Config:    {args.config}")
    log.info(f"Images:    {cfg.input.image_dir}")
    log.info(f"Work dir:  {cfg.output.work_dir}")
    log.info(f"Resume at: Phase {args.phase}")

    _preflight(cfg, log)

    if args.dry_run:
        log.info("Dry run — config valid, exiting")
        return

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    monitor = ResourceMonitor(
        vram_headroom_mb=cfg.resources.vram_headroom_mb,
        ram_headroom_mb=cfg.resources.ram_headroom_mb,
        poll_interval_sec=cfg.resources.poll_interval_sec,
        log_dir=str(log_dir),
    )
    monitor.start()

    gpu = GPUManager(device=cfg.da3.device)
    start_time = time.time()

    try:
        # ── Load or run Phase 0 ──────────────────────────────────────
        accepted_images, gap_indices = _run_or_load_phase0(cfg, args.phase, log)
        hashes = compute_phase_hashes(cfg, accepted_images)
        log.info(f"Working with {len(accepted_images)} images, {len(gap_indices)} gaps")

        # ── Load or run Phase 1 ──────────────────────────────────────
        chunks = _run_or_load_phase1(cfg, hashes, args.phase, accepted_images, gap_indices, gpu, log)

        # ── Phase 2: Point Cloud Building ────────────────────────────
        cloud_paths = _run_or_load_phase2(cfg, hashes, args.phase, chunks, log)

        # ── Phase 2.5: Scale Calibration ─────────────────────────────
        scale_factors = _run_or_load_phase2_5(cfg, hashes, args.phase, chunks, log)

        # ── Phase 3: Pairwise Registration ───────────────────────────
        reg_results = _run_or_load_phase3(cfg, hashes, args.phase, chunks, cloud_paths, scale_factors, gpu, log)

        # ── Phase 4: Global Alignment ────────────────────────────────
        alignment = _run_or_load_phase4(cfg, hashes, args.phase, chunks, reg_results, log)

        # ── Phase 5: Fusion & Export ─────────────────────────────────
        log.info("")
        log.info("─" * 40)
        log.info("PHASE 5: Fusion & Export")
        log.info("─" * 40)
        from phases import phase5_fuse
        final_ply = phase5_fuse.run(cfg, hashes["phase5"], cloud_paths, scale_factors, alignment)

        # ── Summary ──────────────────────────────────────────────────
        elapsed = time.time() - start_time
        log.info("")
        log.info("=" * 60)
        log.info(f"PIPELINE COMPLETE — {elapsed:.0f}s ({elapsed/60:.1f}min)")
        log.info(f"Output:    {final_ply}")
        log.info(f"Peak VRAM: {monitor.peak_vram_used_mb:.0f}MB")
        log.info(f"Peak RAM:  {monitor.peak_ram_used_mb:.0f}MB")
        log.info("=" * 60)

    except KeyboardInterrupt:
        log.warning("Interrupted by user")
        gpu.unload()
    except Exception:
        log.critical(f"Pipeline failed:\n{traceback.format_exc()}")
        gpu.unload()
        raise
    finally:
        monitor.stop()


# ─── Phase runners / loaders ─────────────────────────────────────────────────

def _run_or_load_phase0(cfg, start_phase, log):
    """Run or load Phase 0 results."""
    p0_file = Path(cfg.output.work_dir) / "phase0" / "preprocessing_result.json"

    if start_phase <= 0:
        log.info("")
        log.info("─" * 40)
        log.info("PHASE 0: Image Preprocessing")
        log.info("─" * 40)

        # We need the image list for hashing
        all_images = _discover_images(cfg)
        hashes = compute_phase_hashes(cfg, all_images)

        from phases import phase0_preprocess
        result = phase0_preprocess.run(cfg, hashes["phase0"])
    else:
        if not p0_file.exists():
            raise FileNotFoundError(f"Cannot resume: {p0_file} not found. Run from Phase 0.")
        with open(p0_file) as f:
            result = json.load(f)

    return result["accepted"], result["gap_indices"]


def _run_or_load_phase1(cfg, hashes, start_phase, accepted, gaps, gpu, log):
    if start_phase <= 1:
        log.info("")
        log.info("─" * 40)
        log.info("PHASE 1: DA3 Depth Inference")
        log.info("─" * 40)
        from phases import phase1_depth
        return phase1_depth.run(cfg, hashes["phase1"], accepted, gaps, gpu)
    else:
        return plan_chunks(accepted, cfg.da3.chunk_size, cfg.da3.overlap, gaps)


def _run_or_load_phase2(cfg, hashes, start_phase, chunks, log):
    if start_phase <= 2:
        log.info("")
        log.info("─" * 40)
        log.info("PHASE 2: Point Cloud Building")
        log.info("─" * 40)
        from phases import phase2_clouds
        return phase2_clouds.run(cfg, hashes["phase2"], chunks)
    else:
        return _load_cloud_paths(cfg, chunks)


def _run_or_load_phase2_5(cfg, hashes, start_phase, chunks, log):
    if start_phase <= 2:
        log.info("")
        log.info("─" * 40)
        log.info("PHASE 2.5: Scale Calibration")
        log.info("─" * 40)
        from phases import phase2_5_scale
        return phase2_5_scale.run(cfg, hashes["phase2_5"], chunks)
    else:
        scale_file = Path(cfg.output.work_dir) / "phase2_5" / "scale_factors.json"
        if scale_file.exists():
            with open(scale_file) as f:
                return json.load(f)["cumulative_scales"]
        return [1.0] * len(chunks)


def _run_or_load_phase3(cfg, hashes, start_phase, chunks, cloud_paths, scale_factors, gpu, log):
    if start_phase <= 3:
        log.info("")
        log.info("─" * 40)
        log.info("PHASE 3: Pairwise Registration (BUFFER-X)")
        log.info("─" * 40)
        from phases import phase3_register
        return phase3_register.run(cfg, hashes["phase3"], chunks, cloud_paths, scale_factors, gpu)
    else:
        return _load_registration_results(cfg)


def _run_or_load_phase4(cfg, hashes, start_phase, chunks, reg_results, log):
    if start_phase <= 4:
        log.info("")
        log.info("─" * 40)
        log.info("PHASE 4: Global Alignment")
        log.info("─" * 40)
        from phases import phase4_align
        return phase4_align.run(cfg, hashes["phase4"], len(chunks), reg_results)
    else:
        align_file = Path(cfg.output.work_dir) / "phase4" / "global_poses.json"
        if not align_file.exists():
            raise FileNotFoundError(f"Cannot resume: {align_file} not found")
        with open(align_file) as f:
            return json.load(f)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _discover_images(cfg) -> list[str]:
    """Find all images in the input directory."""
    image_dir = Path(cfg.input.image_dir)
    all_files = []
    for ext in cfg.input.image_extensions:
        all_files.extend(glob(str(image_dir / f"*{ext}")))
        all_files.extend(glob(str(image_dir / f"*{ext.upper()}")))
    return sorted(set(all_files))


def _load_cloud_paths(cfg, chunks) -> list[str | None]:
    paths = []
    for chunk in chunks:
        p = Path(cfg.output.work_dir) / "phase2" / f"chunk_{chunk.chunk_id:03d}" / "cloud.npz"
        paths.append(str(p) if p.exists() else None)
    return paths


def _load_registration_results(cfg) -> list[dict]:
    reg_dir = Path(cfg.output.work_dir) / "phase3"
    results = []
    if not reg_dir.exists():
        return results
    for d in sorted(reg_dir.iterdir()):
        if d.is_dir() and d.name.startswith("pair_"):
            rf = d / "result.json"
            if rf.exists():
                with open(rf) as f:
                    results.append(json.load(f))
    return results


def _preflight(cfg, log):
    """Validate environment before starting."""
    img_dir = Path(cfg.input.image_dir)
    if not img_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {img_dir}")

    images = _discover_images(cfg)
    if len(images) == 0:
        raise ValueError(f"No images found in {img_dir}")
    log.info(f"Images found: {len(images)}")

    work_dir = Path(cfg.output.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    disk_free = get_disk_free_mb(str(work_dir))
    if disk_free < 2000:
        raise RuntimeError(f"Insufficient disk: {disk_free:.0f}MB free (need 2GB+)")
    log.info(f"Disk free:  {disk_free:.0f}MB")

    vram_free = get_gpu_free_mb()
    log.info(f"VRAM free:  {vram_free:.0f}MB")
    if vram_free < 2000:
        log.warning("Low VRAM — OOM retries may be needed")

    if cfg.da3.model_dir and not Path(cfg.da3.model_dir).exists():
        log.warning(f"DA3 model dir not found: {cfg.da3.model_dir}")
    if cfg.registration.bufferx_weights_dir:
        if not Path(cfg.registration.bufferx_weights_dir).exists():
            log.warning(f"BUFFER-X weights not found: {cfg.registration.bufferx_weights_dir}")


if __name__ == "__main__":
    main()
