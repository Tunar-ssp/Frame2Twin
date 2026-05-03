"""
Pipeline configuration: load YAML, validate, compute per-phase hashes.

Config hash chain: Phase N's hash includes Phase N-1's hash so that
upstream config changes cascade correctly.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from utils.logging_setup import get_logger

log = get_logger("config")


# ---------------------------------------------------------------------------
# Dataclass sections — flat, no magic
# ---------------------------------------------------------------------------

@dataclass
class InputConfig:
    image_dir: str = ""
    image_extensions: list[str] = field(default_factory=lambda: [".jpg", ".jpeg", ".png"])
    sort_by: str = "name"  # "name", "exif", "visual"


@dataclass
class OutputConfig:
    work_dir: str = "./workdir"
    final_ply: str = "reconstruction.ply"


@dataclass
class PreprocessConfig:
    blur_threshold: float = 100.0
    overexposure_pct: float = 0.15
    underexposure_pct: float = 0.20
    min_texture_gradient: float = 5.0
    min_feature_matches: int = 30
    sort_method: str = "name"
    remove_duplicates: bool = True


@dataclass
class DA3Config:
    model_dir: str = ""
    process_res: int = 294
    chunk_size: int = 15
    overlap: int = 7
    conf_thresh_percentile: int = 40
    use_ray_pose: bool = True  # Use ray-based pose estimation (DA3 paper §3-4)
    device: str = "cuda:0"


@dataclass
class CloudConfig:
    conf_threshold_coef: float = 0.5
    max_points_per_frame: int = 50_000
    min_depth: float = 0.01
    max_depth: float = 10.0
    flying_pixel_gradient_mult: float = 5.0
    depth_edge_erosion_px: int = 2


@dataclass
class RegistrationConfig:
    pose_estimator: str = "kiss_matcher"
    kiss_resolution: float = 0.3
    max_points: int = 150_000
    min_inliers: int = 10
    max_translation_m: float = 20.0
    enable_skip_one_fallback: bool = True
    min_overlap_ratio: float = 0.3
    enable_early_exit: bool = True
    early_exit_min_inliers: int = 50
    scene_type: str = "indoor"
    bufferx_weights_dir: str = ""
    device: str = "cuda:0"


@dataclass
class AlignmentConfig:
    max_chain_drift_m: float = 5.0
    enable_loop_closure: bool = False


@dataclass
class FusionConfig:
    final_voxel_size: float = 0.02
    export_colors: bool = True
    tile_size_m: float = 50.0
    max_ram_points: int = 20_000_000
    enable_sor: bool = True  # Statistical outlier removal
    sor_k: int = 20  # k-neighbors for SOR
    sor_std_ratio: float = 2.0  # std multiplier for SOR threshold


@dataclass
class ResourceConfig:
    vram_headroom_mb: int = 512
    ram_headroom_mb: int = 1024
    poll_interval_sec: float = 2.0


@dataclass
class ScaleConfig:
    method: str = "anchor"
    scale_ratio_clamp_min: float = 0.5
    scale_ratio_clamp_max: float = 2.0
    cumulative_drift_warn: float = 0.3  # warn if |cum_scale - 1| > this


@dataclass
class PipelineConfig:
    input: InputConfig = field(default_factory=InputConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    da3: DA3Config = field(default_factory=DA3Config)
    clouds: CloudConfig = field(default_factory=CloudConfig)
    scale: ScaleConfig = field(default_factory=ScaleConfig)
    registration: RegistrationConfig = field(default_factory=RegistrationConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    resources: ResourceConfig = field(default_factory=ResourceConfig)


# ---------------------------------------------------------------------------
# Load / validate
# ---------------------------------------------------------------------------

def _merge_dict_into_dataclass(dc, d: dict):
    """Recursively update a dataclass from a dict, ignoring unknown keys."""
    for key, val in d.items():
        if not hasattr(dc, key):
            log.warning(f"Unknown config key ignored: {key}")
            continue
        attr = getattr(dc, key)
        if hasattr(attr, "__dataclass_fields__") and isinstance(val, dict):
            _merge_dict_into_dataclass(attr, val)
        else:
            setattr(dc, key, val)


def load_config(yaml_path: str) -> PipelineConfig:
    """Load a YAML file and return a validated PipelineConfig."""
    cfg = PipelineConfig()
    path = Path(yaml_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {yaml_path}")

    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    _merge_dict_into_dataclass(cfg, raw)
    _validate(cfg)
    log.info(f"Config loaded from {yaml_path}")
    return cfg


def _validate(cfg: PipelineConfig):
    """Sanity checks that catch obvious misconfigurations."""
    assert cfg.da3.process_res % 14 == 0, (
        f"process_res must be multiple of 14, got {cfg.da3.process_res}"
    )
    assert cfg.da3.overlap < cfg.da3.chunk_size, (
        f"overlap ({cfg.da3.overlap}) must be < chunk_size ({cfg.da3.chunk_size})"
    )
    assert cfg.da3.overlap >= 3, (
        f"overlap ({cfg.da3.overlap}) must be >= 3 for reliable scale calibration"
    )
    assert cfg.da3.chunk_size >= 4, (
        f"chunk_size ({cfg.da3.chunk_size}) must be >= 4"
    )
    assert cfg.clouds.min_depth < cfg.clouds.max_depth
    assert cfg.registration.min_inliers >= 3
    step = cfg.da3.chunk_size - cfg.da3.overlap
    assert step >= 1, f"chunk_size - overlap must be >= 1, got {step}"
    log.info("Config validation passed")


# ---------------------------------------------------------------------------
# Per-phase config hashing
# ---------------------------------------------------------------------------

def _hash_dict(d: dict) -> str:
    raw = json.dumps(d, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def compute_phase_hashes(
    cfg: PipelineConfig,
    image_list: list[str],
) -> dict[str, str]:
    """
    Compute deterministic hashes for each phase.

    Returns dict like {"phase0": "abc123...", "phase1": "def456...", ...}
    """
    h = {}

    h["phase0"] = _hash_dict({
        "images": sorted(image_list),
        "blur_threshold": cfg.preprocess.blur_threshold,
        "overexposure_pct": cfg.preprocess.overexposure_pct,
        "underexposure_pct": cfg.preprocess.underexposure_pct,
        "min_texture_gradient": cfg.preprocess.min_texture_gradient,
        "sort_method": cfg.preprocess.sort_method,
        "remove_duplicates": cfg.preprocess.remove_duplicates,
    })

    h["phase1"] = _hash_dict({
        "parent": h["phase0"],
        "process_res": cfg.da3.process_res,
        "chunk_size": cfg.da3.chunk_size,
        "overlap": cfg.da3.overlap,
        "model_dir": cfg.da3.model_dir,
    })

    h["phase2"] = _hash_dict({
        "parent": h["phase1"],
        "conf_threshold_coef": cfg.clouds.conf_threshold_coef,
        "max_points_per_frame": cfg.clouds.max_points_per_frame,
        "min_depth": cfg.clouds.min_depth,
        "max_depth": cfg.clouds.max_depth,
        "flying_pixel_gradient_mult": cfg.clouds.flying_pixel_gradient_mult,
        "depth_edge_erosion_px": cfg.clouds.depth_edge_erosion_px,
    })

    h["phase2_5"] = _hash_dict({
        "parent": h["phase1"],  # depends on depth outputs directly
        "scale_ratio_clamp_min": cfg.scale.scale_ratio_clamp_min,
        "scale_ratio_clamp_max": cfg.scale.scale_ratio_clamp_max,
    })

    h["phase3"] = _hash_dict({
        "parent_cloud": h["phase2"],
        "parent_scale": h["phase2_5"],
        "pose_estimator": cfg.registration.pose_estimator,
        "kiss_resolution": cfg.registration.kiss_resolution,
        "max_points": cfg.registration.max_points,
        "scene_type": cfg.registration.scene_type,
    })

    h["phase4"] = _hash_dict({
        "parent": h["phase3"],
        "max_chain_drift_m": cfg.alignment.max_chain_drift_m,
    })

    h["phase5"] = _hash_dict({
        "parent": h["phase4"],
        "final_voxel_size": cfg.fusion.final_voxel_size,
        "export_colors": cfg.fusion.export_colors,
    })

    return h
