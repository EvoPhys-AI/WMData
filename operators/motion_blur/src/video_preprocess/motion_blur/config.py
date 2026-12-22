from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class QualityConfig:
    preprocessing_backend: str = "cpu_tensor"
    device: str = "cuda:0"
    batch_size: int = 16
    prefetch_batches: int = 2
    resize_short_edge: int = 448
    cpu_threads: int = 16
    ffprobe: str = "ffprobe"
    # Enforce deterministic strict FP32 accumulation by default; retain runtime_default opt-in.
    precision_policy: str = "strict_fp32"
    encoder_weights: str = field(
        default_factory=lambda: os.environ.get(
            "WMDATA_ARNIQA_ENCODER_WEIGHTS", "models/ARNIQA/ARNIQA.pth"
        )
    )
    encoder_sha256: str = (
        "ad2022e59b1040d5bab24f9325c10d0215956a2061248a36c15edaec3e60fcd1"
    )
    regressor_weights: str = field(
        default_factory=lambda: os.environ.get(
            "WMDATA_ARNIQA_REGRESSOR_WEIGHTS", "models/ARNIQA/regressor_csiq.pth"
        )
    )
    regressor_sha256: str = (
        "d2c370bf889359cd759112aace2dad00b0509f0349f26bea347a5ff3450233fc"
    )


@dataclass(frozen=True)
class TemporalConfig:
    baseline_window_s: float = 8.0
    baseline_guard_s: float = 0.25
    minimum_mad_scale: float = 0.01


@dataclass(frozen=True)
class VisualEvidenceConfig:
    quality_drop_min: float = 0.02
    laplacian_ratio_max: float = 0.60
    tenengrad_ratio_max: float = 0.90
    minimum_evidence_duration_s: float = 0.05
    sharpness_resize_short_edge: int = 180


@dataclass(frozen=True)
class CvcudaCpuFallbackConfig:
    enabled: bool = True
    quality_drop_margin: float = 0.005
    minimum_duration_margin_frames: float = 1.0


@dataclass(frozen=True)
class MotionBlurConfig:
    quality: QualityConfig = field(default_factory=QualityConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    visual_evidence: VisualEvidenceConfig = field(default_factory=VisualEvidenceConfig)
    cvcuda_cpu_fallback: CvcudaCpuFallbackConfig = field(
        default_factory=CvcudaCpuFallbackConfig
    )


DEFAULT_MOTION_BLUR_CONFIG = MotionBlurConfig()


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"config section {name!r} must be a mapping")
    return value


def load_motion_blur_config(path: str | Path) -> MotionBlurConfig:
    import yaml

    with Path(path).expanduser().open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("top-level config must be a mapping")

    supported = {
        "quality",
        "temporal",
        "visual_evidence",
        "cvcuda_cpu_fallback",
    }
    unknown = sorted(set(raw) - supported)
    if unknown:
        raise ValueError(f"unknown config sections: {', '.join(unknown)}")

    config = MotionBlurConfig(
        quality=QualityConfig(**_section(raw, "quality")),
        temporal=TemporalConfig(**_section(raw, "temporal")),
        visual_evidence=VisualEvidenceConfig(**_section(raw, "visual_evidence")),
        cvcuda_cpu_fallback=CvcudaCpuFallbackConfig(
            **_section(raw, "cvcuda_cpu_fallback")
        ),
    )
    validate_motion_blur_config(config)
    return config


def validate_motion_blur_config(config: MotionBlurConfig) -> None:
    quality = config.quality
    if quality.precision_policy not in {"strict_fp32", "runtime_default"}:
        raise ValueError("quality.precision_policy must be strict_fp32 or runtime_default")
    if quality.preprocessing_backend not in {
        "cpu_tensor",
        "cuda_tensor",
        "cvcuda_pillow_cubic",
    }:
        raise ValueError(
            "quality.preprocessing_backend must be cpu_tensor, cuda_tensor or "
            "cvcuda_pillow_cubic"
        )
    if quality.preprocessing_backend == "cuda_tensor" and not quality.device.startswith("cuda"):
        raise ValueError("cuda_tensor requires a CUDA device")
    if quality.preprocessing_backend == "cvcuda_pillow_cubic" and not (
        quality.device.startswith("cuda") or quality.device.startswith("musa")
    ):
        raise ValueError("cvcuda_pillow_cubic requires a CUDA or MUSA device")
    if quality.batch_size < 1 or quality.prefetch_batches < 1:
        raise ValueError("quality batch_size and prefetch_batches must be positive")
    if quality.resize_short_edge < 1 or quality.cpu_threads < 1:
        raise ValueError("quality resize_short_edge and cpu_threads must be positive")

    temporal = config.temporal
    if temporal.baseline_window_s <= 0:
        raise ValueError("temporal.baseline_window_s must be positive")
    if not 0 <= temporal.baseline_guard_s < temporal.baseline_window_s / 2:
        raise ValueError(
            "temporal.baseline_guard_s must be in [0, baseline_window_s / 2)"
        )
    if temporal.minimum_mad_scale <= 0:
        raise ValueError("temporal.minimum_mad_scale must be positive")

    evidence = config.visual_evidence
    if evidence.quality_drop_min < 0:
        raise ValueError("quality_drop_min cannot be negative")
    if evidence.laplacian_ratio_max <= 0 or evidence.tenengrad_ratio_max <= 0:
        raise ValueError("sharpness ratio thresholds must be positive")
    if evidence.minimum_evidence_duration_s <= 0:
        raise ValueError("minimum_evidence_duration_s must be positive")
    if evidence.sharpness_resize_short_edge < 3:
        raise ValueError("sharpness_resize_short_edge must be at least 3")

    fallback = config.cvcuda_cpu_fallback
    if fallback.quality_drop_margin < 0:
        raise ValueError("fallback quality_drop_margin cannot be negative")
    if fallback.minimum_duration_margin_frames < 0:
        raise ValueError("fallback minimum_duration_margin_frames cannot be negative")
