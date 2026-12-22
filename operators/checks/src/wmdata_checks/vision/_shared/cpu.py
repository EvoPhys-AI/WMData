from __future__ import annotations
from typing import Any
import av
import numpy as np
from .config import DETECTOR_CONFIG
from ..rgb_stripe.statistics import _stripe_axis_metrics,_scanline_axis_score
def _downsample(rgb: np.ndarray, max_side: int) -> np.ndarray:
    height, width = rgb.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return rgb
    rows = np.linspace(0, height - 1, max(8, round(height * scale))).astype(np.int64)
    columns = np.linspace(0, width - 1, max(8, round(width * scale))).astype(np.int64)
    return rgb[rows[:, None], columns]

def _analysis_array(frame: av.VideoFrame, max_side: int) -> np.ndarray:
    """Convert only a small RGB frame for screening; retain full frame for review."""
    scale = min(1.0, max_side / max(frame.width, frame.height))
    if scale < 1.0:
        width = max(8, round(frame.width * scale))
        height = max(8, round(frame.height * scale))
        frame = frame.reformat(width=width, height=height, format="rgb24")
    return frame.to_ndarray(format="rgb24")

def _coarse_mean(image: np.ndarray, max_side: int) -> np.ndarray:
    """Average-pool an image so fine texture cannot masquerade as scene structure."""
    height, width = image.shape[:2]
    step = max(1, round(max(height, width) / max_side))
    pooled_height, pooled_width = (height // step) * step, (width // step) * step
    if pooled_height < 2 or pooled_width < 2:
        return image.astype(np.float32, copy=False)
    return image[:pooled_height, :pooled_width].reshape(
        pooled_height // step, step, pooled_width // step, step
    ).mean(axis=(1, 3), dtype=np.float32)

def _laplacian_variance(gray: np.ndarray) -> float:
    """Variance of the 4-neighbour Laplacian on a coarse grayscale image."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    laplacian = (gray[1:-1, :-2] + gray[1:-1, 2:]
                 + gray[:-2, 1:-1] + gray[2:, 1:-1]
                 - 4.0 * gray[1:-1, 1:-1])
    return float(laplacian.var())

def _coarse_edge_fraction(gray: np.ndarray, threshold: float) -> float:
    """Fraction of coarse pixels next to a meaningful luminance change."""
    if gray.size == 0:
        return 0.0
    horizontal = np.abs(np.diff(gray, axis=1))
    vertical = np.abs(np.diff(gray, axis=0))
    edges = np.zeros_like(gray, dtype=bool)
    if horizontal.size:
        edges[:, 1:] |= horizontal >= threshold
        edges[:, :-1] |= horizontal >= threshold
    if vertical.size:
        edges[1:, :] |= vertical >= threshold
        edges[:-1, :] |= vertical >= threshold
    return float(edges.mean())

def _entropy(gray: np.ndarray) -> float:
    counts = np.bincount(np.clip(np.rint(gray), 0, 255).astype(np.uint8).ravel(), minlength=256)
    probabilities = counts[counts > 0] / counts.sum()
    return float(-(probabilities * np.log2(probabilities)).sum())

def _tile_mean_std(gray: np.ndarray, grid: int = 8) -> float:
    rows = [block for block in np.array_split(gray, min(grid, gray.shape[0]), axis=0) if block.size]
    means = [float(tile.mean()) for row in rows
             for tile in np.array_split(row, min(grid, row.shape[1]), axis=1) if tile.size]
    return float(np.std(means)) if means else 0.0

def _screen_frame(
        rgb: np.ndarray,
        config: dict[str, Any] = DETECTOR_CONFIG, *,
        include_stripe: bool = True) -> dict:
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        raise ValueError("RGB frame must be a non-empty HxWx3 numpy array")
    sample = _downsample(rgb, int(config["analysis_max_side"]))
    values = sample.astype(np.float32)
    gray = values[..., 0] * 0.2126 + values[..., 1] * 0.7152 + values[..., 2] * 0.0722
    black_fraction = float(np.mean(np.all(values <= config["black_channel_ceiling"], axis=2)))
    white_fraction = float(np.mean(np.all(values >= config["white_channel_floor"], axis=2)))
    luma_std = float(gray.std())
    entropy = _entropy(gray)
    gradients = []
    if gray.shape[1] > 1:
        gradients.append(np.abs(np.diff(gray, axis=1)).ravel())
    if gray.shape[0] > 1:
        gradients.append(np.abs(np.diff(gray, axis=0)).ravel())
    all_gradients = np.concatenate(gradients) if gradients else np.zeros(1)
    edge_fraction = float(np.mean(all_gradients >= config["edge_gradient_threshold"]))
    p01, p99 = np.percentile(gray, [1, 99])
    dynamic_range = float(p99 - p01)
    tile_std = _tile_mean_std(gray)
    coarse = _coarse_mean(gray, int(config["coarse_max_side"]))
    coarse_luma_mean = float(coarse.mean())
    coarse_entropy = _entropy(coarse)
    coarse_dark_coverage = float(np.mean(coarse <= config["dark_luma_ceiling"]))
    coarse_bright_coverage = float(np.mean(coarse >= config["bright_luma_floor"]))
    coarse_laplacian_var = _laplacian_variance(coarse)
    coarse_edge_fraction = _coarse_edge_fraction(
        coarse, float(config["coarse_edge_gradient_threshold"]))
    stripe_score = stripe_profile_coverage = scanline_score = 0.0
    stripe_axis = 0
    selected_stripe = dict(chroma_amplitude=0.0, boundary_fraction=0.0, periodic_peak_fraction=0.0, profile_coherence=0.0)
    if include_stripe:
        stripe_metrics = [
            _stripe_axis_metrics(sample, 0,
                                 float(config.get("stripe_profile_residual_max", 32.0))),
            _stripe_axis_metrics(sample, 1,
                                 float(config.get("stripe_profile_residual_max", 32.0))),
        ]
        stripe_axis = max(range(2), key=lambda axis: stripe_metrics[axis]["score"])
        selected_stripe = stripe_metrics[stripe_axis]
        stripe_score = float(selected_stripe["score"])
        stripe_profile_coverage = float(selected_stripe["profile_coverage"])
        scanline_score = max(_scanline_axis_score(sample, 0, config),
                             _scanline_axis_score(sample, 1, config))
    features = {"black_fraction": black_fraction, "white_fraction": white_fraction,
                "luma_std": luma_std, "entropy": entropy, "edge_fraction": edge_fraction,
                "dynamic_range": dynamic_range, "tile_mean_std": tile_std,
                "coarse_luma_mean": coarse_luma_mean,
                "coarse_entropy": coarse_entropy,
                "coarse_dark_coverage": coarse_dark_coverage,
                "coarse_bright_coverage": coarse_bright_coverage,
                "coarse_laplacian_var": coarse_laplacian_var,
                "coarse_edge_fraction": coarse_edge_fraction,
                "stripe_score": stripe_score,
                "stripe_axis": float(stripe_axis),
                "stripe_profile_coverage": stripe_profile_coverage,
                "stripe_chroma_amplitude": float(selected_stripe["chroma_amplitude"]),
                "stripe_boundary_fraction": float(selected_stripe["boundary_fraction"]),
                "stripe_periodic_peak_fraction": float(
                    selected_stripe["periodic_peak_fraction"]),
                "stripe_profile_coherence": float(selected_stripe["profile_coherence"]),
                "scanline_score": scanline_score}
    return features

def _native_candidate_features(rgb: np.ndarray, config: dict[str, Any]) -> dict[str, float]:
    """Measure candidate dominance and scene structure before downsampling hides it."""
    values = rgb.astype(np.float32)
    gray = values[..., 0] * 0.2126 + values[..., 1] * 0.7152 + values[..., 2] * 0.0722
    black_fraction = float(np.mean(np.all(values <= config["black_channel_ceiling"], axis=2)))
    white_fraction = float(np.mean(np.all(values >= config["white_channel_floor"], axis=2)))

    grid = max(1, int(config["audit_tile_grid"]))
    row_blocks = [block for block in np.array_split(gray, min(grid, gray.shape[0]), axis=0)
                  if block.size]
    tiles = [tile for row in row_blocks
             for tile in np.array_split(row, min(grid, row.shape[1]), axis=1)
             if tile.size]
    tile_medians = np.asarray([float(np.median(tile)) for tile in tiles], dtype=np.float32)
    dark_tile_fraction = float(np.mean(tile_medians <= config["dark_luma_ceiling"]))
    bright_tile_fraction = float(np.mean(tile_medians >= config["bright_luma_floor"]))

    # Average pooling to a larger scale than the initial 32-pixel screen keeps
    # object/room boundaries while suppressing individual sensor-noise pixels.
    # A moderate amount of such structure is evidence for a usable scene.  A
    # nearly flat image remains a candidate, while extremely dense fine texture
    # alone is not treated as scene evidence.
    audit_gray = _coarse_mean(gray, int(config["audit_max_side"]))
    structure_gray = _coarse_mean(audit_gray, int(config["analysis_max_side"]))
    audit_laplacian_var = _laplacian_variance(structure_gray)
    audit_edge_fraction = _coarse_edge_fraction(
        structure_gray, float(config["audit_scene_edge_gradient_threshold"]))
    scene_structure = (
        config["audit_scene_laplacian_var_min"] <= audit_laplacian_var
        <= config["audit_scene_laplacian_var_max"]
        and config["audit_scene_edge_fraction_min"] <= audit_edge_fraction
        <= config["audit_scene_edge_fraction_max"]
    )
    return {
        "native_black_fraction": black_fraction,
        "native_white_fraction": white_fraction,
        "native_dark_tile_fraction": dark_tile_fraction,
        "native_bright_tile_fraction": bright_tile_fraction,
        "audit_laplacian_var": audit_laplacian_var,
        "audit_edge_fraction": audit_edge_fraction,
        "audit_scene_structure": float(scene_structure),
    }
