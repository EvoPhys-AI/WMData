from __future__ import annotations
from typing import Any
import numpy as np
from .._shared.config import DETECTOR_CONFIG
def _stripe_axis_metrics(rgb: np.ndarray, axis: int,
                         residual_max: float = 32.0) -> dict[str, float]:
    """Measure full-frame, repeated chromatic bands along one image axis."""
    values = rgb.astype(np.float32)
    if axis == 0:  # horizontal bands: collapse width
        profile = values.mean(axis=1)
        within = values.std(axis=1).mean()
    else:  # vertical bands: collapse height
        profile = values.mean(axis=0)
        within = values.std(axis=0).mean()
    if profile.shape[0] < 12:
        return {"score": 0.0, "profile_coverage": 0.0,
                "chroma_amplitude": 0.0, "boundary_fraction": 0.0,
                "periodic_peak_fraction": 0.0, "profile_coherence": 0.0}
    chroma = profile - profile.mean(axis=1, keepdims=True)
    chroma_amplitude = float(np.sqrt(np.mean(np.square(chroma))))
    deltas = np.linalg.norm(np.diff(chroma, axis=0), axis=1)
    strong_boundaries = float(np.mean(deltas >= 28.0))
    centered = chroma - chroma.mean(axis=0, keepdims=True)
    power = np.square(np.abs(np.fft.rfft(centered, axis=0))).sum(axis=1)
    if power.size <= 2 or float(power[1:].sum()) <= 1e-8:
        peak_fraction = 0.0
    else:
        peak_fraction = float(power[2:].max(initial=0.0) / power[1:].sum())
    # A corruption band tends to span the orthogonal axis. Natural objects have
    # much more within-band variation than their collapsed band profile.
    coherence = chroma_amplitude / max(float(within), 1.0)
    amplitude_term = min(1.0, chroma_amplitude / 48.0)
    boundary_term = min(1.0, strong_boundaries / 0.18)
    periodic_term = min(1.0, peak_fraction / 0.50)
    coherence_term = min(1.0, coherence / 1.35)
    score = float(0.30 * amplitude_term + 0.25 * boundary_term
                  + 0.25 * periodic_term + 0.20 * coherence_term)
    # A real full-frame band is nearly constant along its long direction.
    # Natural scenes can have a strong average colour profile while retaining
    # substantial local variation; those pixels fail this residual test.
    if axis == 0:
        residual = np.linalg.norm(values - profile[:, None, :], axis=2)
    else:
        residual = np.linalg.norm(values - profile[None, :, :], axis=2)
    profile_coverage = float(np.mean(residual <= residual_max))
    return {"score": score, "profile_coverage": profile_coverage,
            "chroma_amplitude": chroma_amplitude,
            "boundary_fraction": strong_boundaries,
            "periodic_peak_fraction": peak_fraction,
            "profile_coherence": coherence}

def _scanline_axis_score(rgb: np.ndarray, axis: int,
                         config: dict[str, Any] = DETECTOR_CONFIG) -> float:
    """Score dense scanline corruption along one image axis.

    ``axis=0`` measures horizontal rows (vertical differences); ``axis=1``
    measures vertical columns.  A real scanline fault changes many pixels in
    the same row/column together, yielding strong directional anisotropy and a
    large fraction of coherent boundaries.  Ordinary scene edges affect only
    a few boundaries and therefore score near zero.
    """
    values = rgb.astype(np.float32)
    gray = values[..., 0] * 0.2126 + values[..., 1] * 0.7152 + values[..., 2] * 0.0722
    primary = np.abs(np.diff(gray, axis=axis))
    orthogonal = np.abs(np.diff(gray, axis=1 - axis))
    if primary.size == 0:
        return 0.0
    primary_mean = float(primary.mean())
    orthogonal_mean = float(orthogonal.mean()) if orthogonal.size else 0.0
    anisotropy = primary_mean / max(orthogonal_mean, 1.0)
    line_mean = primary.mean(axis=1 - axis)
    line_std = primary.std(axis=1 - axis)
    ratio = line_mean / np.maximum(line_std, 1.0)
    coherent_fraction = float(np.mean(
        (line_mean >= config["scanline_gradient_threshold"])
        & (ratio >= config["scanline_coherence_ratio"])))
    anisotropy_term = np.clip(
        (anisotropy - config["scanline_anisotropy_offset"])
        / config["scanline_anisotropy_scale"], 0.0, 1.0)
    gradient_term = np.clip(
        (primary_mean - config["scanline_gradient_offset"])
        / config["scanline_gradient_scale"], 0.0, 1.0)
    coherence_term = np.clip(
        coherent_fraction / config["scanline_coherent_fraction_scale"], 0.0, 1.0)
    return float(0.40 * anisotropy_term + 0.25 * gradient_term
                 + 0.35 * coherence_term)
