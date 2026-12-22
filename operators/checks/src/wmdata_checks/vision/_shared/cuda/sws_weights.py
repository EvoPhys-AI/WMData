"""Clean-room fixed-point 1D tent-filter resampling weights (Apache-2.0).

Computes separable integer linear/tent interpolation tables with exact
partition-of-unity sum ``1 << fractional_bits`` and clamped boundary taps.
"""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np


@lru_cache(maxsize=None)
def bilinear_weights(
    source: int,
    target: int,
    source_position: int = 128,
    target_position: int = 128,
    fractional_bits: int = 14,
    alignment: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    if source < 3 or target < 3:
        raise ValueError("source and target lengths must be at least 3")
    if alignment < 1:
        raise ValueError("alignment must be positive")

    unit = 1 << fractional_bits
    scale = source / target
    src_phase = source_position / 256.0
    dst_phase = target_position / 256.0

    if source == target and source_position == target_position:
        eff_align = 1 if alignment == 2 else min(alignment, source)
        positions = np.minimum(np.arange(target, dtype=np.int32), source - eff_align)
        weights = np.zeros((target, eff_align), dtype=np.int16)
        for row_idx in range(target):
            weights[row_idx, row_idx - int(positions[row_idx])] = unit
        return positions, weights

    support = max(1.0, scale)
    raw_starts: list[int] = []
    raw_rows: list[np.ndarray] = []
    max_taps = 1

    for out_idx in range(target):
        center = (out_idx + dst_phase) * scale - src_phase
        k_min = math.floor(center - support) + 1
        k_max = math.ceil(center + support) - 1
        if k_max < k_min:
            k_min = k_max = round(center)

        # Fold out-of-bounds taps onto the nearest valid edge pixel [0, source - 1].
        folded: dict[int, float] = {}
        for tap in range(k_min, k_max + 1):
            dist = abs(tap - center) / support
            w = max(0.0, 1.0 - dist)
            if w <= 0.0:
                continue
            clamped = 0 if tap < 0 else (source - 1 if tap >= source else tap)
            folded[clamped] = folded.get(clamped, 0.0) + w

        if not folded:
            clamped = min(max(round(center), 0), source - 1)
            folded[clamped] = 1.0

        total = sum(folded.values())
        # Prune negligible edge taps (< 0.2% of kernel mass) before determining window width.
        kept = {k: v for k, v in folded.items() if v / total > 0.002}
        if not kept:
            best_k = max(folded, key=folded.__getitem__)
            kept = {best_k: folded[best_k]}

        start = min(kept)
        end = max(kept)
        length = end - start + 1
        vec = np.zeros(length, dtype=np.float64)
        for k, v in kept.items():
            vec[k - start] = v
        vec /= vec.sum()

        raw_starts.append(start)
        raw_rows.append(vec)
        if length > max_taps:
            max_taps = length

    eff_align = 1 if (max_taps == 1 and alignment == 2) else alignment
    width = min(((max_taps + eff_align - 1) // eff_align) * eff_align, source)

    positions = np.empty(target, dtype=np.int32)
    output = np.zeros((target, width), dtype=np.int16)

    for out_idx, (start, vec) in enumerate(zip(raw_starts, raw_rows)):
        pos = min(max(start, 0), source - width)
        positions[out_idx] = pos
        padded = np.zeros(width, dtype=np.float64)
        offset = start - pos
        for local_i, val in enumerate(vec):
            dst_i = min(max(offset + local_i, 0), width - 1)
            padded[dst_i] += val
        padded /= padded.sum()
        # Cumulative rounding preserves non-negativity and exact sum == unit.
        cum = np.rint(np.cumsum(padded) * unit).astype(np.int64)
        cum[-1] = unit
        quantized = np.diff(np.concatenate(([0], cum)))
        output[out_idx] = quantized.astype(np.int16)

    return positions, output
