"""Baseline chromatic checks plus native multiscale scanline evidence."""
import cv2
from . import statistics as baseline
from .decision import screen_label,finish_label


def check(frame, rgb, config, decision=None):
    if decision is None:
        raise ValueError("Stripe requires shared screen evidence")
    score = 0.0
    height, width = rgb.shape[:2]
    for axis in (0, 1):
        across = min(config['stripe_cross_samples'], width if axis == 0 else height)
        for divisor in (1, 2, 4, 8):
            along = max(3, (height if axis == 0 else width)//divisor)
            sample = cv2.resize(rgb, (across, along) if axis == 0 else (along, across), interpolation=cv2.INTER_AREA)
            score = max(score, baseline._scanline_axis_score(sample, axis))
    label = finish_label(decision['stripe'], score, decision['black'], decision['white'], config)
    return label, {'native_scanline_score': score}
