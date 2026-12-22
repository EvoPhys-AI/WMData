"""Production motion-blur detection."""

from .config import MotionBlurConfig, load_motion_blur_config


def run_detection(*args, **kwargs):
    from .pipeline import run_detection as _run_detection

    return _run_detection(*args, **kwargs)

__all__ = ["MotionBlurConfig", "load_motion_blur_config", "run_detection"]
