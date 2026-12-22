from dataclasses import replace
from types import SimpleNamespace

import pytest

from video_preprocess.motion_blur.arniqa import configure_precision
from video_preprocess.motion_blur.config import MotionBlurConfig, validate_motion_blur_config


def fake_torch():
    state = {"matmul": "high"}
    return SimpleNamespace(
        backends=SimpleNamespace(mudnn=SimpleNamespace(allow_tf32=True),
                                 cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
                                 cudnn=SimpleNamespace(allow_tf32=True)),
        set_float32_matmul_precision=lambda value: state.update(matmul=value),
        get_float32_matmul_precision=lambda: state["matmul"])


def test_strict_musa_changes_and_records_effective_backend_state():
    torch = fake_torch()
    result = configure_precision(torch, "strict_fp32", "musa:0")
    assert torch.backends.mudnn.allow_tf32 is False
    assert result["mudnn_allow_tf32"] is False
    assert result["float32_matmul_precision"] == "highest"


def test_legacy_precision_keeps_runtime_state_for_baseline_comparison():
    torch = fake_torch()
    result = configure_precision(torch, "runtime_default", "musa:0")
    assert result["mudnn_allow_tf32"] is True
    assert result["float32_matmul_precision"] == "high"


def test_strict_cuda_disables_both_tf32_backends():
    torch = fake_torch()
    result = configure_precision(torch, "strict_fp32", "cuda:0")
    assert result["cuda_matmul_allow_tf32"] is result["cudnn_allow_tf32"] is False


def test_unregistered_musa_backend_is_not_silently_accepted():
    torch = fake_torch()
    del torch.backends.mudnn
    with pytest.raises(RuntimeError, match="registered"):
        configure_precision(torch, "strict_fp32", "musa:0")


def test_unknown_precision_policy_rejected_in_config_and_execution():
    config = MotionBlurConfig()
    with pytest.raises(ValueError, match="precision_policy"):
        validate_motion_blur_config(replace(config, quality=replace(config.quality, precision_policy="fast")))
    with pytest.raises(ValueError, match="unsupported"):
        configure_precision(fake_torch(), "fast", "musa:0")
