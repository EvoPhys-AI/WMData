"""Pixel-exact CUDA parity for OpenCV quantization, rounding and borders."""
import os
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from wmdata_global_pinhole_video.remap import make_remapper


def test_backend_selection_is_explicit():
    reference = object()
    assert make_remapper(reference, "cpu") is reference
    with pytest.raises(ValueError, match="backend"):
        make_remapper(reference, "invalid")


@pytest.mark.skipif(os.environ.get("WMDATA_RUN_CUDA") != "1", reason="explicit CUDA validation")
@pytest.mark.parametrize("map_kind", ["random", "boundaries", "ties", "fixed"])
def test_cuda_pixels_equal_opencv(map_kind):
    rng = np.random.default_rng(20261023)
    image = rng.integers(0, 256, (47, 63, 3), dtype=np.uint8)
    x = rng.uniform(-2, 65, (71, 89)).astype(np.float32)
    y = rng.uniform(-2, 49, x.shape).astype(np.float32)
    if map_kind == "boundaries":
        values = np.array([-40000, -1.1, -1, -0.99, -0.51, -0.5, -1/64,
                           0, 1/64, 62, 62.99, 63, 40000, np.nan, np.inf], np.float32)
        x = np.broadcast_to(values, (19, len(values))).copy()
        y = np.broadcast_to(values[:, None], (len(values), 19)).T.copy()
    elif map_kind == "ties":
        x = np.arange(-63, 127, dtype=np.float32)[None, :] / 64
        x = np.repeat(x, 40, axis=0)
        y = np.repeat((np.arange(40, dtype=np.float32) / 64)[:, None], x.shape[1], axis=1)
    if map_kind == "fixed":
        x, y = cv2.convertMaps(x, y, cv2.CV_16SC2)
    rectification = SimpleNamespace(map1=x, map2=y,
                                    validate_source_image=lambda _: None)
    remapper = make_remapper(rectification, "cuda")
    uploaded_xy, uploaded_fraction = remapper.xy, remapper.fraction
    for frame in (image, 255-image, np.zeros_like(image), np.full_like(image, 255)):
        expected = cv2.remap(frame, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        np.testing.assert_array_equal(remapper.apply(frame), expected)
    assert remapper.xy is uploaded_xy and remapper.fraction is uploaded_fraction
