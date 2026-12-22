"""CPU-only coefficient checks for the opt-in CUDA resize candidate."""
import numpy as np
import pytest

from video_preprocess.motion_blur.cuda_resize import axis_weights, row_bands


def resize_reference(source, height, width, mode):
    """Scalar two-pass transcript; independent of the device kernel."""
    xaxis = axis_weights(source.shape[2], width, mode)
    yaxis = axis_weights(source.shape[1], height, mode)
    temporary = np.empty((source.shape[0], source.shape[1], width, source.shape[3]), dtype=np.uint8)
    for x in range(width):
        start, count = int(xaxis.starts[x]), int(xaxis.counts[x])
        value = np.full(source[:, :, 0, :].shape, 1 << (xaxis.precision - 1), dtype=np.int64)
        for k in range(count):
            value += source[:, :, start + k, :].astype(np.int64) * int(xaxis.weights[x, k])
        temporary[:, :, x, :] = np.clip(value >> xaxis.precision, 0, 255).astype(np.uint8)
    result = np.empty((source.shape[0], height, width, source.shape[3]), dtype=np.uint8)
    for y in range(height):
        start, count = int(yaxis.starts[y]), int(yaxis.counts[y])
        value = np.full(temporary[:, 0, :, :].shape, 1 << (yaxis.precision - 1), dtype=np.int64)
        for k in range(count):
            value += temporary[:, start + k, :, :].astype(np.int64) * int(yaxis.weights[y, k])
        result[:, y, :, :] = np.clip(value >> yaxis.precision, 0, 255).astype(np.uint8)
    return result


@pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
def test_axis_cache_holds_only_readonly_geometry(mode):
    first = axis_weights(73, 19, mode)
    assert axis_weights(73, 19, mode) is first
    assert first.starts.dtype == np.int32 and first.weights.dtype == np.int16
    assert not first.weights.flags.writeable
    assert np.all(first.starts >= 0)
    assert np.all(first.starts + first.counts <= 73)
    assert 1 <= first.precision <= 22


@pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
def test_row_bands_bound_a_single_large_frame(mode):
    axis = axis_weights(4320, 448, mode)
    budget = 100 * 591 * 3
    bands = row_bands(axis, 591 * 3, budget)
    assert len(bands) > 1 and bands[0][0] == 0 and bands[-1][1] == 448
    assert all(left[1] == right[0] for left, right in zip(bands, bands[1:]))
    for top, bottom, first, stop in bands:
        assert (stop - first) * 591 * 3 <= budget
        assert np.all(axis.starts[top:bottom] >= first)
        assert np.all(axis.starts[top:bottom] + axis.counts[top:bottom] <= stop)


def test_too_small_scratch_is_explicit_error():
    with pytest.raises(ValueError, match="one output row"):
        row_bands(axis_weights(100, 3, "bicubic"), 9, 1)


@pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
@pytest.mark.parametrize("shape,size", [
    ((1, 1, 1, 1), (3, 7)), ((1, 3, 7, 3), (1, 1)),
    ((2, 9, 11, 3), (9, 11)), ((1, 9, 11, 1), (19, 23)),
    ((2, 73, 97, 3), (18, 25)), ((1, 73, 97, 1), (180, 239)),
    ((1, 53, 71, 3), (24, 31)), ((1, 64, 64, 3), (32, 32)),
])
def test_integer_coefficients_match_torch213_native_uint8(shape, size, mode):
    torch = pytest.importorskip("torch")
    if not torch.__version__.startswith("2.13."):
        pytest.skip("coefficient oracle is the separately validated Torch2.13 CPU path")
    torchvision = pytest.importorskip("torchvision")
    if not torchvision.__version__.startswith("0.28."):
        pytest.skip("coefficient oracle requires the validated torchvision0.28 implementation")
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms.v2.functional import resize

    source = np.random.default_rng(20261023).integers(0, 256, shape, dtype=np.uint8)
    tensor = torch.from_numpy(source).permute(0, 3, 1, 2)
    interpolation = {"bilinear": InterpolationMode.BILINEAR, "bicubic": InterpolationMode.BICUBIC}[mode]
    expected = resize(tensor, list(size), interpolation=interpolation, antialias=True)
    actual = resize_reference(source, *size, mode)
    assert np.array_equal(actual, expected.permute(0, 2, 3, 1).numpy())
