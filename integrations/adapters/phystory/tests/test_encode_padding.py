"""Real CausalConv3d CPU gates for scoped implicit spatial padding."""
import importlib.util
import os
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace

import pytest
torch = pytest.importorskip("torch")

from wmtrain.vae_fused.encode_padding import EncodeSpatialPadding


@pytest.fixture
def causal(monkeypatch):
    if 'WMTRAIN_MODEL_ROOT' not in os.environ:
        pytest.skip('Set WMTRAIN_MODEL_ROOT to run external PhyStory model contract tests')
    path = Path(os.environ['WMTRAIN_MODEL_ROOT']) / 'diffsynth/models/wan_video_vae.py'
    spec = importlib.util.spec_from_file_location('padding_test_wan_video_vae', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, 'diffsynth.models.wan_video_vae', module)
    return module.CausalConv3d


def vae_for(conv, post=None, decoder=None):
    return SimpleNamespace(model=SimpleNamespace(
        encoder=torch.nn.Sequential(conv),
        conv1=torch.nn.Identity() if post is None else post,
        decoder=torch.nn.Identity() if decoder is None else decoder))


CASES = [
    ('first_t1', 1, None, 3, 1, 1, 1, 1, True),
    ('later_t4_partial_cache', 4, 1, 3, 1, 1, 1, 1, True),
    ('later_t4_full_cache', 4, 2, 3, 1, 1, 1, 1, True),
    ('later_t4_crop_cache', 4, 3, 3, 1, 1, 1, 1, True),
    ('spatial_stride2', 4, 2, 3, 1, (1, 2, 2), 1, 1, True),
    ('temporal_stride2_no_spatial_pad', 4, 2, (3, 1, 1), (1, 0, 0),
     (2, 1, 1), 1, 1, True),
    ('no_padding_ignores_cache', 4, 2, 1, 0, 1, 1, 1, True),
    ('groups_dilation_no_bias', 4, 2, 3, (1, 2, 2), 1, (1, 2, 2), 2, False),
]


@pytest.mark.parametrize('dtype', [torch.float64, torch.float32])
@pytest.mark.parametrize('name,frames,cache_frames,kernel,padding,stride,dilation,groups,bias',
                         CASES, ids=[case[0] for case in CASES])
def test_real_causal_conv_matches_original(causal, dtype, name, frames, cache_frames,
                                         kernel, padding, stride, dilation, groups, bias):
    torch.manual_seed(20261024)
    conv = causal(4, 4, kernel, padding=padding, stride=stride,
                  dilation=dilation, groups=groups, bias=bias).to(dtype=dtype)
    x = torch.randn(2, 4, frames, 7, 9, dtype=dtype)
    cache = None if cache_frames is None else torch.randn(2, 4, cache_frames, 7, 9, dtype=dtype)
    x_before = x.clone()
    cache_before = None if cache is None else cache.clone()
    original = conv.forward
    expected = original(x, cache)
    patch = EncodeSpatialPadding(vae_for(conv))
    with patch:
        actual = conv(x, cache)
    tolerance = 1e-13 if dtype == torch.float64 else 2e-6
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    assert actual.dtype == expected.dtype and actual.device == expected.device
    assert torch.equal(x, x_before)
    assert cache is None or torch.equal(cache, cache_before)
    assert conv.forward == original
    stats = patch.statistics()
    assert stats['calls'] == 1 and not stats['enabled']
    assert stats['cache_calls'] == int(cache is not None and conv._padding[4] > 0)
    temporal = conv._padding[4] - (cache_frames if stats['cache_calls'] else 0)
    assert stats['temporal_pad_calls'] == int(temporal > 0)
    assert stats['temporal_crop_calls'] == int(temporal < 0)
    assert stats['zero_temporal_pad_calls'] == int(temporal == 0)
    assert stats['spatial_pad_calls'] == int(bool(conv._padding[0] or conv._padding[2]))
    assert stats['no_spatial_pad_calls'] == 1 - stats['spatial_pad_calls']


def test_dtype_cast_and_noncontiguous_input_match(causal):
    torch.manual_seed(20261024)
    conv = causal(2, 3, 3, padding=1).double()
    x = torch.randn(1, 2, 4, 9, 7, dtype=torch.float32).transpose(3, 4)
    cache = torch.randn(1, 2, 2, 7, 9, dtype=torch.float64)
    expected = conv(x, cache)
    with EncodeSpatialPadding(vae_for(conv)):
        actual = conv(x, cache)
    torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-13)
    assert actual.dtype == torch.float64


def test_scopes_encoder_and_postconv_only_and_restores_on_error(causal):
    encoder = causal(2, 2, 3, padding=1)
    post = causal(2, 2, 1)
    decoder = causal(2, 2, 3, padding=1)
    native = encoder.forward
    original_calls = []

    def saved_forward(module, x, cache_x=None):
        original_calls.append(x.shape[2])
        return native(x, cache_x)

    encoder.forward = MethodType(saved_forward, encoder)
    original = encoder.forward
    decoder_original = decoder.forward
    patch = EncodeSpatialPadding(vae_for(encoder, post, decoder))
    x = torch.randn(1, 2, 1, 5, 7)
    expected = encoder(x)
    with pytest.raises(RuntimeError, match='video encode failed'):
        with patch:
            torch.testing.assert_close(encoder(x), expected)
            post(x)
            assert decoder.forward == decoder_original
            raise RuntimeError('video encode failed')
    assert encoder.forward is original
    assert decoder.forward == decoder_original
    assert original_calls == [1]
    assert patch.statistics()['modules'] == 2
    assert patch.statistics()['calls'] == 2
    assert not patch.statistics()['enabled']
    # A subsequent memory-image call is the untouched pre-existing forward.
    encoder(x)
    assert original_calls == [1, 1]
    assert patch.statistics()['calls'] == 2


def test_enable_disable_reuse_captures_current_forward(causal):
    conv = causal(2, 2, 3, padding=1)
    patch = EncodeSpatialPadding(vae_for(conv))
    x = torch.randn(1, 2, 4, 5, 7)
    expected = conv(x)
    patch.enable()
    torch.testing.assert_close(conv(x), expected)
    patch.disable()
    native = conv.forward

    def current(module, value, cache_x=None):
        return native(value, cache_x) + 1

    conv.forward = MethodType(current, conv)
    current_forward = conv.forward
    with patch:
        torch.testing.assert_close(conv(x), expected)
    assert conv.forward is current_forward
    assert patch.statistics()['calls'] == 2
    assert not torch.cuda.is_initialized()
