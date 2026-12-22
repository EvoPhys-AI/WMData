"""Actual encoder down-block CPU gates for scoped shortcut-copy elision."""
from copy import deepcopy
import importlib.util
import os
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace

import pytest
torch = pytest.importorskip("torch")

from wmtrain.vae_fused.encode_shortcut import EncodeShortcutNoClone


@pytest.fixture
def classes(monkeypatch):
    if 'WMTRAIN_MODEL_ROOT' not in os.environ:
        pytest.skip('Set WMTRAIN_MODEL_ROOT to run external PhyStory model contract tests')
    path = Path(os.environ['WMTRAIN_MODEL_ROOT']) / 'diffsynth/models/wan_video_vae.py'
    spec = importlib.util.spec_from_file_location('shortcut_test_wan_video_vae', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, 'diffsynth.models.wan_video_vae', module)
    return module


def vae_for(encoder, decoder=None):
    return SimpleNamespace(model=SimpleNamespace(
        encoder=torch.nn.Sequential(encoder),
        decoder=torch.nn.Identity() if decoder is None else decoder))


def input_tensor(shape, layout, dtype):
    if layout == 'noncontiguous':
        x = torch.randn(*shape[:-2], shape[-1], shape[-2], dtype=dtype).transpose(-1, -2)
        assert not x.is_contiguous()
        return x
    x = torch.randn(*shape, dtype=dtype)
    return x.contiguous(memory_format=torch.channels_last_3d) if layout == 'channels_last' else x


def compare_cache(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        if b is None:
            assert a is None
        else:
            assert a.shape == b.shape and a.dtype == b.dtype
            torch.testing.assert_close(a, b, rtol=1e-13, atol=1e-13)


CASES = [
    ('same_channels_no_down', 4, 4, False, False),
    ('spatial_down', 4, 8, False, True),
    ('temporal_and_spatial_down', 4, 8, True, True),
]


@pytest.mark.parametrize('layout', ['contiguous', 'channels_last', 'noncontiguous'])
@pytest.mark.parametrize('name,in_dim,out_dim,temporal,down', CASES, ids=[row[0] for row in CASES])
def test_actual_down_block_first_and_later_cache_match_without_input_mutation(
        classes, layout, name, in_dim, out_dim, temporal, down):
    torch.manual_seed(20261024)
    original = classes.Down_ResidualBlock(in_dim, out_dim, 0., 2,
        temperal_downsample=temporal, down_flag=down).double().eval()
    candidate = deepcopy(original)
    if layout == 'channels_last':
        for module in (original, candidate):
            for layer in module.modules():
                if isinstance(layer, torch.nn.Conv3d):
                    layer.to(memory_format=torch.channels_last_3d)
                elif isinstance(layer, torch.nn.Conv2d):
                    layer.to(memory_format=torch.channels_last)
    original_forward = candidate.forward
    state = EncodeShortcutNoClone(vae_for(candidate))
    reference_cache = [None] * classes.count_conv3d(original)
    candidate_cache = [None] * len(reference_cache)
    element_count = 0
    with torch.no_grad(), state:
        for frames in (1, 4, 4):
            x = input_tensor((2, in_dim, frames, 8, 12), layout, torch.float64)
            before, version = x.clone(), x._version
            old_cache = [(value, value.clone(), value._version) for value in candidate_cache if value is not None]
            expected, reference_cache, expected_index = original(x, reference_cache, [0])
            actual, returned_cache, actual_index = candidate(x, candidate_cache, [0])
            assert returned_cache is candidate_cache
            assert actual_index == expected_index
            torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-13)
            compare_cache(candidate_cache, reference_cache)
            assert torch.equal(x, before) and x._version == version
            for old, snapshot, old_version in old_cache:
                assert torch.equal(old, snapshot) and old._version == old_version
            element_count += x.numel()
    assert candidate.forward == original_forward
    assert state.statistics() == {'modules': 1, 'enabled': False, 'calls': 3,
        'skipped_clone_elements': element_count, 'skipped_clone_bytes': element_count * 8}
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('layout', ['contiguous', 'channels_last', 'noncontiguous'])
def test_actual_no_cache_forward_matches_original(classes, layout):
    torch.manual_seed(20261024)
    block = classes.Down_ResidualBlock(4, 8, 0., 2, down_flag=True).double().eval()
    x = input_tensor((2, 4, 4, 8, 12), layout, torch.float64)
    before, version = x.clone(), x._version
    with torch.no_grad():
        expected = block(x, None, [0])
        with EncodeShortcutNoClone(vae_for(block)):
            actual = block(x, None, [0])
    torch.testing.assert_close(actual[0], expected[0], rtol=1e-13, atol=1e-13)
    assert actual[1:] == expected[1:]
    assert torch.equal(x, before) and x._version == version


def test_scopes_encoder_four_down_blocks_and_restores_on_exception(classes):
    encoder = classes.Encoder3d_38(dim=4, z_dim=4, dim_mult=[1, 2, 4, 4], num_res_blocks=1).double().eval()
    decoder = classes.Up_ResidualBlock(4, 4, 0., 1, up_flag=False).double().eval()
    vae = SimpleNamespace(model=SimpleNamespace(encoder=encoder, decoder=decoder))
    state = EncodeShortcutNoClone(vae)
    assert len(state.modules) == 4
    originals = [module.forward for module in state.modules]
    decoder_original = decoder.forward
    x = torch.randn(1, 4, 1, 8, 8, dtype=torch.float64)
    with pytest.raises(RuntimeError, match='video encode failed'):
        with torch.no_grad(), state:
            assert all(module.forward != native for module, native in zip(state.modules, originals))
            assert decoder.forward == decoder_original
            state.modules[0](x, [None] * classes.count_conv3d(state.modules[0]), [0])
            raise RuntimeError('video encode failed')
    assert [module.forward for module in state.modules] == originals
    assert decoder.forward == decoder_original
    assert not state.enabled and state.statistics()['calls'] == 1
    # A subsequent memory-image call sees the original method, not this patch.
    with torch.no_grad():
        state.modules[0](x, [None] * classes.count_conv3d(state.modules[0]), [0])
    assert state.statistics()['calls'] == 1


def test_enable_disable_is_scoped_to_the_current_forward(classes):
    block = classes.Down_ResidualBlock(4, 4, 0., 1, down_flag=False).double().eval()
    state = EncodeShortcutNoClone(vae_for(block))
    native = block.forward
    called = []

    def selected(module, x, feat_cache=None, feat_idx=[0]):
        called.append('existing-forward')
        return native(x, feat_cache, feat_idx)

    block.forward = MethodType(selected, block)
    selected_forward = block.forward
    with torch.no_grad(), state:
        assert state.enable() is state
        block(torch.randn(1, 4, 1, 4, 4, dtype=torch.float64), None, [0])
        assert called == []
    assert block.forward is selected_forward
    state.disable()
    assert block.forward is selected_forward


@pytest.mark.parametrize('grad_enabled,training', [(True, False), (False, True)])
def test_training_or_grad_mode_are_not_silently_accepted(classes, grad_enabled, training):
    block = classes.Down_ResidualBlock(4, 4, 0., 1, down_flag=False).double()
    block.train(training)
    state = EncodeShortcutNoClone(vae_for(block))
    native = block.forward
    with pytest.raises(ValueError, match='no-grad eval'):
        with torch.set_grad_enabled(grad_enabled), state:
            block(torch.randn(1, 4, 1, 4, 4, dtype=torch.float64), None, [0])
    assert block.forward == native and not state.enabled
