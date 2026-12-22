"""Encode-fusion source invariants and explicit real-CUDA pointwise gates."""
import os
from pathlib import Path

import pytest


@pytest.mark.parametrize('mode', ['memory_image_encoder_norm', 'memory_image_encoder_norm_spatial'])
def test_combined_image_and_video_reuse_one_scoped_norm(monkeypatch, mode):
    from types import SimpleNamespace
    from wmtrain.vae_fused import EncoderFusion
    from wmtrain.vae_fused import norm, image_encode, encode_padding

    class Norm:
        norms = [object()]
        activations = [object()]
        calls = 0
        enabled = False

        def enable(self):
            self.enabled = True

        def disable(self):
            self.enabled = False

    shared = Norm()
    padding_states = []

    class Padding:
        def __init__(self, vae):
            self.modules = [object()]

        def __enter__(self):
            padding_states.append('enabled')

        def __exit__(self, *error):
            padding_states.append('disabled')

    class Memory:
        def __init__(self, vae, batch_size, *, fast):
            self.norm = shared
            self.conv = SimpleNamespace(modules=[object()], calls=0)

        def encode(self, batch, *, graph):
            assert not graph and not shared.enabled
            assert not padding_states
            return 'image'

    def video(batch, device):
        assert shared.enabled
        assert padding_states == (['enabled'] if mode.endswith('_spatial') else [])
        return 'video'

    monkeypatch.setattr(norm, 'configure_backend', lambda directory, device: None)
    monkeypatch.setattr(image_encode, 'MemoryImageEncoder', Memory)
    monkeypatch.setattr(encode_padding, 'EncodeSpatialPadding', Padding)
    fusion = EncoderFusion(SimpleNamespace(single_encode=video), mode,
                           16, '/unused', 'cuda:0')
    assert fusion.norm is shared
    assert fusion.encode(SimpleNamespace(shape=[16, 3, 1, 1, 1]), 'cuda:0') == 'image'
    assert fusion.encode(SimpleNamespace(shape=[2, 3, 33, 1, 1]), 'cuda:0') == 'video'
    assert not shared.enabled
    assert padding_states == (['enabled', 'disabled'] if mode.endswith('_spatial') else [])
    assert fusion.native_video_calls == 1


def test_norm_build_requires_private_directory_and_actual_architecture():
    root = Path(__file__).resolve().parents[1]
    source = (root / 'src/wmtrain/vae_fused/norm.py').read_text()
    assert 'build_directory=str(directory)' in source
    assert 'torch.cuda.get_device_capability(device)' in source
    assert 'sm103' not in source and 'sm_103' not in source


@pytest.fixture(scope='module')
def norm_cuda(tmp_path_factory):
    if os.environ.get('WMTRAIN_RUN_GPU_TESTS') != '1':
        pytest.skip('Enable only after allocating an idle CUDA device')
    import torch
    from wmtrain.vae_fused.norm import configure_backend

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    configure_backend(tmp_path_factory.mktemp('norm_build'), torch.device('cuda:0'))
    return torch


@pytest.mark.parametrize('shape', [(2, 160, 1, 12, 16), (2, 320, 4, 6, 8), (2, 640, 1, 3, 4)])
@pytest.mark.parametrize('channels_last', [False, True])
@pytest.mark.parametrize('silu', [False, True])
def test_cuda_norm_preserves_bf16_stages(norm_cuda, shape, channels_last, silu):
    torch = norm_cuda
    from wmtrain.vae_fused.norm import norm_pointwise

    torch.manual_seed(20261023)
    x = torch.randn(shape, device='cuda', dtype=torch.bfloat16)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last_3d)
    gamma = torch.randn((shape[1], 1, 1, 1), device='cuda', dtype=torch.bfloat16)
    with torch.no_grad():
        expected = torch.nn.functional.normalize(x, dim=1) * (shape[1] ** 0.5) * gamma + 0.0
        if silu:
            expected = torch.nn.functional.silu(expected)
        actual = norm_pointwise(x, gamma, shape[1] ** 0.5, silu)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all()
    relative = torch.linalg.vector_norm(actual.double() - expected.double()) / torch.linalg.vector_norm(expected.double())
    assert relative.item() <= 0.005


def test_cuda_zero_norm_input_is_finite(norm_cuda):
    torch = norm_cuda
    from wmtrain.vae_fused.norm import norm_pointwise
    x = torch.zeros((1, 160, 1, 4, 4), device='cuda', dtype=torch.bfloat16)
    gamma = torch.ones((160, 1, 1, 1), device='cuda', dtype=torch.bfloat16)
    with torch.no_grad():
        actual = norm_pointwise(x, gamma, 160 ** 0.5, True)
    assert torch.equal(actual, x) and torch.isfinite(actual).all()
