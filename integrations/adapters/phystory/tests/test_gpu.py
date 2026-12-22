"""CPU hook contracts and explicit opt-in real CUDA normalization gates."""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from wmtrain.gpu import _target_cudnn_scope, cuda_arch_flags, image_uint8_array, install_encoder


def test_import_does_not_initialize_or_import_cuda():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, '-c',
        'import sys; import wmtrain.gpu; assert "torch" not in sys.modules'],
        env={**os.environ, 'PYTHONPATH': str(root / 'src')}, check=True, capture_output=True, text=True)
    assert result.returncode == 0


def test_baseline_retains_encoder_and_pipe_unchanged():
    image_hook = lambda value: value
    batch_hook = lambda *args: args
    encoder = SimpleNamespace(image_tensor=image_hook, encode_batch=batch_hook)
    pipe = SimpleNamespace(vae=object())
    with install_encoder(pipe, mode='baseline', encoder=encoder) as backend:
        assert encoder.image_tensor is image_hook
        assert encoder.encode_batch is batch_hook
        assert backend.statistics()['calls'] == 0
    assert encoder.image_tensor is image_hook and encoder.encode_batch is batch_hook


def test_configuration_errors_precede_cuda_import():
    with pytest.raises(ValueError, match='mode must'):
        install_encoder(None, mode='silent_cpu_fallback')
    with pytest.raises(ValueError, match='explicit exact_u8'):
        install_encoder(None, mode='baseline', channels_last=True)
    with pytest.raises(ValueError, match='explicit build_directory'):
        install_encoder(None)
    with pytest.raises(ValueError, match='Unsupported encode-only'):
        install_encoder(None, mode='baseline', vae_fusion='decoder_sm103')
    with pytest.raises(ValueError, match='explicit exact_u8'):
        install_encoder(None, mode='baseline', vae_fusion='memory_image')
    with pytest.raises(ValueError, match='T33 cuDNN tuning'):
        install_encoder(None, mode='baseline', target_cudnn_benchmark=True)


def test_target_cudnn_scope_changes_only_search_fields_and_restores_on_error(monkeypatch):
    import torch
    flags = SimpleNamespace(benchmark=False, benchmark_limit=10, enabled=True,
                            deterministic=True, allow_tf32=False)
    monkeypatch.setattr(torch.backends, 'cudnn', flags)
    with _target_cudnn_scope(False, 4):
        assert vars(flags) == dict(benchmark=False, benchmark_limit=10, enabled=True,
                                  deterministic=True, allow_tf32=False)
    with pytest.raises(RuntimeError, match='intentional'):
        with _target_cudnn_scope(True, 4):
            assert vars(flags) == dict(benchmark=True, benchmark_limit=4, enabled=True,
                                      deterministic=True, allow_tf32=False)
            raise RuntimeError('intentional')
    assert vars(flags) == dict(benchmark=False, benchmark_limit=10, enabled=True,
                              deterministic=True, allow_tf32=False)


@pytest.mark.parametrize('major,minor,flag', [(12, 0, 'compute_120,code=sm_120'),
                                             (10, 3, 'compute_103,code=sm_103')])
def test_compile_architecture_uses_actual_capability(major, minor, flag):
    assert cuda_arch_flags(major, minor) == ['-gencode=arch=' + flag]


def test_uint8_image_snapshot_keeps_all_values_and_owns_memory():
    image = np.arange(256, dtype=np.uint8).reshape(16, 16)
    snapshot = image_uint8_array(image)
    assert snapshot.dtype == np.uint8
    np.testing.assert_array_equal(snapshot, image)
    image[:] = 0
    assert snapshot.ravel()[-1] == 255


@pytest.fixture(scope='module')
def cuda(tmp_path_factory):
    if os.environ.get('WMTRAIN_RUN_GPU_TESTS') != '1':
        pytest.skip('set WMTRAIN_RUN_GPU_TESTS=1 only after allocating an idle GPU')
    import torch
    from wmtrain.gpu import build_extension
    assert torch.cuda.is_available(), 'explicit CUDA validation cannot fall back or skip'
    assert torch.cuda.device_count() == 1, 'expose exactly one allocated GPU'
    module = build_extension(tmp_path_factory.mktemp('u8_cuda_build'), torch.device('cuda:0'))
    return torch, module


def test_cuda_all_pixel_values_and_empty_input_are_exact(cuda):
    torch, extension = cuda
    table = (torch.arange(256, dtype=torch.float32) / 127.5 - 1).to(torch.bfloat16).cuda()
    pixels = torch.arange(256, dtype=torch.uint8).repeat(1024).cuda()
    reference = (pixels.cpu().float() / 127.5 - 1).to(torch.bfloat16).cuda()
    assert torch.equal(extension.normalize(pixels, table), reference)
    assert extension.normalize(pixels[:0], table).numel() == 0


def test_cuda_current_stream_and_input_contract(cuda):
    torch, extension = cuda
    table = (torch.arange(256, dtype=torch.float32) / 127.5 - 1).to(torch.bfloat16).cuda()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        pixels = torch.arange(256, dtype=torch.uint8, device='cuda')
        output = extension.normalize(pixels, table)
    stream.synchronize()
    assert torch.equal(output, table)
    with pytest.raises(RuntimeError):
        extension.normalize(pixels[::2], table)
    with pytest.raises(RuntimeError):
        extension.normalize(pixels.float(), table)


def test_cuda_generic_encoder_hooks_restore_and_preserve_batch_values(cuda):
    torch, extension = cuda

    class Vae(torch.nn.Module):
        def single_encode(self, batch, device):
            return batch

    image_hook = lambda value: value
    batch_hook = lambda *args: args
    encoder = SimpleNamespace(image_tensor=image_hook, encode_batch=batch_hook)
    pipe = SimpleNamespace(device=torch.device('cuda:0'), torch_dtype=torch.bfloat16, vae=Vae())
    image = np.arange(3 * 8 * 8, dtype=np.uint8).reshape(8, 8, 3)
    args = SimpleNamespace(pinned_vae_input=True, vectorized_vae=True, tiled=False)
    with install_encoder(pipe, extension=extension, encoder=encoder, profile_cuda=True) as backend:
        video = encoder.image_tensor(image).unsqueeze(1)
        result = encoder.encode_batch(pipe, [video, video], args)
        expected = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 127.5 - 1
        expected = torch.stack([expected.unsqueeze(1)] * 2).to(torch.bfloat16)
        assert torch.equal(result, expected)
        stats = backend.statistics()
        assert stats['calls'] == 1 and stats['images'] == 2
        assert stats['h2d_baseline_bf16_bytes'] == 2 * stats['h2d_uint8_bytes']
        assert stats['cuda_profiled'] is True
        assert stats['cuda_normalize_ms'] >= 0
    assert encoder.image_tensor is image_hook and encoder.encode_batch is batch_hook


def test_cuda_errors_restore_public_hooks_without_cpu_fallback(cuda):
    torch, extension = cuda

    class FailingVae(torch.nn.Module):
        def single_encode(self, batch, device):
            raise RuntimeError('original GPU failure')

    image_hook = lambda value: value
    batch_hook = lambda *args: args
    encoder = SimpleNamespace(image_tensor=image_hook, encode_batch=batch_hook)
    pipe = SimpleNamespace(device=torch.device('cuda:0'), torch_dtype=torch.bfloat16, vae=FailingVae())
    args = SimpleNamespace(pinned_vae_input=True, vectorized_vae=True, tiled=False)
    with pytest.raises(RuntimeError, match='original GPU failure'):
        with install_encoder(pipe, extension=extension, encoder=encoder):
            encoder.encode_batch(pipe, [torch.zeros((3, 1, 8, 8), dtype=torch.uint8)], args)
    assert encoder.image_tensor is image_hook and encoder.encode_batch is batch_hook
