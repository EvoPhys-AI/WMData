"""CPU-only protocol and strict hardware guards for the unchanged reference."""
from contextlib import nullcontext
import sys
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wmdata_operator_support import nvdec as video


class FakeCudaError(RuntimeError):
    status = 700


def decoder(snapshot):
    if snapshot == b'fatal':
        raise FakeCudaError('original illegal address')
    return {'streams': [], 'frames': []}


def server(connection, device):
    video._serve_requests(connection, decoder, (FakeCudaError,))


def package(root, payload):
    (root / 'meta').mkdir(parents=True)
    (root / 'dataset.json').write_text('{}')
    path = root / 'video.mp4'
    if payload is not None:
        path.write_bytes(payload)
    pq.write_table(pa.Table.from_pylist([{'file_id': 1, 'relative_path': 'video.mp4',
                                       'storage_type': 'video'}]), root / 'meta/files.parquet')
    return path


def test_cpu_fatal_original_error_prevents_context_reuse(monkeypatch, tmp_path):
    monkeypatch.setattr(video, '_serve', server)
    path = package(tmp_path / 'source', b'fatal')
    with video.VideoEvidence() as evidence:
        evidence.begin_package()
        with pytest.raises(video.FatalVideoCudaError, match='original illegal address') as caught:
            evidence.probe(path)
        assert caught.value.status == 700
        evidence.process.join(5)
        with pytest.raises(video.VideoWorkerError, match='not running'):
            evidence.probe(path)
    assert not evidence.process.is_alive()


def test_cpu_missing_file_has_explicit_error_and_next_case_uses_new_process(monkeypatch, tmp_path):
    monkeypatch.setattr(video, '_serve', server)
    with video.VideoEvidence() as evidence:
        first = evidence.process.pid
        evidence.begin_package()
        with pytest.raises(ValueError, match='FileNotFoundError'):
            evidence.probe(package(tmp_path / 'missing', None))
    with video.VideoEvidence() as evidence:
        assert evidence.process.pid != first
        evidence.begin_package()
        evidence.probe(package(tmp_path / 'valid', b'valid'))
        assert evidence.end_package()['fresh_video_decodes'] == 1


@pytest.mark.parametrize('bad', ['software', 'missing_pts', 'corrupt_frame'])
def test_cpu_hardware_refusal_and_bad_frame_do_not_fallback(monkeypatch, bad):
    options = []
    codec = SimpleNamespace(name='h264', width=160, height=96,
                            format=SimpleNamespace(name='yuv420p'), is_hwaccel=bad != 'software')
    stream = SimpleNamespace(codec_context=codec, time_base='1/30')
    frame = SimpleNamespace(pts=None if bad == 'missing_pts' else 0,
                            is_corrupt=bad == 'corrupt_frame', key_frame=True, pict_type=1)
    container = SimpleNamespace(streams=SimpleNamespace(video=[stream]), decode=lambda stream: [frame])
    av = SimpleNamespace(open=lambda *args, **kwargs: nullcontext(container),
        codec=SimpleNamespace(hwaccel=SimpleNamespace(HWAccel=lambda *args, **kwargs: options.append(kwargs))),
        video=SimpleNamespace(frame=SimpleNamespace(PictureType=lambda value: SimpleNamespace(name='I'))))
    monkeypatch.setitem(sys.modules, 'av', av)
    with pytest.raises(ValueError, match='hardware decoding|corrupt frame|missing presentation'):
        video._decode_snapshot(b'bytes', 0)
    assert options[0]['allow_software_fallback'] is False
    assert options[0]['is_hw_owned'] is True
