"""Backend choice must preserve temporal semantics and fail without fallback."""
from types import SimpleNamespace
import sys

import pytest

from wmdata_checks import runtime, execution
from wmdata_checks.vision import evaluate_vision
from wmdata_checks.vision import pixels
from test_vision_atomic import Reader, constant


def test_runtime_record_only_claims_requested_work():
    plan = runtime.parameters({'operators': ['capture_gap']})
    record = execution.preflight(Reader([constant(0)]), plan)
    assert record['pixels'] == record['hand_geometry'] == 'not_requested'
    execution.validate_record(record, plan)
    with pytest.raises(ValueError, match='fingerprint'):
        execution.validate_record({k: v for k, v in record.items() if k != 'python'}, plan)
    with pytest.raises(ValueError, match='selected'):
        execution.validate_record({**record, 'pixels': 'cpu'}, plan)


@pytest.mark.parametrize('operators', [['capture_gap','pose_static'],['overexposure'],['hand_unavailable']])
def test_legacy_cpu_execution_record_keeps_exact_keys(operators):
    plan = runtime.parameters({'operators': operators, 'backend': 'cpu'})
    record = execution.preflight(None, plan)
    assert set(record) == {'backend','metadata','pixels','hand_geometry','python'}
    execution.validate_record(record, plan)


@pytest.mark.parametrize('operator', ['overexposure','hand_unavailable'])
def test_legacy_cuda_rgb_hand_record_keeps_exact_keys(operator):
    plan = runtime.parameters({'operators': [operator], 'backend': 'cuda'})
    record = {**execution.layout(plan), 'python': '3.12', 'cupy': '14.2',
        'cuda_runtime': 13000, 'cuda_driver': 13000, 'gpu': 'test', 'logical_device': 0}
    expected = {'backend','metadata','pixels','hand_geometry','python',
        'cupy','cuda_runtime','cuda_driver','gpu','logical_device'}
    if operator == 'overexposure':
        record['PyNvVideoCodec'] = '2.2.3'
        expected |= {'PyNvVideoCodec','pixel_features','image_mode','frame_batch_size'}
    assert set(record) == expected
    execution.validate_record(record, plan)


def test_cpu_pose_time_does_not_import_cuda(monkeypatch):
    monkeypatch.setitem(sys.modules, 'cupy', None)
    plan = runtime.parameters({'operators': ['capture_gap', 'pose_static'], 'backend': 'cpu'})
    reader = Reader([constant(0)]*3)
    assert execution.preflight(reader, plan)['pixels'] == 'not_requested'
    output, _, _ = runtime.evaluate(reader, plan)
    assert {r.operator_id for r in output} == {'capture_gap', 'pose_static'}
    assert reader.decode_count == 0


def test_missing_cuda_dependency_fails_without_cpu(monkeypatch):
    monkeypatch.setitem(sys.modules, 'cupy', None)
    plan = runtime.parameters({'operators': ['overexposure'], 'backend': 'cuda'})
    with pytest.raises(ValueError, match='no CPU fallback'):
        execution.preflight(Reader([constant(255)]), plan)


def test_cuda_frame_evidence_uses_shared_continuity_and_duration(monkeypatch):
    reader = Reader([constant(0)]*8, [0, 100_000_000, 200_000_000, 300_000_000,
        900_000_000, 1_000_000_000, 1_100_000_000, 1_200_000_000])
    def frames(*args):
        for i in range(8):
            yield i, {}, {}, (24, 32, 3), {'mean': 0., 'local': 0.}
    monkeypatch.setattr(pixels, 'cuda_frames', frames)
    monkeypatch.setattr(pixels, 'cpu_frames', lambda *a: pytest.fail('CPU fallback'))
    gpu, evidence = evaluate_vision(reader, ['image_static'], {'static_min_ms': 500}, backend='cuda')
    assert all(r['image_static_candidate'] != 'true' for r in gpu[0].rows)
    assert evidence[0]['samples'][4].keys() == {'frame_index', 'timestamp_ns'}
    assert reader.decode_count == 0


def test_cuda_partial_decoder_is_rejected(monkeypatch):
    monkeypatch.setattr(pixels, 'cuda_frames', lambda *a: iter([(0, {'overexposure_candidate': 'true'}, {}, None, None)]))
    with pytest.raises(ValueError, match='every registered frame'):
        evaluate_vision(Reader([constant(255)]*2), ['overexposure'], {}, backend='cuda')


def test_preflight_precedes_core_and_output_creation(quality_source, tmp_path, monkeypatch):
    from wmdata_checks import publication
    source, _ = quality_source
    monkeypatch.setitem(sys.modules, 'cupy', None)
    monkeypatch.setattr(publication, '_core', lambda *a: pytest.fail('Core ran before backend preflight'))
    output, work = tmp_path/'output', tmp_path/'work'
    with pytest.raises(ValueError, match='no CPU fallback'):
        publication.produce(source, output, 'cuda-test', work, {'operators': ['overexposure'], 'backend': 'cuda'})
    assert not output.exists() and not output.with_name('output.incomplete').exists() and not work.exists()


def test_cli_backend_overrides_portable_preset(tmp_path, monkeypatch, capsys):
    import json
    from wmdata_checks.cli import main
    from wmdata_checks import publication
    config = tmp_path/'config.json'
    config.write_text(json.dumps({'operators': ['capture_gap'], 'backend': 'cpu'}))
    monkeypatch.setattr(publication, 'produce', lambda *args: args[-1])
    assert main(['run', '--input', str(tmp_path/'in'), '--output', str(tmp_path/'out'),
        '--work-dir', str(tmp_path/'work'), '--dataset-version', 'v2', '--config', str(config), '--backend', 'cuda']) == 0
    assert json.loads(capsys.readouterr().out)['backend'] == 'cuda'


def test_cuda_header_rejects_unsupported_format_before_decode(monkeypatch, tmp_path):
    from wmdata_checks.vision._shared.cuda.preflight import check_video_headers
    import av
    header = SimpleNamespace(streams=SimpleNamespace(video=[SimpleNamespace(
        codec_context=SimpleNamespace(format=SimpleNamespace(name='yuv444p')))]))
    class Open:
        def __enter__(self): return header
        def __exit__(self, *args): pass
    monkeypatch.setattr(av, 'open', lambda *a: Open())
    (tmp_path/'video.mp4').write_bytes(b'header mocked')
    reader = SimpleNamespace(root=tmp_path,
        files_by_id={'1': {'relative_path': 'video.mp4'}}, video_extents=lambda sid: [{'file_id': 1}])
    with pytest.raises(ValueError, match='yuv420p'):
        check_video_headers(reader, 'rgb')
