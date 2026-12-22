"""CPU-only dynamic-controller gates; no test initializes a CUDA device."""
from copy import deepcopy
from datetime import datetime
import os
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace

import pytest

from wmtrain.batch import _run_prepared, _serve_jobs, batch_run
from wmtrain.common import RGB_FRAME_LOCATOR, read_json, write_json
from wmtrain.encode import PersistentEncoder, encode_run, signature
from wmtrain.prepare import preparation_identity


def _fake_prepare(job, config, root):
    started = time.perf_counter()
    if 'prepare_failure' in job:
        raise ValueError('declared CPU preparation failure')
    time.sleep(0.025)
    index = {'sequences': [], 'rejected': [], 'options': config['prepare_options'],
             'packages': [{'package_root': job['package_root']}],
             'input_identity': preparation_identity([job], config['prepare_options'])}
    write_json(Path(root) / 'prepared/index.json', index)
    return {'job': job, 'root': str(root), 'index': index,
            'prepared_at': datetime.now().astimezone().isoformat(),
            'prepare_seconds': time.perf_counter() - started}


class _FakeEncoder:
    def __init__(self):
        self.model_load_count = 1
        self.jobs_encoded = 0

    def encode(self, index, destination, *, resume):
        time.sleep(0.05)
        self.jobs_encoded += 1
        write_json(Path(destination) / 'ENCODE_COMPLETE.json', {'status': 'pass'})
        return {'status': 'pass', 'encoded_sequences': 0, 'reused_sequences': 0,
                'vae_calls': 0, 'worker_model_load_count': 1,
                'worker_jobs_encoded': self.jobs_encoded}


def _fake_worker(connection, config, device):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    _serve_jobs(connection, config, device, _FakeEncoder())
    connection.close()


def _failing_worker(connection, config, device):
    connection.send({'event': 'ready', 'pid': os.getpid(), 'device': device})
    prepared = connection.recv()
    assert prepared is not None
    connection.send({'event': 'worker_failed', 'pid': os.getpid(), 'device': device,
                     'error_type': 'FakeFatalCudaError', 'error': 'declared fatal error',
                     'traceback': 'CPU-only failure injection'})
    connection.close()


def _mixed_worker(connection, config, device):
    (_failing_worker if device == 1 else _fake_worker)(connection, config, device)


def config(tmp_path, count=7):
    jobs = []
    for index in range(count):
        source = tmp_path / 'sources' / str(index)
        write_json(source / 'dataset.json', {'dataset_id': str(index), 'dataset_version': 'v1',
            'wmdata_version': '1.0', 'storage_profile': 'wmdata_base_storage_v1'})
        jobs.append({'id': f'job_{index}', 'package_root': str(source),
                     'rgb_stream_ids': ['rgb'], 'hand_stream_ids': []})
    return {'jobs': jobs,
            'output_root': str(tmp_path / 'batch'), 'devices': [0, 1],
            'prepare_workers': 2, 'prefetch_packages': 3,
            'prepare_options': {}, 'encoding': {},
            'policy': {'version': 'E2'},
            'context_config': {'context_frames': 4, 'history_span_ns': 100,
                               'b_fraction': 0.5}}


def test_dynamic_batch_completes_bounded_prefetch_with_persistent_workers(tmp_path):
    supplied = config(tmp_path)
    result = batch_run(supplied, worker_entry=_fake_worker, prepare_entry=_fake_prepare)
    assert result['status'] == 'pass'
    assert result['successful_jobs'] == 7 and not result['unprocessed']
    assert not result['failed_jobs'] and not result['worker_errors']
    assert result['workers_started'] == 2
    assert result['prefetch_peak'] <= supplied['prefetch_packages']
    assert sum(worker['jobs_encoded'] for worker in result['workers']) == 7
    assert all(worker['model_load_count'] == 1 for worker in result['workers'])
    assert any(worker['jobs_encoded'] > 1 for worker in result['workers'])
    for job in supplied['jobs']:
        receipt = read_json(Path(supplied['output_root']) / 'jobs' / job['id'] / 'BATCH_JOB_COMPLETE.json')
        assert receipt['quality_preserved'] and receipt['policy_independent_latents']
        assert receipt['identity']['job'] == job


def test_commit_includes_final_report_when_bos_directory_listing_lags(tmp_path, monkeypatch):
    supplied = config(tmp_path, count=1)
    root = tmp_path / 'job'
    job = supplied['jobs'][0]
    prepared = _fake_prepare(job, supplied, root)
    report = root / 'RUN_E2.json'
    original = Path.rglob

    def delayed_listing(path, pattern):
        return (member for member in original(path, pattern) if member != report)

    monkeypatch.setattr(Path, 'rglob', delayed_listing)
    result = _run_prepared(prepared, supplied, _FakeEncoder())
    receipt = read_json(root / 'BATCH_JOB_COMPLETE.json')
    reports = [member for member in receipt['members'] if member['path'] == report.name]
    assert result['status'] == 'pass'
    assert reports == [{'path': report.name, 'size': report.stat().st_size}]
    assert read_json(report) == result


def test_resume_skips_only_committed_jobs_and_does_not_launch_new_workers(tmp_path, monkeypatch):
    supplied = config(tmp_path, count=2)
    assert batch_run(supplied, worker_entry=_fake_worker, prepare_entry=_fake_prepare)['status'] == 'pass'
    def forbidden(*args):
        raise AssertionError('all committed resume must not query or launch GPUs')

    monkeypatch.setattr('wmtrain.batch._idle_devices', forbidden)
    result = batch_run(supplied, resume=True)
    assert result['status'] == 'pass'
    assert result['workers_started'] == 0 and len(result['reused_jobs']) == 2
    assert result['successful_jobs'] == 0


def test_resume_rejects_changed_policy_or_incomplete_member(tmp_path):
    supplied = config(tmp_path, count=1)
    batch_run(supplied, worker_entry=_fake_worker, prepare_entry=_fake_prepare)
    changed = deepcopy(supplied)
    changed['context_config']['b_fraction'] = 0.25
    with pytest.raises(ValueError, match='identity differs'):
        batch_run(changed, resume=True, worker_entry=_fake_worker, prepare_entry=_fake_prepare)
    member = Path(supplied['output_root']) / 'jobs/job_0/latents/ENCODE_COMPLETE.json'
    member.write_text('{}')
    with pytest.raises(ValueError, match='incomplete'):
        batch_run(supplied, resume=True, worker_entry=_fake_worker, prepare_entry=_fake_prepare)


def test_committed_batch_rechecks_active_source_before_gpu_admission(tmp_path, monkeypatch):
    supplied = config(tmp_path, count=1)
    assert batch_run(supplied, worker_entry=_fake_worker, prepare_entry=_fake_prepare)['status'] == 'pass'
    header = Path(supplied['jobs'][0]['package_root']) / 'dataset.json'
    dataset = read_json(header)
    dataset['dataset_version'] = 'v2'
    write_json(header, dataset)

    def forbidden(*args):
        pytest.fail('Changed committed input must be rejected before GPU admission')

    monkeypatch.setattr('wmtrain.batch._idle_devices', forbidden)
    with pytest.raises(ValueError, match='Prepared input identity'):
        batch_run(supplied, resume=True)


def test_failed_gpu_worker_exits_while_healthy_worker_continues(tmp_path):
    supplied = config(tmp_path, count=9)
    result = batch_run(supplied, worker_entry=_mixed_worker, prepare_entry=_fake_prepare)
    assert result['status'] == 'failed'
    assert len(result['failed_jobs']) == 1 and not result['unprocessed']
    assert result['successful_jobs'] == 8
    assert result['failed_jobs'][0]['error_type'] == 'FakeFatalCudaError'
    assert len(result['workers']) == 1 and result['workers'][0]['device'] == 0
    assert result['workers'][0]['jobs_encoded'] == 8


def test_all_failed_gpu_workers_leave_unprocessed_manifest_without_rebuild(tmp_path):
    supplied = config(tmp_path, count=8)
    result = batch_run(supplied, worker_entry=_failing_worker, prepare_entry=_fake_prepare)
    assert result['status'] == 'failed' and result['workers_started'] == 2
    assert len(result['failed_jobs']) == 2 and len(result['unprocessed']) == 6
    assert result['successful_jobs'] == 0 and result['workers'] == []


def test_cpu_prepare_failure_is_explicit_and_other_packages_continue(tmp_path):
    supplied = config(tmp_path, count=5)
    supplied['jobs'][0]['prepare_failure'] = True
    result = batch_run(supplied, worker_entry=_fake_worker, prepare_entry=_fake_prepare)
    assert result['status'] == 'failed'
    assert result['successful_jobs'] == 4 and not result['unprocessed']
    assert len(result['failed_jobs']) == 1 and result['failed_jobs'][0]['stage'] == 'prepare'


def test_duplicate_jobs_and_existing_root_fail_before_worker_launch(tmp_path):
    supplied = config(tmp_path, count=2)
    supplied['jobs'][1]['id'] = supplied['jobs'][0]['id']
    with pytest.raises(ValueError, match='unique'):
        batch_run(supplied, worker_entry=_fake_worker, prepare_entry=_fake_prepare)
    supplied = config(tmp_path, count=2)
    Path(supplied['output_root']).mkdir()
    with pytest.raises(FileExistsError, match='explicitly resume'):
        batch_run(supplied, worker_entry=_fake_worker, prepare_entry=_fake_prepare)


@pytest.fixture
def fake_runtime(monkeypatch, tmp_path):
    import torch
    from wmtrain import gpu

    calls = {'loads': 0, 'backend_enters': 0, 'backend_exits': [], 'encode': 0}
    module = ModuleType('wmtrain.model.preprocess.encode_wmdata')

    def prompt(args):
        path = args.output_root / 'cache/prompts/prompt_emb.pt'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'fake prompt')
        return path

    def load(**kwargs):
        calls['loads'] += 1
        return SimpleNamespace()

    def encode(args, plan_path, pipe, prompt_path, load_seconds):
        plan = read_json(plan_path)
        variant = args.output_root / '640x480'
        sequence_root = variant / 'cache/trajectories' / plan['sequence_id']
        sequence_root.mkdir(parents=True)
        (sequence_root / 'manifest.json').write_text('{}')
        for path in (variant / 'samples' / (plan['sequence_id'] + '.pt'),
                     variant / 'fragments' / (plan['sequence_id'] + '.json')):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'fake encoded output')
        calls['encode'] += 1
        return {'memory_vae_calls': 1, 'target_vae_calls': 1, 'model_load_seconds': load_seconds}

    module.prepare_prompt_cache, module.build_memory_pipeline, module.encode_plan = prompt, load, encode
    monkeypatch.setitem(sys.modules, 'wmtrain.model.preprocess.encode_wmdata', module)
    from wmtrain.model import preprocess
    monkeypatch.setattr(preprocess, 'encode_wmdata', module, raising=False)
    finalized = ModuleType('wmtrain.model.preprocess.finalize_wmdata')
    finalized.finalize_variant = lambda root: {'root': str(root)}
    monkeypatch.setitem(sys.modules, 'wmtrain.model.preprocess.finalize_wmdata', finalized)
    monkeypatch.setattr(torch.cuda, 'set_device', lambda device: None)

    class Backend:
        def __enter__(self):
            calls['backend_enters'] += 1
            return self

        def __exit__(self, error_type, error, traceback):
            calls['backend_exits'].append(error_type)

        def statistics(self):
            return {'calls': calls['encode'], 'mode': 'fake'}

    monkeypatch.setattr(gpu, 'install_encoder', lambda *args, **kwargs: Backend())
    encoding = {'model_dir': '/models/vae', 'prompt_emb_source': '/prompt.pt',
                'memory_batch_size': 8, 'target_batch_size': 1, 'shard_size': 512,
                'target_cudnn_benchmark': False, 'target_cudnn_benchmark_limit': 4,
                'frame_prefetch': 4, 'backend': 'exact_u8', 'channels_last': False, 'vae_fusion': 'none',
                'build_directory': str(tmp_path / 'build'), 'profile_cuda': False}

    def index(name):
        plan = {'dataset_id': 'fixture', 'dataset_version': 'v1', 'sequence_id': name,
                'model_frame_count': 33, 'source_resolution': [640, 480],
                'output_resolution': [640, 480], 'spatial_transform': {},
                'timeline_path': str(tmp_path / name / 'timeline.npz'),
                'quality_root': '/quality/' + name, 'trajectory_index': 0,
                'trajectory_id': 'recording', 'segment_index': 0,
                'segment_model_frame_offset': 0, 'rgb_stream_id': 'rgb',
                'camera_pose_stream_id': 'pose', 'camera_calibration_stream_id': 'calibration',
                'hand_stream_ids': ['left-hand'], 'camera_frame_id': 'camera',
                'pixel_domain_id': 'pixels', 'video_filter': None, 'video_stream_index': None,
                'rgb_frame_locator': RGB_FRAME_LOCATOR,
                'calibration_schema': 'camera_calibration/pinhole@v1',
                'training_contract': {'model_fps': 30, 'memory_fps': 2},
                'pose_gap_policy_ms': None, 'missing_hand_policy': 'allow',
                'prepare_options': {'max_hand_distance_ms': 100.0}}
        write_json(Path(plan['timeline_path']).with_name('plan.json'), plan)
        return {'sequences': [plan]}

    return encoding, index, calls


def test_persistent_encoder_loads_backend_once_across_independent_caches(fake_runtime, tmp_path):
    encoding, index, calls = fake_runtime
    with PersistentEncoder(encoding) as encoder:
        first = encoder.encode(index('one'), tmp_path / 'one-cache')
        second = encoder.encode(index('two'), tmp_path / 'two-cache')
        assert first['vae_calls'] == second['vae_calls'] == 2
        assert second['worker_jobs_encoded'] == 2
        assert encoder.model_load_count == 1
        assert first['backend']['calls'] == second['backend']['calls'] == 1
    assert calls['loads'] == calls['backend_enters'] == 1
    assert calls['backend_exits'] == [None]


def test_verified_cache_resume_does_not_load_VAE_and_standalone_API_is_preserved(fake_runtime, tmp_path):
    encoding, index, calls = fake_runtime
    prepared = index('one')
    encode_run(prepared, tmp_path / 'cache', encoding)
    assert calls['loads'] == 1
    result = encode_run(prepared, tmp_path / 'cache', encoding, resume=True)
    assert result['vae_calls'] == 0 and result['reused_sequences'] == 1
    assert calls['loads'] == 1


def test_persistent_encoder_error_propagates_to_backend_close_without_reuse(fake_runtime, tmp_path):
    encoding, index, calls = fake_runtime
    with pytest.raises(RuntimeError, match='fatal'):
        with PersistentEncoder(encoding) as encoder:
            encoder.encode(index('one'), tmp_path / 'cache')
            raise RuntimeError('fatal')
    assert calls['backend_exits'] == [RuntimeError]


@pytest.mark.parametrize('field,value', [
    ('hand_stream_ids', ['other-source-left-hand']), ('camera_pose_stream_id', 'other-pose'),
    ('camera_calibration_stream_id', 'other-calibration'), ('pixel_domain_id', 'other-pixels'),
    ('segment_model_frame_offset', 15), ('pose_gap_policy_ms', 250.0),
    ('missing_hand_policy', 'reject'),
    ('prepare_options', {'max_hand_distance_ms': 20.0}),
])
def test_cache_resume_rejects_changed_selectors_or_prepare_semantics(fake_runtime, tmp_path, field, value):
    encoding, index, calls = fake_runtime
    original = index('one')
    encode_run(original, tmp_path / 'cache', encoding)
    changed = deepcopy(original)
    changed['sequences'][0][field] = value
    with pytest.raises(ValueError, match='configuration differs'):
        encode_run(changed, tmp_path / 'cache', encoding, resume=True)
    assert calls['loads'] == 1  # Reject before loading another VAE.


@pytest.mark.parametrize('field,value', [
    ('backend', 'baseline'), ('channels_last', True), ('memory_batch_size', 16),
    ('target_batch_size', 2), ('model_dir', '/different/model'),
    ('target_cudnn_benchmark', True), ('target_cudnn_benchmark_limit', 8),
    ('prompt_emb_source', '/different/prompt.pt'), ('shard_size', 256),
])
def test_cache_resume_keeps_numeric_model_prompt_and_storage_configuration_in_identity(fake_runtime, tmp_path, field, value):
    encoding, index, calls = fake_runtime
    original = index('one')
    encode_run(original, tmp_path / 'cache', encoding)
    changed = {**encoding, field: value}
    with pytest.raises(ValueError, match='configuration differs'):
        encode_run(original, tmp_path / 'cache', changed, resume=True)
    assert calls['loads'] == 1


def test_cache_resume_ignores_execution_locations_profiling_and_prefetch(fake_runtime, tmp_path):
    encoding, index, calls = fake_runtime
    original = index('one')
    encode_run(original, tmp_path / 'cache', encoding)
    changed = {**encoding, 'build_directory': '/new-node/build',
               'profile_cuda': True, 'frame_prefetch': 32}
    result = encode_run(original, tmp_path / 'cache', changed, resume=True)
    assert result['reused_sequences'] == 1 and result['vae_calls'] == 0
    assert calls['loads'] == 1
    assert signature(original['sequences'][0], changed) == signature(original['sequences'][0], encoding)


def test_cache_identity_requires_recorded_prepare_options(fake_runtime):
    encoding, index, _ = fake_runtime
    plan = index('one')['sequences'][0]
    del plan['prepare_options']
    with pytest.raises(KeyError, match='prepare_options'):
        signature(plan, encoding)


def test_legacy_rgb_plan_is_rejected_before_cache_or_vae_work(fake_runtime, tmp_path):
    encoding, index, calls = fake_runtime
    original = index('one')
    del original['sequences'][0]['rgb_frame_locator']
    with pytest.raises(ValueError, match='regenerate preparation'):
        encode_run(original, tmp_path / 'cache', encoding)
    assert calls['loads'] == calls['encode'] == 0
    assert not (tmp_path / 'cache').exists()


def test_legacy_latent_receipt_is_not_reused_after_pts_fix(fake_runtime, tmp_path):
    encoding, index, calls = fake_runtime
    original = index('one')
    encode_run(original, tmp_path / 'cache', encoding)
    marker = tmp_path / 'cache/640x480/complete/one.json'
    receipt = read_json(marker)
    receipt['identity']['format'] = 'wmtrain_latent_identity_v2'
    del receipt['identity']['plan']['rgb_frame_locator']
    write_json(marker, receipt)
    with pytest.raises(ValueError, match='configuration differs'):
        encode_run(original, tmp_path / 'cache', encoding, resume=True)
    assert calls['loads'] == calls['encode'] == 1
