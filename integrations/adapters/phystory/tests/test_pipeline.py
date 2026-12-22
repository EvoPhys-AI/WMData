"""Exercise publication, source-boundary drain, held inputs and exact resume accounting."""
from pathlib import Path
from contextlib import contextmanager

import pytest

from wmtrain.common import read_json, write_json
from wmtrain.pipeline import pipeline_run


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    import wmtrain.batch as batch
    import wmtrain.bindings as bindings
    import wmtrain.encode as encode
    import wmtrain.policy_views as views
    import wmtrain.model.preprocess.wmdata_reader as reader
    import wmtrain.pipeline as pipeline
    import wmtrain.prepare as prepare
    import wmtrain.quality as quality

    calls = []

    class Package:
        def __init__(self, root):
            self.head = read_json(Path(root) / 'dataset.json')

        def sequence_descriptors(self, **options):
            return [{'trajectory': {'trajectory_index': 0}, 'rgb_stream': {'stream_id': 'rgb'}}]

    class Encoder:
        def __init__(self, config):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *error):
            return False

        def encode(self, index, root):
            calls.append(index['id'])
            Path(root).mkdir()
            (Path(root) / 'payload.bin').write_bytes(index['id'].encode())

    def labels(package, *args):
        if not package.head['input_ready']:
            raise ValueError('Missing quality producer')
        return {}

    def prepare_run(jobs, root, options):
        value = {'id': jobs[0]['id'], 'sequences': [], 'options': options}
        write_json(Path(root) / 'index.json', value)
        return value

    def run_prepared(item, config, encoder):
        root = Path(item['root'])
        encoder.encode(item['index'], root / 'latents')
        write_json(root / 'BATCH_JOB_COMPLETE.json', {'identity': {'job': item['job']}, 'members': []})
        return {'encoding': {'encoded_sequences': 1}}

    def select(job, root, output, bindings, context, **options):
        view = Path(output) / 'policy_group_1/view.json'
        write_json(view, {'job': job})
        result = {'job': job, 'groups': [{'policy_group': 1, 'view': str(view), 'counts': {'C': 1}}]}
        write_json(Path(output) / 'POLICY_GROUPS_COMPLETE.json', result)
        return result

    def readback(saved, samples):
        assert Path(saved['groups'][0]['view']).is_file()
        assert not Path(saved['job']['package_root']).exists(), 'scratch must be removed before readback'
        return {'status': 'pass'}

    monkeypatch.setattr(batch, '_idle_devices', lambda devices: {'devices': devices})
    monkeypatch.setattr(batch, '_run_prepared', run_prepared)
    monkeypatch.setattr(bindings, 'resolve_bindings', lambda package, values, *args: values)
    monkeypatch.setattr(quality, 'read_bindings', labels)
    monkeypatch.setattr(reader, 'WMDataPackage', Package)
    monkeypatch.setattr(encode, 'PersistentEncoder', Encoder)
    monkeypatch.setattr(prepare, 'prepare_run', prepare_run)
    monkeypatch.setattr(views, 'select_job', select)
    monkeypatch.setattr(pipeline, 'verify_readback', readback)
    aliases = ['rgb_near_black', 'rgb_stripe', 'image_pose_conflict', 'rgb_near_white', 'overexposure', 'motion_blur']
    aliases += [name + '_' + side for name in ('hand_unavailable', 'hand_motion', 'hand_bone') for side in ('left', 'right')]
    jobs = []
    for index in range(4):
        source = tmp_path / 'inputs' / str(index)
        write_json(source / 'dataset.json', {'dataset_id': str(index), 'dataset_version': 'v1', 'input_ready': index != 2})
        jobs.append({'id': 'job' + str(index), 'family': 'egodex', 'package_root': str(source),
                     'rgb_stream_ids': ['rgb'], 'hand_stream_ids': [], 'annotation_deltas': {},
                     'bindings': {name: {'stream_id': 'quality'} for name in aliases}})
    config = {'jobs': jobs, 'encoding': {}, 'execution': 'standard', 'readback_samples': 1,
              'publish_workers': 2, 'device': 0, 'output_root': str(tmp_path / 'output'),
              'scratch_root': str(tmp_path / 'scratch'), 'state_root': str(tmp_path / 'state'),
              'prepare_options': {'accepted_trajectory_status': ['ready']}, 'context_config': {}}
    return config, calls, readback


def test_drain_resume_held_retry_preserve_every_source(runtime, monkeypatch):
    config, calls, readback = runtime
    before = {p: p.read_bytes() for p in Path(config['jobs'][0]['package_root']).parent.rglob('*') if p.is_file()}

    def stop(saved, samples):
        result = readback(saved, samples)
        (Path(config['state_root']) / 'DRAIN').touch()
        return result

    monkeypatch.setattr('wmtrain.pipeline.verify_readback', stop)
    first = pipeline_run(config)
    assert first['status'] == 'drained'
    assert calls == ['job0', 'job1']
    assert [job['id'] for job in first['remaining_jobs']] == ['job2', 'job3']
    assert all(path.read_bytes() == value for path, value in before.items())
    with pytest.raises(ValueError, match='DRAIN'):
        pipeline_run(config, resume=True)
    (Path(config['state_root']) / 'DRAIN').unlink()
    monkeypatch.setattr('wmtrain.pipeline.verify_readback', readback)
    second = pipeline_run(config, resume=True)
    assert second['status'] == 'finished_with_held_inputs' and second['reused'] == 2
    assert [job['id'] for job in second['held_jobs']] == ['job2']
    assert calls == ['job0', 'job1', 'job3']
    path = Path(config['jobs'][2]['package_root']) / 'dataset.json'
    head = read_json(path)
    head['input_ready'] = True
    write_json(path, head)
    third = pipeline_run(config, resume=True)
    assert third['status'] == 'complete' and third['reused'] == 3
    assert calls == ['job0', 'job1', 'job3', 'job2']
    assert len(list(Path(config['output_root']).glob('*/SOURCE_COMPLETE.json'))) == 4


def test_missing_quality_never_encodes_and_cli_is_nonzero(runtime, tmp_path):
    from wmtrain.cli import main
    config, calls, _ = runtime
    config['jobs'] = [config['jobs'][2]]
    path = tmp_path / 'pipeline.json'
    write_json(path, config)
    assert main(['pipeline', '--config', str(path)]) == 2
    assert calls == []
    assert not list(Path(config['output_root']).glob('*/SOURCE_COMPLETE.json'))


def test_resume_rejects_changed_source_and_partial_publication(runtime):
    config, calls, _ = runtime
    config['jobs'] = config['jobs'][:1]
    assert pipeline_run(config)['status'] == 'complete'
    source = Path(config['jobs'][0]['package_root']) / 'dataset.json'
    value = read_json(source)
    value['dataset_version'] = 'v2'
    write_json(source, value)
    with pytest.raises(ValueError, match='identity changed'):
        pipeline_run(config, resume=True)
    assert calls == ['job0']


def test_gpu_errors_are_not_reclassified_as_input_holds(runtime, monkeypatch):
    config, _, _ = runtime
    config['jobs'] = config['jobs'][:1]
    def fail(*args):
        raise RuntimeError('CUDA execution failed')
    monkeypatch.setattr('wmtrain.batch._run_prepared', fail)
    with pytest.raises(RuntimeError, match='CUDA execution failed'):
        pipeline_run(config)
    assert not list(Path(config['output_root']).glob('*/SOURCE_COMPLETE.json'))


def test_all_committed_resume_needs_no_gpu_and_partial_publication_is_retained(runtime, monkeypatch):
    config, calls, _ = runtime
    config['jobs'] = config['jobs'][:1]
    assert pipeline_run(config)['status'] == 'complete'
    def occupied(devices):
        raise RuntimeError('No GPU may be launched')
    monkeypatch.setattr('wmtrain.batch._idle_devices', occupied)
    assert pipeline_run(config, resume=True)['reused'] == 1
    assert calls == ['job0']
    marker = Path(config['output_root']) / 'job0/SOURCE_COMPLETE.json'
    marker.unlink()
    with pytest.raises(ValueError, match='Uncommitted output retained'):
        pipeline_run(config, resume=True)
    assert marker.parent.is_dir()


def test_pipelined_scope_spans_all_encoded_sources_once(runtime, monkeypatch):
    config, calls, _ = runtime
    config['jobs'] = [config['jobs'][0], config['jobs'][1], config['jobs'][3]]
    config['execution'] = 'pipelined'
    config['encoding'] = {'backend': 'exact_u8', 'vae_fusion': 'memory_image_encoder_norm_spatial',
                          'frame_prefetch': 64, 'target_batch_size': 1}
    events = []

    @contextmanager
    def optimized(encoder):
        events.append('enter')
        yield encoder
        events.append('exit')

    monkeypatch.setattr('wmtrain.execution.scope.optimized_runtime', optimized)
    assert pipeline_run(config)['status'] == 'complete'
    assert calls == ['job0', 'job1', 'job3']
    assert events == ['enter', 'exit']
