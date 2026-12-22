"""CPU integration of generic plans, frozen quality evidence and cheap Policy views."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wmtrain.encode import PersistentEncoder
from wmtrain.prepare import prepare_run
from wmtrain.views import build_view


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    names = set().union(*(row.keys() for row in rows))
    pq.write_table(pa.Table.from_pylist([
        {name: row[name] if name in row else None for name in names} for row in rows]), path)


def file_bytes(root):
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob('*') if path.is_file()}


def make_package(root, recording, version):
    """Four overlapping 33-frame candidates exercise A, B, C and review."""
    count = 129
    times = np.rint(np.arange(count) * 1e9 / 30).astype(np.int64)
    dataset = {'dataset_id': 'shared-dataset', 'dataset_version': 'source-v1',
               'wmdata_version': '1.0', 'storage_profile': 'wmdata_base_storage_v1'}
    write_json(root / 'dataset.json', dataset)
    schema = 'example/quality/rgb_evidence@v1'
    streams = [
        {'stream_id': 'rgb', 'trajectory_index': 0, 'modality': 'rgb', 'schema_id': 'rgb/frames@v1',
         'sample_count': count, 'timestamp_origin': 'sensor_capture', 'provenance_id': 'native',
         'camera_frame_id': 'head-camera', 'pixel_domain_id': 'head-pixels'},
        {'stream_id': 'pose', 'trajectory_index': 0, 'modality': 'camera_pose', 'schema_id': 'camera_pose/pose9@v1',
         'sample_count': count, 'timestamp_origin': 'sensor_capture', 'provenance_id': 'native',
         'camera_frame_id': 'head-camera'},
        {'stream_id': 'calibration', 'trajectory_index': 0, 'modality': 'camera_calibration',
         'schema_id': 'camera_calibration/pinhole@v1', 'sample_count': 1,
         'timestamp_origin': 'sensor_capture', 'provenance_id': 'native',
         'camera_frame_id': 'head-camera', 'pixel_domain_id': 'head-pixels'},
        {'stream_id': 'quality', 'trajectory_index': 0, 'modality': 'example.quality', 'schema_id': schema,
         'sample_count': count, 'timestamp_origin': 'sensor_capture', 'provenance_id': 'quality-provenance',
         'camera_frame_id': 'head-camera', 'pixel_domain_id': 'head-pixels'}]
    files = [
        {'file_id': 'video', 'relative_path': 'data/video.mp4', 'storage_type': 'video',
         'content_type': 'rgb_video', 'format_version': 'video_h264_v1', 'video_width': 640, 'video_height': 480},
        {'file_id': 'pose-file', 'relative_path': 'data/pose.parquet', 'storage_type': 'parquet',
         'content_type': 'camera_pose9', 'format_version': 'parquet_aligned_v1'},
        {'file_id': 'calibration-file', 'relative_path': 'data/calibration.parquet', 'storage_type': 'parquet',
         'content_type': 'camera_calibration_pinhole', 'format_version': 'parquet_aligned_v1'},
        {'file_id': 'quality-file', 'relative_path': 'data/quality.parquet', 'storage_type': 'parquet',
         'content_type': 'example/quality/rgb_evidence', 'format_version': 'parquet_aligned_v1'}]
    extents = []
    for sid, fid, size in [('rgb', 'video', count), ('pose', 'pose-file', count),
                           ('calibration', 'calibration-file', 1), ('quality', 'quality-file', count)]:
        extents.append({'stream_id': sid, 'file_id': fid, 'logical_sample_start': 0,
                        'logical_sample_count': size, 'row_group_id': None if sid == 'rgb' else 0,
                        'row_offset_in_group': None if sid == 'rgb' else 0,
                        'video_timestamp_ns': times.tolist() if sid == 'rgb' else None,
                        'video_frame_pts': list(range(count)) if sid == 'rgb' else None})
    provenance = [
        {'provenance_id': 'native', 'origin': 'native', 'method_id': 'fixture/native@v1',
         'code_version': 'fixture', 'config_digest': 'fixture-configuration', 'source_refs': []},
        {'provenance_id': 'quality-provenance', 'origin': 'derived', 'method_id': 'fixture/quality@v1',
         'code_version': 'fixture', 'config_digest': 'fixture-configuration', 'source_refs': [
             {'kind': 'wmdata_stream', 'namespace': 'wmdata:shared-dataset:source-v1', 'object_id': 'rgb'}]}]
    tables = {'streams': streams, 'files': files, 'extents': extents, 'provenance': provenance,
              'trajectories': [{'trajectory_index': 0, 'trajectory_id': recording,
                                'source_recording_id': recording, 'status': 'ready'}]}
    for name, rows in tables.items():
        write_rows(root / 'meta' / (name + '.parquet'), rows)
    fields = ['near_black', 'motion_blur', 'context_readable', 'target_valid', 'unused_stripe']
    write_json(root / 'extensions/registry.json', {'registry_format': 'wmdata_dataset_local_registry@v1',
        'schemas': [{'schema_id': schema, 'modality': 'example.quality', 'contract_path': 'schemas/quality.json'}]})
    write_json(root / 'extensions/schemas/quality.json', {'schema_id': schema, 'modality': 'example.quality',
        'target_schemas': ['rgb/frames@v1'], 'label_fields': fields,
        'storage': {'content_type': 'example/quality/rgb_evidence', 'storage_type': 'parquet',
                    'format_version': 'parquet_aligned_v1'}})
    root.joinpath('data').mkdir()
    if shutil.which('ffmpeg') is None or shutil.which('ffprobe') is None:
        pytest.skip('preparation integration requires ffmpeg and ffprobe')
    # Preparation resolves physical PTS; Policy reads remain metadata-only.
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=gray:s=640x480:r=30',
        '-frames:v', str(count), '-c:v', 'libx264', '-threads', '1', '-g', '1',
        '-pix_fmt', 'yuv420p', '-video_track_timescale', '30', str(root / 'data/video.mp4')], check=True)
    poses = [[float(position) / 1000, 0., 0., 1., 0., 0., 0., 1., 0.] for position in range(count)]
    pq.write_table(pa.table({'timestamp_ns': times, 'status': ['valid'] * count, 'pose9': poses}),
                   root / 'data/pose.parquet')
    write_rows(root / 'data/calibration.parquet', [{'timestamp_ns': 0, 'status': 'valid',
                                                  'fx': 500., 'fy': 500., 'cx': 320., 'cy': 240.}])
    black = ['false'] * count
    black[10] = 'true'
    blur = ['false'] * count
    blur[45] = 'true'
    valid = ['true'] * count
    valid[110] = 'unknown'
    pq.write_table(pa.table({'timestamp_ns': times, 'near_black': black, 'motion_blur': blur,
        'context_readable': ['true'] * count, 'target_valid': valid,
        'unused_stripe': ['unknown' if i % 2 else 'false' for i in range(count)]}), root / 'data/quality.parquet')
    if version == '1.1':
        parent = root / 'meta/versions/source-v1'
        child = root / 'meta/versions/annotated-v2'
        parent.mkdir(parents=True)
        child.mkdir()
        for name, rows in tables.items():
            if name == 'streams':
                inherited = [row for row in rows if row['stream_id'] != 'quality']
            elif name == 'files':
                inherited = [row for row in rows if row['file_id'] != 'quality-file']
            elif name == 'extents':
                inherited = [row for row in rows if row['stream_id'] != 'quality']
            elif name == 'provenance':
                inherited = [row for row in rows if row['provenance_id'] != 'quality-provenance']
            else:
                inherited = rows
            write_rows(parent / (name + '.parquet'), inherited)
            shutil.move(root / 'meta' / (name + '.parquet'), child / (name + '.parquet'))
        write_json(parent / 'dataset.json', dataset)
        write_json(parent / 'version.json', {'parent_version': None, 'change_type': 'initial'})
        dataset = {**dataset, 'wmdata_version': '1.1', 'dataset_version': 'annotated-v2',
                   'metadata_path': 'meta/versions/annotated-v2/'}
        write_json(child / 'dataset.json', dataset)
        write_json(child / 'version.json', {'parent_version': 'source-v1', 'change_type': 'append',
            'added_ids': {'streams': ['quality'], 'files': ['quality-file'],
                          'provenance': ['quality-provenance'], 'trajectories': []}})
        shutil.move(root / 'extensions/registry.json', child / 'registry.json')
        write_json(root / 'dataset.json', dataset)
    return {'id': recording, 'package_root': str(root), 'rgb_stream_ids': ['rgb'], 'hand_stream_ids': []}


def test_prepare_keeps_explicit_logical_mount_paths_for_resume(tmp_path):
    from wmtrain.batch import _prepare_job

    job = make_package(tmp_path / 'physical-source', 'recording', '1.1')
    alias = tmp_path / 'logical-source'
    alias.symlink_to(tmp_path / 'physical-source', target_is_directory=True)
    job['package_root'] = str(alias)
    physical = tmp_path / 'physical-control'
    physical.mkdir()
    logical = tmp_path / 'logical-control'
    logical.symlink_to(physical, target_is_directory=True)
    root = logical / 'job'
    options = {'max_model_frames': None, 'max_pose_gap_ms': None,
               'max_hand_distance_ms': 100., 'missing_hand_policy': 'allow'}
    prepared = _prepare_job(job, {'prepare_options': options}, str(root))
    assert prepared['index']['packages'][0]['package_root'] == str(alias)
    plan = prepared['index']['sequences'][0]
    assert plan['wmdata_root'] == str(alias)
    assert plan['video_path'].startswith(str(alias) + '/')
    assert plan['timeline_path'].startswith(str(logical) + '/')
    assert json.loads(Path(plan['timeline_path']).with_name('plan.json').read_text()) == plan
    before = {p: p.read_bytes() for p in physical.rglob('*') if p.is_file()}
    resumed = _prepare_job(job, {'prepare_options': options}, str(root))
    assert resumed['index'] == prepared['index']
    assert before == {p: p.read_bytes() for p in physical.rglob('*') if p.is_file()}


def policy():
    bindings = {}
    for alias, field in [('black', 'near_black'), ('blur', 'motion_blur'),
                         ('readable', 'context_readable'), ('valid', 'target_valid')]:
        bindings[alias] = {'stream_id': 'quality', 'field': field, 'target_stream_id': 'rgb',
                           'alignment': {'method': 'exact'}}
    rules = [
        {'id': 'black-hit', 'expression': {'equals': {'binding': 'black', 'value': 'true'}},
         'aggregation': {'method': 'any'}},
        {'id': 'blur-hit', 'expression': {'equals': {'binding': 'blur', 'value': 'true'}},
         'aggregation': {'method': 'any'}},
        {'id': 'context-readable', 'expression': {'equals': {'binding': 'readable', 'value': 'true'}},
         'aggregation': {'method': 'all'}},
        {'id': 'target-ready', 'expression': {'equals': {'binding': 'valid', 'value': 'true'}},
         'aggregation': {'method': 'all'}}]
    return {'version': 'integration-policy-v1', 'bindings': bindings, 'rules': rules,
            'hard': ['black-hit'], 'soft': ['blur-hit'], 'context_required': ['context-readable'],
            'target_required': ['target-ready'], 'unknown_target': 'withhold'}


@pytest.mark.parametrize('version', ['1.0', '1.1'])
def test_prepare_preserves_all_quality_and_policy_replay_does_not_encode(version, tmp_path, monkeypatch):
    jobs = [make_package(tmp_path / ('source-' + name), name, version)
            for name in ('recording-one', 'recording-two')]
    originals = [file_bytes(Path(job['package_root'])) for job in jobs]
    options = {'missing_hand_policy': 'allow', 'max_model_frames': None,
               'max_pose_gap_ms': None, 'max_hand_distance_ms': 100.}
    prepared = prepare_run(jobs, tmp_path / 'prepared', options)
    assert prepared['rejected'] == [] and len(prepared['sequences']) == 2
    assert len({item['quality_root'] for item in prepared['packages']}) == 2
    assert len({item['sequence_id'] for item in prepared['sequences']}) == 2
    assert all(item['model_frame_count'] == 129 for item in prepared['sequences'])
    for item, original in zip(prepared['packages'], originals, strict=True):
        quality = Path(item['quality_root'])
        assert (quality / 'data/quality.parquet').read_bytes() == original['data/quality.parquet']
        assert item['quality']['label_fields']['quality'][-1] == 'unused_stripe'
        assert not (quality / 'data/video.mp4').exists()
        if version == '1.1':
            assert item['quality']['verified_reference_versions'] == ['source-v1']
    cache = tmp_path / 'existing-latent-cache'
    cache.mkdir()
    (cache / 'unchanged-latent-marker').write_bytes(b'owned-preexisting-cache')
    cache_before = file_bytes(cache)
    prepared_before = file_bytes(tmp_path / 'prepared')
    calls = []

    def forbidden_vae(*args, **kwargs):
        calls.append('unexpected_vae')
        raise AssertionError('selecting a Policy must not load VAE or initialize CUDA')

    monkeypatch.setattr(PersistentEncoder, '_load', forbidden_vae)
    context = {'history_span_ns': 60_000_000_000, 'context_frames': 0, 'b_fraction': 0.0}
    first = build_view(prepared, policy(), cache, tmp_path / 'view-one', context)
    assert first['natural_window_counts'] == {'A': 2, 'B': 2, 'C': 2, 'withheld': 2, 'total': 8}
    for report in first['reports']:
        assert [window['class'] for window in report['windows']] == ['A', 'B', 'C', None]
        assert report['windows'][0]['reason_codes'] == ['hard:black-hit']
        assert report['windows'][1]['reason_codes'] == ['soft:blur-hit']
        assert report['windows'][2]['reason_codes'] == ['all_required_evidence_satisfied']
        assert report['windows'][3]['reason_codes'] == ['target_unknown:target-ready']
    for name in ('A', 'B', 'C', 'review'):
        rows = json.loads((tmp_path / 'view-one' / (name + '.json')).read_text())
        assert len(rows) == 2
        assert all(row['class'] == (None if name == 'review' else name) for row in rows)
    assert len(first['samples']) == 2
    assert all(item['sample_index'] == 2 and item['quality_refs']['bindings'] == policy()['bindings']
               for item in first['samples'])

    # Re-selection only needs frozen quality and timeline data, not source payloads.
    moved = []
    for position, job in enumerate(jobs):
        hidden = tmp_path / f'source-unavailable-{position}'
        Path(job['package_root']).rename(hidden)
        moved.append(hidden)
    second_policy = deepcopy(policy())
    second_policy.update(version='integration-policy-v2', hard=['black-hit', 'blur-hit'], soft=[])
    second = build_view(prepared, second_policy, cache, tmp_path / 'view-two', context)
    assert second['natural_window_counts'] == {'A': 4, 'B': 0, 'C': 2, 'withheld': 2, 'total': 8}
    third_policy = deepcopy(policy())
    third_policy.update(version='integration-policy-v3', unknown_target='context_only')
    third = build_view(prepared, third_policy, cache, tmp_path / 'view-three', context)
    assert third['natural_window_counts'] == {'A': 2, 'B': 4, 'C': 2, 'withheld': 0, 'total': 8}
    assert first['vae_calls'] == second['vae_calls'] == third['vae_calls'] == 0
    assert calls == []
    assert file_bytes(cache) == cache_before
    assert file_bytes(tmp_path / 'prepared') == prepared_before
    assert [file_bytes(path) for path in moved] == originals
