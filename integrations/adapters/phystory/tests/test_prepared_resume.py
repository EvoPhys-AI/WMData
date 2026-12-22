"""Resume must bind the current request to the preparation that produced it."""
from copy import deepcopy
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wmtrain.batch import _prepare_job
from wmtrain.common import read_json
from wmtrain.prepare import prepare_run
from wmtrain.process import process_run
from test_prepare_view import make_package, write_rows


OPTIONS = {'max_model_frames': None, 'max_pose_gap_ms': None,
           'max_hand_distance_ms': 100., 'missing_hand_policy': 'allow'}


def add_alternate_stream(root, kind):
    metadata = root / 'meta/versions/annotated-v2'
    streams = pq.read_table(metadata / 'streams.parquet').to_pylist()
    extents = pq.read_table(metadata / 'extents.parquet').to_pylist()
    if kind == 'rgb':
        streams.append({**streams[0], 'stream_id': 'another-rgb'})
        extents.append({**extents[0], 'stream_id': 'another-rgb'})
    else:
        parent = root / 'meta/versions/source-v1/streams.parquet'
        inherited = pq.read_table(parent).to_pylist()
        write_rows(parent, [{**row, 'side': None} for row in inherited])
        times = extents[0]['video_timestamp_ns']
        pq.write_table(pa.table({'timestamp_ns': pa.array(times, type=pa.int64()),
            'status': ['valid'] * len(times),
            'positions_ref': pa.array([[[0., 0., 1.]] * 21] * len(times),
                                     type=pa.list_(pa.list_(pa.float32(), 3), 21))}),
            root / 'data/another-hand.parquet')
        streams.append({'stream_id': 'another-hand', 'trajectory_index': 0, 'modality': 'hand',
            'schema_id': 'hand/landmarks21@v1', 'sample_count': len(times), 'side': 'left',
            'timestamp_origin': 'sensor_capture', 'provenance_id': 'native'})
        files = pq.read_table(metadata / 'files.parquet').to_pylist()
        files.append({'file_id': 'another-hand-file', 'relative_path': 'data/another-hand.parquet',
            'storage_type': 'parquet', 'content_type': 'hand_landmarks', 'format_version': 'parquet_aligned_v1'})
        write_rows(metadata / 'files.parquet', files)
        extents.append({'stream_id': 'another-hand', 'file_id': 'another-hand-file',
            'logical_sample_start': 0, 'logical_sample_count': len(times),
            'row_group_id': 0, 'row_offset_in_group': 0})
    write_rows(metadata / 'streams.parquet', streams)
    write_rows(metadata / 'extents.parquet', extents)


@pytest.mark.parametrize('entry', ['batch', 'run'])
@pytest.mark.parametrize('change', ['rgb', 'hand', 'frozen-version', 'metadata-path', 'active-version', 'legacy-index'])
def test_cached_preparation_rejects_changed_input_before_encoding(tmp_path, monkeypatch, entry, change):
    job = make_package(tmp_path / 'source', 'recording', '1.1')
    if change in ('rgb', 'hand'):
        add_alternate_stream(Path(job['package_root']), change)
    root = tmp_path / 'job'
    prepare_run([job], root / 'prepared', OPTIONS)
    before = (root / 'prepared/index.json').read_bytes()
    changed = deepcopy(job)
    if change == 'rgb':
        changed['rgb_stream_ids'] = ['another-rgb']
    elif change == 'hand':
        changed['hand_stream_ids'] = ['another-hand']
    elif change == 'frozen-version':
        changed['dataset_version'] = 'different-version'
    elif change == 'metadata-path':
        changed['metadata_path'] = 'meta/versions/other'
    elif change == 'active-version':
        header = Path(job['package_root']) / 'dataset.json'
        dataset = read_json(header)
        dataset['dataset_version'] = 'different-version'
        header.write_text(json.dumps(dataset))
    else:
        path = root / 'prepared/index.json'
        index = read_json(path)
        index.pop('input_identity', None)
        path.write_text(json.dumps(index))
        before = path.read_bytes()

    if change in ('rgb', 'hand'):
        fresh = prepare_run([changed], tmp_path / 'fresh', OPTIONS)['sequences'][0]
        assert (fresh['rgb_stream_id'] == 'another-rgb' if change == 'rgb'
                else fresh['hand_stream_ids'] == ['another-hand'])

    def forbidden(*args, **kwargs):
        pytest.fail('Changed preparation must be rejected before encoding')

    monkeypatch.setattr('wmtrain.encode.encode_run', forbidden)
    with pytest.raises(ValueError, match='[Ii]dentity|frozen|[Pp]repared'):
        if entry == 'batch':
            _prepare_job(changed, {'prepare_options': OPTIONS}, root)
        else:
            process_run({'jobs': [changed], 'output_root': str(root), 'prepare_options': OPTIONS,
                         'encoding': {}, 'policy': {}, 'context_config': {}})
    assert (root / 'prepared/index.json').read_bytes() == before


def test_run_reuses_identical_preparation_for_a_new_policy(tmp_path, monkeypatch):
    job = make_package(tmp_path / 'source', 'recording', '1.1')
    root = tmp_path / 'job'
    prepared = prepare_run([job], root / 'prepared', OPTIONS)
    before = (root / 'prepared/index.json').read_bytes()
    seen = []

    def encode(index, cache, config, **kwargs):
        seen.append(index)
        return {'status': 'pass'}

    monkeypatch.setattr('wmtrain.encode.encode_run', encode)
    monkeypatch.setattr('wmtrain.views.build_view', lambda *args: {'natural_window_counts': {}})
    result = process_run({'jobs': [job], 'output_root': str(root), 'prepare_options': OPTIONS,
                          'encoding': {}, 'policy': {'version': 'new-policy'}, 'context_config': {}})
    assert result['status'] == 'pass' and seen == [prepared]
    assert (root / 'prepared/index.json').read_bytes() == before
