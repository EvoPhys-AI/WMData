"""Metadata-layout, immutable-quality and explicit-binding CPU gates."""
import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wmtrain.model.preprocess.wmdata_reader import WMDataPackage, read_metadata_table
from wmtrain.quality import read_bindings, snapshot_quality


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    names = set().union(*(row.keys() for row in rows))
    pq.write_table(pa.Table.from_pylist([{name: row[name] if name in row else None for name in names}
                                      for row in rows]), path)


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / 'source'
    write_json(root / 'dataset.json', {'dataset_id': 'test', 'dataset_version': 'v1',
                                      'wmdata_version': '1.0', 'storage_profile': 'wmdata_base_storage_v1'})
    sid = 'example/quality/hand@v1'
    streams = [
        {'stream_id': 'rgb', 'schema_id': 'rgb/frames@v1', 'modality': 'rgb', 'sample_count': 3,
         'trajectory_index': 0, 'provenance_id': 'native', 'camera_frame_id': 'camera', 'pixel_domain_id': 'pixels'},
        {'stream_id': 'hand', 'schema_id': 'hand/landmarks21@v1', 'modality': 'hand',
         'sample_count': 3, 'trajectory_index': 0, 'provenance_id': 'native', 'side': 'left'},
        {'stream_id': 'quality', 'schema_id': sid, 'modality': 'example.quality',
         'sample_count': 3, 'trajectory_index': 0, 'provenance_id': 'derived'}]
    for stream in streams:
        stream['timestamp_origin'] = 'sensor_capture'
    write_rows(root / 'meta/streams.parquet', streams)
    write_rows(root / 'meta/trajectories.parquet', [{'trajectory_index': 0, 'trajectory_id': 'trajectory', 'status': 'ready'}])
    write_rows(root / 'meta/provenance.parquet', [
        {'provenance_id': 'native', 'origin': 'native', 'source_refs': []},
        {'provenance_id': 'derived', 'origin': 'derived', 'method_id': 'example/hand@v1',
         'code_version': 'cpu-reference', 'config_digest': 'source-config', 'source_refs': [
             {'kind': 'wmdata_stream', 'namespace': 'wmdata:test:v1', 'object_id': 'hand'}]}])
    write_rows(root / 'meta/files.parquet', [
        {'file_id': 'video', 'relative_path': 'data/rgb.mp4', 'storage_type': 'video', 'content_type': 'rgb_video',
         'video_width': 640, 'video_height': 480},
        {'file_id': 'labels', 'relative_path': 'data/labels.parquet', 'storage_type': 'parquet',
         'content_type': 'example/quality/hand', 'format_version': 'parquet_aligned_v1'},
        {'file_id': 'hand-file', 'relative_path': 'data/hand.parquet', 'storage_type': 'parquet',
         'content_type': 'hand_landmarks21', 'format_version': 'parquet_aligned_v1'}])
    write_rows(root / 'meta/extents.parquet', [
        {'stream_id': 'rgb', 'file_id': 'video', 'logical_sample_start': 0, 'logical_sample_count': 3,
         'video_timestamp_ns': [10, 20, 30], 'video_frame_pts': [0, 1, 2], 'row_group_id': None, 'row_offset_in_group': None},
        {'stream_id': 'quality', 'file_id': 'labels', 'logical_sample_start': 0, 'logical_sample_count': 3,
         'row_group_id': 0, 'row_offset_in_group': 0},
        {'stream_id': 'hand', 'file_id': 'hand-file', 'logical_sample_start': 0, 'logical_sample_count': 3,
         'row_group_id': 0, 'row_offset_in_group': 0}])
    write_json(root / 'extensions/registry.json', {'registry_format': 'wmdata_dataset_local_registry@v1',
        'schemas': [{'schema_id': sid, 'modality': 'example.quality', 'contract_path': 'schemas/hand.json'}]})
    write_json(root / 'extensions/schemas/hand.json', {'schema_id': sid, 'modality': 'example.quality',
        'target_schemas': ['hand/landmarks21@v1'], 'label_fields': ['motion_outlier', 'bone_jump'],
        'storage': {'content_type': 'example/quality/hand', 'storage_type': 'parquet', 'format_version': 'parquet_aligned_v1'}})
    (root / 'data').mkdir()
    (root / 'data/rgb.mp4').write_bytes(b'not decoded by quality selection')
    pq.write_table(pa.table({'timestamp_ns': [9, 19, 31], 'motion_outlier': ['true', 'unknown', 'false'],
                            'bone_jump': ['false', 'false', 'unknown']}), root / 'data/labels.parquet')
    pq.write_table(pa.table({'timestamp_ns': [9, 19, 31], 'positions_ref': [[1.], [2.], [3.]]}), root / 'data/hand.parquet')
    binding = {'m': {'stream_id': 'quality', 'field': 'motion_outlier', 'target_stream_id': 'hand',
                     'alignment': {'method': 'nearest', 'tolerance_ns': 2}, 'side': 'left'}}
    return root, binding


def change_rows(root, name, modify):
    path = root / 'meta' / (name + '.parquet')
    rows = pq.read_table(path).to_pylist()
    modify(rows)
    write_rows(path, rows)


def test_metadata_file_reader_preserves_nested_values_and_schema_metadata(tmp_path):
    schema = pa.schema([
        pa.field('stream_id', pa.string(), metadata={b'field-source': b'wmdata'}),
        pa.field('timestamps', pa.list_(pa.field('element', pa.int64()))),
        pa.field('optional', pa.string()),
    ], metadata={b'contract': b'explicit-file'})
    table = pa.Table.from_pylist([
        {'stream_id': 'left', 'timestamps': [1, 3, 5], 'optional': None},
        {'stream_id': 'right', 'timestamps': [], 'optional': 'present'},
    ], schema=schema)
    path = tmp_path / 'metadata.parquet'
    pq.write_table(table, path)
    actual = read_metadata_table(path)
    assert actual.equals(pq.read_table(path), check_metadata=True)
    assert actual.schema.equals(schema, check_metadata=True)


def test_read_bindings_preserves_native_times_unknown_and_caches(dataset):
    root, bindings = dataset
    package = WMDataPackage(root)
    first = read_bindings(package, bindings, 0, 'rgb')['m']
    np.testing.assert_array_equal(first['timestamps_ns'], [9, 19, 31])
    np.testing.assert_array_equal(first['labels'], [1, -1, 0])
    assert first['labels'].dtype == np.int8
    assert first['alignment'] == {'method': 'nearest', 'tolerance_ns': 2}
    table = package.stream_table(package.streams_by_id['quality'])
    assert table is package.stream_table(package.streams_by_id['quality'])
    assert len(package._parquet_files) == 2


def test_versioned_metadata_path_uses_only_published_version(dataset):
    root, bindings = dataset
    metadata = json.loads((root / 'dataset.json').read_text())
    metadata.update(wmdata_version='1.1', metadata_path='meta/versions/current/')
    target = root / 'meta/versions/current'
    target.mkdir(parents=True)
    for path in list((root / 'meta').glob('*.parquet')):
        shutil.move(path, target / path.name)
    shutil.move(root / 'extensions/registry.json', target / 'registry.json')
    write_json(root / 'dataset.json', metadata)
    (root / 'meta/streams.parquet').write_bytes(b'stale-invalid-metadata')
    package = WMDataPackage(root)
    assert package.meta_root == target
    np.testing.assert_array_equal(read_bindings(package, bindings, 0, 'rgb')['m']['labels'], [1, -1, 0])


def test_snapshot_preserves_all_label_columns_metadata_and_reselects_offline(dataset, tmp_path):
    root, bindings = dataset
    original = {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}
    snapshot = tmp_path / 'quality'
    manifest = snapshot_quality(WMDataPackage(root), snapshot)
    assert manifest['independent_wmdata_package'] is False
    assert manifest['label_fields'] == {'quality': ['motion_outlier', 'bone_jump']}
    assert not (snapshot / 'data/rgb.mp4').exists() and not (snapshot / 'data/hand.parquet').exists()
    for member in manifest['members']:
        path = snapshot / member['path']
        assert path.stat().st_size == member['size']
        if member['path'] in {p.as_posix() for p in original}:
            assert path.read_bytes() == original[Path(member['path'])]
    assert (snapshot / 'data/labels.parquet').read_bytes() == original[Path('data/labels.parquet')]
    shutil.rmtree(root)
    package = WMDataPackage(snapshot)
    selected = read_bindings(package, bindings, 0, 'rgb')['m']
    np.testing.assert_array_equal(selected['labels'], [1, -1, 0])
    bindings['m']['field'] = 'bone_jump'
    np.testing.assert_array_equal(read_bindings(package, bindings, 0, 'rgb')['m']['labels'], [0, 0, -1])


def test_snapshot_serial_and_parallel_members_are_byte_identical(dataset, tmp_path):
    root, _ = dataset
    original = {path.relative_to(root): path.read_bytes() for path in root.rglob('*') if path.is_file()}
    serial, parallel = tmp_path / 'serial', tmp_path / 'parallel'
    a = snapshot_quality(WMDataPackage(root), serial, copy_workers=1)
    b = snapshot_quality(WMDataPackage(root), parallel, copy_workers=4)
    assert a == b
    files = lambda base: {path.relative_to(base): path.read_bytes()
                          for path in base.rglob('*') if path.is_file()}
    assert files(serial) == files(parallel)
    assert files(root) == original


@pytest.mark.parametrize('fault', ['timestamp', 'origin', 'target', 'side', 'support', 'camera', 'dtype', 'other_field', 'storage', 'provenance'])
def test_binding_rejects_malformed_or_cross_scope_evidence(dataset, fault):
    root, bindings = dataset
    if fault == 'timestamp':
        table = pq.read_table(root / 'data/labels.parquet')
        pq.write_table(table.set_column(0, 'timestamp_ns', pa.array([8, 19, 31])), root / 'data/labels.parquet')
    elif fault == 'origin':
        change_rows(root, 'streams', lambda rows: next(s for s in rows if s['stream_id'] == 'quality').update(timestamp_origin='different'))
    elif fault == 'target':
        bindings['m']['target_stream_id'] = 'rgb'
    elif fault == 'side':
        bindings['m']['side'] = 'right'
    elif fault == 'support':
        bindings['m']['support_stream_ids'] = ['rgb']
    elif fault == 'camera':
        change_rows(root, 'streams', lambda rows: next(s for s in rows if s['stream_id'] == 'quality').update(trajectory_index=1))
    elif fault == 'dtype':
        pq.write_table(pa.table({'timestamp_ns': [9, 19, 31], 'motion_outlier': [True, False, True],
                                'bone_jump': ['false'] * 3}), root / 'data/labels.parquet')
    elif fault == 'other_field':
        pq.write_table(pa.table({'timestamp_ns': [9, 19, 31], 'motion_outlier': ['true'] * 3,
                                'bone_jump': ['false', None, 'false']}), root / 'data/labels.parquet')
    elif fault == 'storage':
        change_rows(root, 'files', lambda rows: next(f for f in rows if f['file_id'] == 'labels').update(content_type='wrong'))
    elif fault == 'provenance':
        change_rows(root, 'provenance', lambda rows: next(p for p in rows if p['provenance_id'] == 'derived').update(code_version=None))
    with pytest.raises((ValueError, KeyError)):
        read_bindings(WMDataPackage(root), bindings, 0, 'rgb')


def test_stream_table_respects_row_offsets_and_multiple_extents(dataset):
    root, bindings = dataset
    path = root / 'data/labels.parquet'
    table = pq.read_table(path)
    padded = pa.concat_tables([table.slice(0, 1), table, table.slice(2, 1)])
    pq.write_table(padded, path)
    change_rows(root, 'extents', lambda rows: next(e for e in rows if e['stream_id'] == 'quality').update(row_offset_in_group=1))
    np.testing.assert_array_equal(read_bindings(WMDataPackage(root), bindings, 0, 'rgb')['m']['labels'], [1, -1, 0])


def test_hand_stream_ambiguity_requires_explicit_selection(dataset):
    root, _ = dataset
    change_rows(root, 'streams', lambda rows: rows.append({**next(s for s in rows if s['stream_id'] == 'hand'), 'stream_id': 'other-hand'}))
    package = WMDataPackage(root)
    with pytest.raises(ValueError, match='Multiple hand'):
        package.sequence_descriptors({'ready'}, {'rgb'})


def test_explicit_missing_or_wrong_hand_does_not_fall_back(dataset):
    root, _ = dataset
    package = WMDataPackage(root)
    with pytest.raises(KeyError):
        package.sequence_descriptors({'ready'}, {'rgb'}, {'missing'})
    with pytest.raises(ValueError, match='not landmarks21'):
        package.sequence_descriptors({'ready'}, {'rgb'}, {'rgb'})


def test_timestamp_only_reads_do_not_load_hand_coordinates(dataset):
    root, _ = dataset
    package = WMDataPackage(root)
    native = package.stream_timestamps(package.streams_by_id['hand'])
    np.testing.assert_array_equal(native, [9, 19, 31])
    assert 'hand' not in package._stream_tables
    assert package._row_groups == {}


def test_current_dataset_namespace_is_required_without_verified_lineage(dataset):
    root, bindings = dataset
    change_rows(root, 'provenance', lambda rows: next(p for p in rows if p['provenance_id'] == 'derived')
                ['source_refs'][0].update(namespace='wmdata:test:older-unproven'))
    with pytest.raises(ValueError, match='unproven Dataset namespace'):
        read_bindings(WMDataPackage(root), bindings, 0, 'rgb')


def with_parent(root):
    original = json.loads((root / 'dataset.json').read_text())
    current = {**original, 'wmdata_version': '1.1', 'dataset_version': 'annotated-v2',
               'metadata_path': 'meta/versions/annotated-v2/'}
    parent = root / 'meta/versions/v1'
    child = root / 'meta/versions/annotated-v2'
    parent.mkdir(parents=True)
    child.mkdir()
    write_json(parent / 'dataset.json', original)
    write_json(parent / 'version.json', {'change_type': 'initial', 'parent_version': None})
    write_json(child / 'dataset.json', current)
    write_json(child / 'version.json', {'change_type': 'append', 'parent_version': 'v1'})
    for path in list((root / 'meta').glob('*.parquet')):
        shutil.copyfile(path, parent / path.name)
        shutil.move(path, child / path.name)
    shutil.move(root / 'extensions/registry.json', child / 'registry.json')
    write_json(root / 'dataset.json', current)
    return parent, child


def test_verified_append_chain_accepts_original_namespace_and_survives_snapshot(dataset, tmp_path):
    root, bindings = dataset
    parent, child = with_parent(root)
    package = WMDataPackage(root)
    np.testing.assert_array_equal(read_bindings(package, bindings, 0, 'rgb')['m']['labels'], [1, -1, 0])
    assert list(package.quality_lineage) == ['v1']
    destination = tmp_path / 'quality-snapshot'
    receipt = snapshot_quality(package, destination)
    assert receipt['verified_reference_versions'] == ['v1']
    assert (destination / parent.relative_to(root) / 'streams.parquet').is_file()
    assert (destination / child.relative_to(root) / 'registry.json').is_file()
    shutil.rmtree(root)
    np.testing.assert_array_equal(read_bindings(WMDataPackage(destination), bindings, 0, 'rgb')['m']['labels'], [1, -1, 0])


@pytest.mark.parametrize('fault', ['parent_identity', 'parent_version', 'stream', 'file', 'extent', 'provenance', 'trajectory', 'not_append'])
def test_historical_namespace_requires_exact_published_parent_evidence(dataset, fault):
    root, bindings = dataset
    parent, child = with_parent(root)
    if fault in ('parent_identity', 'parent_version'):
        path = parent / 'dataset.json'
        data = json.loads(path.read_text())
        data['dataset_id' if fault == 'parent_identity' else 'dataset_version'] = 'wrong'
        write_json(path, data)
    elif fault == 'not_append':
        write_json(child / 'version.json', {'change_type': 'replace', 'parent_version': 'v1'})
    else:
        name = {'stream': 'streams', 'file': 'files', 'extent': 'extents',
                'provenance': 'provenance', 'trajectory': 'trajectories'}[fault]
        path = parent / (name + '.parquet')
        rows = pq.read_table(path).to_pylist()
        if fault == 'stream':
            rows[0]['sample_count'] += 1
        elif fault == 'file':
            rows[0]['relative_path'] = 'data/changed.mp4'
        elif fault == 'extent':
            rows[0]['logical_sample_count'] += 1
        elif fault == 'provenance':
            rows[0]['origin'] = 'different'
        elif fault == 'trajectory':
            rows[0]['trajectory_id'] = 'different'
        write_rows(path, rows)
    with pytest.raises(ValueError):
        read_bindings(WMDataPackage(root), bindings, 0, 'rgb')
