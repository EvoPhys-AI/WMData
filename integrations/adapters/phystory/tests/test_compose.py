"""Composition is an adapter-private view, with checked immutable branch references."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tarfile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wmtrain.common import read_json, write_json
from wmtrain.compose import TABLES, compose, tables
from wmtrain.model.preprocess.wmdata_reader import WMDataPackage
from wmtrain.quality import read_bindings, snapshot_quality


def write_tables(root, values):
    for name, rows in values.items():
        path = root / (name + '.parquet')
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = dict.fromkeys(key for row in rows for key in row)
        pq.write_table(pa.Table.from_pylist([{key: row[key] if key in row else None for key in fields}
                                           for row in rows]), path)


@pytest.fixture
def source(tmp_path):
    root = tmp_path / 'source'
    write_json(root / 'dataset.json', {'dataset_id': 'fixture', 'dataset_version': 'v1',
        'wmdata_version': '1.0', 'storage_profile': 'wmdata_base_storage_v1'})
    values = {
        'trajectories': [{'trajectory_index': 0, 'trajectory_id': 't0', 'status': 'ready'}],
        'streams': [{'stream_id': 'rgb', 'trajectory_index': 0, 'modality': 'rgb',
            'schema_id': 'rgb/frames@v1', 'sample_count': 3, 'provenance_id': 'native',
            'timestamp_origin': 'sensor_capture', 'camera_frame_id': 'camera', 'pixel_domain_id': 'pixels'}],
        'provenance': [{'provenance_id': 'native', 'origin': 'native', 'source_refs': [],
                        'method_id': None, 'code_version': None, 'config_digest': None}],
        'files': [{'file_id': 1, 'relative_path': 'data/rgb.mp4', 'storage_type': 'video',
            'content_type': 'rgb_video', 'video_width': 4, 'video_height': 4, 'format_version': None}],
        'extents': [{'stream_id': 'rgb', 'file_id': 1, 'logical_sample_start': 0,
            'logical_sample_count': 3, 'video_timestamp_ns': [10, 20, 30], 'video_frame_pts': [0, 1, 2],
            'row_group_id': None, 'row_offset_in_group': None}],
    }
    write_tables(root / 'meta', values)
    (root / 'data').mkdir()
    (root / 'data/rgb.mp4').write_bytes(b'immutable source payload')
    return root


def delta(tmp_path, source, name, *, chain=False, rename_source=False, modify=None):
    root = tmp_path / ('branch-' + name)
    shutil.copytree(source, root)
    head = read_json(source / 'dataset.json')
    values = tables(source)
    source_files = deepcopy(values['files'])
    for position in range(2 if chain else 1):
        version = name + '-' + str(position)
        sid = 'quality-' + version
        fid = 2 + position if type(source_files[0]['file_id']) is int else 'new-' + str(position)
        values['streams'].append({'stream_id': sid, 'trajectory_index': 0,
            'modality': 'example.quality', 'schema_id': 'example/quality@v1', 'sample_count': 3,
            'provenance_id': sid, 'timestamp_origin': 'sensor_capture',
            'camera_frame_id': 'camera', 'pixel_domain_id': 'pixels'})
        values['provenance'].append({'provenance_id': sid, 'origin': 'derived',
            'method_id': 'example/check@v1', 'code_version': 'fixture', 'config_digest': 'fixture',
            'source_refs': [{'kind': 'wmdata_stream', 'namespace': 'wmdata:fixture:' + version,
                             'object_id': 'rgb'}]})
        path = 'data/labels' + str(position) + '.parquet'
        values['files'].append({'file_id': fid, 'relative_path': path, 'storage_type': 'parquet',
            'content_type': 'example/quality', 'format_version': 'parquet_aligned_v1'})
        values['extents'].append({'stream_id': sid, 'file_id': fid, 'logical_sample_start': 0,
            'logical_sample_count': 3, 'row_group_id': 0, 'row_offset_in_group': 0})
        pq.write_table(pa.table({'timestamp_ns': [10, 20, 30], 'flag': ['false', 'unknown', 'true']}), root / path)
        header = {**head, 'dataset_version': version}
        if chain:
            header.update(wmdata_version='1.1', metadata_path='meta/versions/' + version)
            directory = root / header['metadata_path']
        else:
            directory = root / 'meta'
        if rename_source:
            values['files'][0]['relative_path'] = 'data/inherited/rgb.mp4'
        if modify is not None:
            modify(header, values)
        write_tables(directory, values)
        write_json(directory / 'dataset.json', header)
        write_json(directory / 'version.json', {'parent_version': name + '-0' if position else None,
                                               'change_type': 'append' if position else 'initial'})
    write_json(root / 'dataset.json', header)
    registry = {'registry_format': 'wmdata_dataset_local_registry@v1', 'schemas': [
        {'schema_id': 'example/quality@v1', 'modality': 'example.quality', 'contract_path': 'schemas/quality.json'}]}
    write_json(directory / 'registry.json' if chain else root / 'extensions/registry.json', registry)
    write_json(root / 'extensions/schemas/quality.json', {'schema_id': 'example/quality@v1',
        'modality': 'example.quality', 'target_schemas': ['rgb/frames@v1'], 'label_fields': ['flag'],
        'storage': {'storage_type': 'parquet', 'content_type': 'example/quality', 'format_version': 'parquet_aligned_v1'}})
    bundle = {'source_dataset': head, 'output_dataset': header, 'source_file_mapping': [
        {'file_id': row['file_id'], 'source_relative_path': row['relative_path'],
         'output_relative_path': values['files'][index]['relative_path']}
        for index, row in enumerate(source_files)]}
    write_json(root.parent / (name + '-bundle.json'), bundle)
    archive = tmp_path / (name + '.tar.gz')
    with tarfile.open(archive, 'w:gz') as output:
        output.add(root.parent / (name + '-bundle.json'), arcname='bundle.json')
        for path in root.rglob('*'):
            if path.is_file() and path != root / 'data/rgb.mp4':
                output.add(path, arcname='package/' + str(path.relative_to(root)))
    receipt = tmp_path / (name + '-COMMITTED.json')
    write_json(receipt, {'source_root': str(source), 'archive': str(archive), 'archive_bytes': archive.stat().st_size})
    return str(receipt)


def test_independent_branches_colliding_file_ids_paths_and_ancestry(source, tmp_path):
    before = {p: p.read_bytes() for p in source.rglob('*') if p.is_file()}
    branches = {'first': delta(tmp_path, source, 'first', rename_source=True),
                'second': delta(tmp_path, source, 'second', chain=True)}
    output, selected = compose(source, branches, tmp_path / 'work', 'private-v1')
    package = WMDataPackage(output)
    assert package.dataset['adapter_format'] == 'wmtrain_composed_package_v1'
    assert read_json(tmp_path / 'work/COMPOSED.json')['canonical_wmdata_publication'] is False
    assert selected == {'first': ['quality-first-0'], 'second': ['quality-second-0', 'quality-second-1']}
    assert len({row['file_id'] for row in package.files}) == len(package.files) == 4
    assert len({row['relative_path'] for row in package.files}) == 4
    assert all(path.read_bytes() == value for path, value in before.items())
    snapshot_quality(package, tmp_path / 'quality')
    # Only the quality snapshot remains; RGB is not needed to reread native labels.
    shutil.rmtree(output)
    saved = WMDataPackage(tmp_path / 'quality')
    for stream in selected['first'] + selected['second']:
        binding = {'flag': {'stream_id': stream, 'target_stream_id': 'rgb',
                           'field': 'flag', 'alignment': {'method': 'exact'}}}
        assert read_bindings(saved, binding, 0, 'rgb')['flag']['labels'].tolist() == [0, -1, 1]


@pytest.mark.parametrize('field', ['source_root', 'archive_bytes'])
def test_reject_other_source_or_incomplete_archive(source, tmp_path, field):
    marker = delta(tmp_path, source, 'one')
    record = read_json(marker)
    record[field] = str(tmp_path / 'other') if field == 'source_root' else 1
    write_json(marker, record)
    with pytest.raises(ValueError, match='another source|Incomplete'):
        compose(source, {'one': marker}, tmp_path / 'work', 'private')


def test_reject_changed_source_and_same_namespace_different_branch(source, tmp_path):
    def change(header, values):
        values['streams'][0]['sample_count'] = 4
    bad = delta(tmp_path, source, 'bad', modify=change)
    with pytest.raises(ValueError, match='changed source streams'):
        compose(source, {'bad': bad}, tmp_path / 'bad-work', 'private')

    first = delta(tmp_path, source, 'one')
    def same_version(header, values):
        header['dataset_version'] = 'one-0'
    second = delta(tmp_path, source, 'two', modify=same_version)
    with pytest.raises(ValueError, match='Conflicting branch namespace'):
        compose(source, {'one': first, 'two': second}, tmp_path / 'work', 'private')


def test_append_ancestry_cannot_rewrite_inherited_stream(source, tmp_path):
    def change(header, values):
        if header['dataset_version'].endswith('-1'):
            values['streams'][1]['sample_count'] = 4
    marker = delta(tmp_path, source, 'chain', chain=True, modify=change)
    with pytest.raises(ValueError, match='Append ancestor metadata changed: streams'):
        compose(source, {'chain': marker}, tmp_path / 'work', 'private')


def test_string_file_ids_remain_string_and_source_root_is_never_work(source, tmp_path):
    values = tables(source)
    values['files'][0]['file_id'] = 'video'
    values['extents'][0]['file_id'] = 'video'
    write_tables(source / 'meta', values)
    marker = delta(tmp_path, source, 'one')
    output, _ = compose(source, {'one': marker}, tmp_path / 'work', 'private')
    assert {row['file_id'] for row in tables(output)['files']} == {'video', 'wmtrain/one/new-0'}
    with pytest.raises(ValueError, match='outside the immutable source'):
        compose(source, {}, source / 'work', 'private')
    assert not (source / 'work').exists()
