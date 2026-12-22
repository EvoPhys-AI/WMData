import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wmdata_standard.contracts import dataset_contract, load_contract, storage_contract, validate_storage_dispatch
from wmdata_standard.depth import (DEPTH_U16_ARROW_SCHEMA, DEPTH_U16_FORMAT,
    check_depth_arrow_schema, decode_depth_table, depth_physical_columns, iter_depth_frames)
from wmdata_standard.validator import validate_dataset
from test_depth import add_depth
from test_validator import _refresh_file_metadata

PROFILE = 'wmdata_depth_u16_mm_v1'
BASE = 'wmdata_base_storage_v1'


def compact_row(**changes):
    result = dict(timestamp_ns=0, depth_mm=[[1000, 0]], valid_mask=[[1, 0]], status='valid', fail_reason=None)
    result.update(changes)
    return result


def table(rows=None):
    return pa.Table.from_pylist(rows or [compact_row()], schema=DEPTH_U16_ARROW_SCHEMA)


def test_profile_registry_matches_dataset_contract():
    ids = [item['profile_id'] for item in load_contract('storage-profiles.json')['profiles']]
    assert ids == dataset_contract()['properties']['storage_profile']['enum']
    assert storage_contract()['profile_id'] == BASE
    assert storage_contract(PROFILE)['profile_id'] == PROFILE
    with pytest.raises(ValueError, match='storage_profile'):
        storage_contract('unknown')


def test_all_codes_have_exact_legacy_float32_bits():
    codes = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    payload = table([compact_row(depth_mm=codes.tolist(), valid_mask=(codes > 0).astype('uint8').tolist())])
    decoded = decode_depth_table(payload, format_version=DEPTH_U16_FORMAT)
    actual = np.array(decoded['depth_m'][0].as_py(), dtype='float32')
    expected = codes.astype('float32') / np.float32(1000)
    np.testing.assert_array_equal(actual.view('uint32'), expected.view('uint32'))
    assert 'depth_mm' not in decoded.column_names


@pytest.mark.parametrize('changes', [dict(valid_mask=[[2, 0]]), dict(depth_mm=[[0, 0]]),
    dict(depth_mm=[[1000, 1]]), dict(depth_mm=[[None, 0]]), dict(valid_mask=[None]),
    dict(depth_mm=[[1000]]), dict(status='fail'), dict(status='unknown'),
    dict(fail_reason='unexpected'), dict(timestamp_ns=None), dict(depth_mm=None),
    dict(status='fail', depth_mm=None, valid_mask=None, fail_reason=' ')])
def test_compact_malformed_values_rejected(changes):
    with pytest.raises(ValueError):
        decode_depth_table(table([compact_row(**changes)]), format_version=DEPTH_U16_FORMAT)


def test_compact_fail_and_all_invalid(tmp_path):
    payload = table([compact_row(depth_mm=[[0, 0]], valid_mask=[[0, 0]]),
        compact_row(timestamp_ns=1, depth_mm=None, valid_mask=None, status='fail', fail_reason='missing')])
    path = tmp_path / 'depth.parquet'
    pq.write_table(payload, path, row_group_size=1)
    frames = list(iter_depth_frames(path, format_version=DEPTH_U16_FORMAT))
    assert frames[0].width == 2 and frames[1].width is None


def test_projection_and_schema():
    assert depth_physical_columns(['timestamp_ns'], format_version=DEPTH_U16_FORMAT) == ['timestamp_ns']
    assert decode_depth_table(table().select(['timestamp_ns']), format_version=DEPTH_U16_FORMAT).column_names == ['timestamp_ns']
    requested = ['fail_reason', 'depth_m', 'timestamp_ns']
    physical = depth_physical_columns(requested, format_version=DEPTH_U16_FORMAT)
    result = decode_depth_table(table().select(physical), format_version=DEPTH_U16_FORMAT)
    assert result.column_names[:3] == requested
    with pytest.raises(ValueError, match='missing'):
        check_depth_arrow_schema(table().drop(['depth_mm']).schema, format_version=DEPTH_U16_FORMAT)
    wrong = table().set_column(1, 'depth_mm', pa.array([[[1000., 0.]]], type=pa.list_(pa.list_(pa.float32()))))
    with pytest.raises(ValueError, match='depth_mm'):
        decode_depth_table(wrong, format_version=DEPTH_U16_FORMAT)


@pytest.mark.parametrize('profile,schema,content,fmt,storage', [
    (BASE, 'depth/z_image@v1', 'depth_image', DEPTH_U16_FORMAT, 'parquet'),
    (PROFILE, 'depth/z_image@v1', 'depth_image', 'parquet_aligned_v1', 'parquet'),
    (PROFILE, 'camera_pose/pose9@v1', 'camera_pose', DEPTH_U16_FORMAT, 'parquet'),
    (PROFILE, 'depth/z_image@v1', 'depth_image', DEPTH_U16_FORMAT, 'video'),
])
def test_dispatch_rejects_mismatches(profile,schema,content,fmt,storage):
    with pytest.raises(ValueError):
        validate_storage_dispatch(profile,schema,content,fmt,storage)


def install_compact(root):
    path = add_depth(root)
    source = pq.read_table(path).to_pylist()
    for row in source:
        row['depth_mm'] = [[1000] * 32 for _ in range(24)]
        del row['depth_m']
    pq.write_table(table(source), path, row_group_size=1)
    meta = root / 'meta/files.parquet'
    files = pq.read_table(meta).to_pylist()
    next(row for row in files if row['file_id'] == 20)['format_version'] = DEPTH_U16_FORMAT
    pq.write_table(pa.Table.from_pylist(files), meta)
    dataset = root / 'dataset.json'
    value = json.loads(dataset.read_text()); value['storage_profile'] = PROFILE
    dataset.write_text(json.dumps(value))
    _refresh_file_metadata(root, 20, path)
    return path


@pytest.mark.parametrize('mutation', ['none', 'dimensions', 'time', 'calibration'])
def test_compact_dataset_preserves_cross_extent_checks(tmp_path, mutation):
    path = install_compact(tmp_path)
    if mutation in {'dimensions', 'time'}:
        rows = pq.read_table(path).to_pylist()
        if mutation == 'time': rows[1]['timestamp_ns'] = 0
        else:
            rows[1]['depth_mm'] = [[1000] * 16 for _ in range(24)]
            rows[1]['valid_mask'] = [[1] * 16 for _ in range(24)]
        pq.write_table(table(rows), path, row_group_size=1)
        _refresh_file_metadata(tmp_path, 20, path)
    elif mutation == 'calibration':
        meta = tmp_path / 'meta/streams.parquet'
        rows = pq.read_table(meta).to_pylist()
        next(row for row in rows if row['stream_id'] == 'depth')['pixel_domain_id'] = 'missing-domain'
        pq.write_table(pa.Table.from_pylist(rows), meta)
    report = validate_dataset(tmp_path, deep=True)
    assert report.ok == (mutation == 'none'), report.errors


@pytest.mark.parametrize('kind', ['fixed', 'large'])
def test_compact_list_variants_and_slices(kind):
    payload = table([compact_row(timestamp_ns=0), compact_row(timestamp_ns=1)])
    for name, leaf in [('depth_mm', pa.uint16()), ('valid_mask', pa.uint8())]:
        dtype = pa.list_(pa.list_(leaf, 2), 1) if kind == 'fixed' else pa.large_list(pa.large_list(leaf))
        payload = payload.set_column(payload.schema.get_field_index(name), name,
            pa.array(payload[name].to_pylist(), type=dtype))
    decoded = decode_depth_table(payload.slice(1, 1), format_version=DEPTH_U16_FORMAT)
    assert decoded['depth_m'].to_pylist() == [[[1., 0.]]]
    assert decoded['timestamp_ns'].to_pylist() == [1]
