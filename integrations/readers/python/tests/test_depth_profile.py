"""Logical depth access across registered physical profiles."""
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wmdata_reader import DatasetReader
from wmdata_standard.depth import DEPTH_U16_ARROW_SCHEMA, DEPTH_U16_FORMAT


@pytest.fixture
def depth_dataset(tmp_path):
    root = tmp_path / 'depth'
    (root / 'meta').mkdir(parents=True)
    (root / 'data').mkdir()
    rows = []
    for i in range(19):
        fail = i % 5 == 0
        rows.append(dict(timestamp_ns=i*11, depth_mm=None if fail else [[0, 1, 10687, 65535]],
                         valid_mask=None if fail else [[0, 1, 1, 1]],
                         status='fail' if fail else 'valid', fail_reason='source_invalid' if fail else None))
    with pq.ParquetWriter(root/'data/depth.parquet', DEPTH_U16_ARROW_SCHEMA) as writer:
        # Physical group order deliberately differs from logical order.
        writer.write_table(pa.Table.from_pylist(rows[8:], schema=DEPTH_U16_ARROW_SCHEMA))
        writer.write_table(pa.Table.from_pylist(rows[:8], schema=DEPTH_U16_ARROW_SCHEMA))
    tables = dict(trajectories=[dict(trajectory_index=0)], provenance=[dict(provenance_id='test')],
                  streams=[dict(stream_id='d', sample_count=19, schema_id='depth/z_image@v1')],
                  files=[dict(file_id=1, relative_path='data/depth.parquet', storage_type='parquet',
                              content_type='depth_image', format_version=DEPTH_U16_FORMAT)],
                  extents=[dict(stream_id='d', file_id=1, logical_sample_start=start,
                                logical_sample_count=count, row_group_id=group)
                           for start,count,group in [(8,11,0),(0,8,1)]])
    for name, values in tables.items():
        pq.write_table(pa.Table.from_pylist(values), root/'meta'/f'{name}.parquet')
    (root/'dataset.json').write_text(json.dumps(dict(storage_profile='wmdata_depth_u16_mm_v1')))
    expected=[]
    for row in rows:
        logical=dict(row)
        codes=logical.pop('depth_mm')
        logical['depth_m']=None if codes is None else (np.asarray(codes, dtype=np.float32)/np.float32(1000)).tolist()
        expected.append(logical)
    return root, expected


@pytest.mark.parametrize('cache_bytes', [0, 1500, 1<<20])
def test_depth_requests_preserve_values_nulls_order_and_projection(depth_dataset, cache_bytes):
    root, expected=depth_dataset
    rng=np.random.default_rng(20261022)
    with DatasetReader(root, cache_bytes=cache_bytes) as reader:
        full=reader.read_rows('d')
        assert 'depth_mm' not in full.column_names
        assert full.to_pylist()==expected
        for columns in [['depth_m'], ['status','depth_m','timestamp_ns'], ['valid_mask'], ['fail_reason']]:
            indices=rng.integers(0,19,size=43).tolist()
            assert reader.read_rows('d', indices, columns=columns).to_pylist()==[
                {c:expected[i][c] for c in columns} for i in indices]
            assert reader.read_rows('d',start=5,stop=12,columns=columns).to_pylist()==[
                {c:r[c] for c in columns} for r in expected[5:12]]
            assert reader.read_rows('d', [], columns=columns).column_names==columns
        requests=[[15,2,15,0],[],[17,8,7]]
        assert [t.to_pylist() for t in reader.read_rows_batch('d', requests)]==[
            [expected[i] for i in request] for request in requests]
        assert reader.read_time('d', 6*11, 10*11).to_pylist()==expected[6:10]
        assert reader._table_bytes<=cache_bytes
        assert all('depth_mm' not in table.column_names for table in reader._tables.values())
        with pytest.raises(ValueError,match='physical-only'):
            reader.read_rows('d',columns=['depth_mm'])


def test_timestamp_projection_does_not_read_raster(depth_dataset, monkeypatch):
    original=pq.ParquetFile.read_row_group
    requested=[]
    def observe(self,*args,**kwargs):
        requested.append(kwargs.get('columns'))
        return original(self,*args,**kwargs)
    monkeypatch.setattr(pq.ParquetFile,'read_row_group',observe)
    with DatasetReader(depth_dataset[0]) as reader:
        reader.read_rows('d', columns=['timestamp_ns'])
    assert requested==[['timestamp_ns'],['timestamp_ns']]


def test_unknown_profile_fails_before_metadata_or_payload(depth_dataset):
    root,_=depth_dataset
    (root/'dataset.json').write_text(json.dumps(dict(storage_profile='unknown')))
    (root/'meta/streams.parquet').unlink()
    with pytest.raises(ValueError,match='unsupported storage_profile'):
        DatasetReader(root)


@pytest.mark.parametrize('change', ['profile','schema','content','format','storage'])
def test_dispatch_fails_before_payload(depth_dataset, change):
    root,_=depth_dataset
    if change=='profile':
        (root/'dataset.json').write_text(json.dumps(dict(storage_profile='wmdata_base_storage_v1')))
    elif change=='schema':
        path=root/'meta/streams.parquet';rows=pq.read_table(path).to_pylist();rows[0]['schema_id']='camera_pose/pose9@v1';pq.write_table(pa.Table.from_pylist(rows),path)
    else:
        path=root/'meta/files.parquet';rows=pq.read_table(path).to_pylist()
        key={'content':'content_type','format':'format_version','storage':'storage_type'}[change]
        rows[0][key]={'content':'camera_pose','format':'parquet_aligned_v1','storage':'video'}[change]
        pq.write_table(pa.Table.from_pylist(rows),path)
    (root/'data/depth.parquet').unlink()
    with pytest.raises(ValueError,match='depth|mapping'):
        DatasetReader(root)
