from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wmdata_standard.depth import DEPTH_ARROW_SCHEMA, iter_depth_frames
from wmdata_standard.validator import validate_dataset
from test_validator import _build_dataset, _file_row, _refresh_file_metadata


def row(timestamp=0, **changes):
    result = dict(timestamp_ns=timestamp, depth_m=[[1., 0.]], valid_mask=[[1, 0]],
                  status="valid", fail_reason=None)
    result.update(changes)
    return result


@pytest.mark.parametrize("changes", [
    {"depth_m": [[-1., 0.]]}, {"depth_m": [[float("nan"), 0.]]},
    {"depth_m": [[float("inf"), 0.]]}, {"depth_m": [[0., 0.]]},
    {"depth_m": [[1., 1.]]}, {"valid_mask": [[2, 0]]},
    {"depth_m": [[1.]]}, {"depth_m": [[1., None]]}, {"valid_mask": [None]},
    {"depth_m": []}, {"status": "unknown"}, {"fail_reason": "unexpected"},
    {"status": "fail", "fail_reason": "missing"}, {"timestamp_ns": -1},
    {"status": "fail", "depth_m": None, "valid_mask": None, "fail_reason": " "},
])
def test_depth_rejects_invalid_payload(tmp_path, changes):
    path = tmp_path / "bad.parquet"
    pq.write_table(pa.Table.from_pylist([row(**changes)], schema=DEPTH_ARROW_SCHEMA), path)
    with pytest.raises(ValueError):
        list(iter_depth_frames(path))


def test_depth_valid_all_invalid_failed_and_duplicate_times(tmp_path):
    path = tmp_path / "depth.parquet"
    rows = [row(), row(depth_m=[[0., 0.]], valid_mask=[[0, 0]]),
            row(1, depth_m=None, valid_mask=None, status="fail", fail_reason="source_missing")]
    pq.write_table(pa.Table.from_pylist(rows, schema=DEPTH_ARROW_SCHEMA), path, row_group_size=1)
    frames = list(iter_depth_frames(path))
    assert [f.timestamp_ns for f in frames] == [0, 0, 1]
    assert frames[1].width == 2 and frames[2].width is None


def test_depth_checks_type_before_narrowing(tmp_path):
    path = tmp_path / "wrong.parquet"
    table = pa.Table.from_pylist([row()], schema=DEPTH_ARROW_SCHEMA)
    table = table.set_column(2, "valid_mask", pa.array([[[256, 0]]], type=pa.list_(pa.list_(pa.int32()))))
    pq.write_table(table, path)
    with pytest.raises(ValueError, match="valid_mask"):
        list(iter_depth_frames(path))


@pytest.mark.parametrize('field,value',[('stream_id','wrong'),('sample_index',4),('frame_index',4)])
def test_depth_extent_identity_is_validated(tmp_path,field,value):
    path=add_depth(tmp_path)
    table=pq.read_table(path).append_column(field,pa.array([value,value]))
    pq.write_table(table,path,row_group_size=1)
    _refresh_file_metadata(tmp_path, 20, path)
    report=validate_dataset(tmp_path,deep=True)
    assert not report.ok
    assert any(field in error for error in report.errors),report.errors


def add_depth(root: Path, *, separate=False, calibration="camera_calibration/pinhole@v2"):
    _build_dataset(root)
    camera, pixel = ("depth-camera", "depth-pixels") if separate else ("camera-0", "pixels-0")
    def rows(name): return pq.read_table(root / f"meta/{name}.parquet").to_pylist()
    streams, files, extents = rows("streams"), rows("files"), rows("extents")
    streams.append(dict(stream_id="depth", trajectory_index=0, modality="depth", schema_id="depth/z_image@v1",
                        sample_count=2, timestamp_origin="sensor_capture", provenance_id="prov-rgb",
                        camera_frame_id=camera, pixel_domain_id=pixel, side=None))
    payload = root / "data/depth.parquet"
    frame = dict(depth_m=[[1.]*32 for _ in range(24)], valid_mask=[[1]*32 for _ in range(24)])
    pq.write_table(pa.Table.from_pylist([row(100_000_000, **frame), row(600_000_000, **frame)], schema=DEPTH_ARROW_SCHEMA), payload, row_group_size=1)
    files.append(_file_row(20, "data/depth.parquet", "parquet", "depth_image", "parquet_aligned_v1", payload))
    for group in range(2):
        extents.append(dict(stream_id="depth", logical_sample_start=group, logical_sample_count=1,
                            file_id=20, row_group_id=group, video_pts_start=None, row_offset_in_group=None))
    if separate:
        existing = next(s for s in streams if s['modality'] == 'camera_calibration')
        streams.append({**existing, 'stream_id':'depth-cal', 'schema_id':calibration,
                        'camera_frame_id':camera, 'pixel_domain_id':pixel})
        oldextent = next(e for e in extents if e['stream_id'] == existing['stream_id'])
        oldfile = next(f for f in files if f['file_id'] == oldextent['file_id'])
        calpath = root / 'data/depth-cal.parquet'
        pq.write_table(pq.read_table(root / oldfile['relative_path']), calpath)
        files.append(_file_row(21,'data/depth-cal.parquet','parquet','camera_calibration','parquet_aligned_v1',calpath))
        extents.append({**oldextent,'stream_id':'depth-cal','file_id':21})
    for name, values in [('streams',streams),('files',files),('extents',extents)]:
        pq.write_table(pa.Table.from_pylist(values),root/f'meta/{name}.parquet')
    return payload


@pytest.mark.parametrize('separate,calibration,accepted',[(False,'camera_calibration/pinhole@v1',True),
    (True,'camera_calibration/pinhole@v2',True),(True,'camera_calibration/pinhole@v1',False)])
def test_depth_camera_binding_compatibility(tmp_path,separate,calibration,accepted):
    add_depth(tmp_path,separate=separate,calibration=calibration)
    report=validate_dataset(tmp_path,deep=True)
    assert report.ok == accepted, report.errors
    if accepted: assert report.validation_status=='PASS'


def test_depth_separate_pixel_domain_on_same_camera(tmp_path):
    add_depth(tmp_path,separate=True)
    path=tmp_path/'meta/streams.parquet'
    streams=pq.read_table(path).to_pylist()
    for stream in streams:
        if stream['stream_id'] in {'depth','depth-cal'}:
            stream['camera_frame_id']='camera-0'
    pq.write_table(pa.Table.from_pylist(streams),path)
    report=validate_dataset(tmp_path,deep=True)
    assert report.validation_status=='PASS',report.errors


def test_depth_cross_extent_shape_change_fails(tmp_path):
    path=add_depth(tmp_path)
    table=pq.read_table(path).to_pylist()
    table[1]['depth_m']=[[1.]*16 for _ in range(24)]
    table[1]['valid_mask']=[[1]*16 for _ in range(24)]
    pq.write_table(pa.Table.from_pylist(table,schema=DEPTH_ARROW_SCHEMA),path,row_group_size=1)
    _refresh_file_metadata(tmp_path,20,path)
    report=validate_dataset(tmp_path,deep=True)
    assert not report.ok
    assert any('dimensions change between Extents' in error for error in report.errors)


@pytest.mark.parametrize('kind',['fixed','large'])
def test_depth_registered_arrow_list_variants(tmp_path,kind):
    path=add_depth(tmp_path)
    table=pq.read_table(path)
    for name,leaf in [('depth_m',pa.float32()),('valid_mask',pa.uint8())]:
        dtype=pa.list_(pa.list_(leaf,32),24) if kind=='fixed' else pa.large_list(pa.large_list(leaf))
        index=table.schema.get_field_index(name)
        table=table.set_column(index,name,pa.array(table[name].to_pylist(),type=dtype))
    pq.write_table(table,path,row_group_size=1)
    _refresh_file_metadata(tmp_path,20,path)
    assert len(list(iter_depth_frames(path)))==2
    report=validate_dataset(tmp_path,deep=True)
    assert report.validation_status=='PASS',report.errors


@pytest.mark.parametrize('camera,accepted',[('depth-camera',True),('orphan-camera',False)])
def test_depth_pose_must_have_image_target(tmp_path,camera,accepted):
    import shutil
    add_depth(tmp_path,separate=True)
    def rows(name): return pq.read_table(tmp_path/f'meta/{name}.parquet').to_pylist()
    streams,files,extents=rows('streams'),rows('files'),rows('extents')
    pose=next(s for s in streams if s['modality']=='camera_pose')
    streams.append({**pose,'stream_id':'depth-pose','camera_frame_id':camera})
    oldextent=next(e for e in extents if e['stream_id']==pose['stream_id'])
    oldfile=next(f for f in files if f['file_id']==oldextent['file_id'])
    path=tmp_path/'data/depth-pose.parquet'
    shutil.copyfile(tmp_path/oldfile['relative_path'],path)
    files.append(_file_row(30,'data/depth-pose.parquet','parquet','camera_pose','parquet_aligned_v1',path))
    extents.append({**oldextent,'stream_id':'depth-pose','file_id':30})
    for name,values in [('streams',streams),('files',files),('extents',extents)]:
        pq.write_table(pa.Table.from_pylist(values),tmp_path/f'meta/{name}.parquet')
    report=validate_dataset(tmp_path,deep=True)
    assert report.ok==accepted,report.errors
    if accepted: assert report.validation_status=='PASS'
    else: assert any('lack target RGB/depth' in error for error in report.errors)


@pytest.mark.parametrize('orphan',[False,True])
def test_pinhole_v2_rgb_and_orphan_bindings(tmp_path,orphan):
    _build_dataset(tmp_path)
    path=tmp_path/'meta/streams.parquet'
    streams=pq.read_table(path).to_pylist()
    for stream in streams:
        if stream['modality']=='camera_calibration':
            stream['schema_id']='camera_calibration/pinhole@v2'
            if orphan: stream['camera_frame_id']='orphan-camera'
    pq.write_table(pa.Table.from_pylist(streams),path)
    report=validate_dataset(tmp_path,deep=True)
    assert report.ok== (not orphan),report.errors
    if not orphan: assert report.validation_status=='PASS'


@pytest.mark.parametrize('mode',['no_calibration','wrong_domain','gap','failed_effective','dimension_mismatch'])
def test_depth_calibration_failures(tmp_path,mode):
    add_depth(tmp_path,separate=True)
    path=tmp_path/'meta/streams.parquet'; streams=pq.read_table(path).to_pylist()
    target=next(s for s in streams if s['stream_id']=='depth-cal')
    if mode=='no_calibration': target['sample_count']=0
    if mode=='wrong_domain': target['pixel_domain_id']='wrong'
    if mode in {'gap','failed_effective'}: target['timestamp_origin']='sensor_capture'
    pq.write_table(pa.Table.from_pylist(streams),path)
    cal=tmp_path/'data/depth-cal.parquet'; table=pq.read_table(cal); rows=table.to_pylist()
    if mode=='gap': rows[0]['timestamp_ns']=200_000_000
    if mode=='failed_effective':
        target['sample_count']=2
        pq.write_table(pa.Table.from_pylist(streams),path)
        rows.append({**rows[0],'timestamp_ns':500_000_000,'status':'fail','fail_reason':'source_invalid',
                     'fx':None,'fy':None,'cx':None,'cy':None})
        ep=tmp_path/'meta/extents.parquet'; es=pq.read_table(ep).to_pylist()
        next(e for e in es if e['stream_id']=='depth-cal')['logical_sample_count']=2
        pq.write_table(pa.Table.from_pylist(es),ep)
    if mode=='dimension_mismatch': rows[0]['image_width']=33
    pq.write_table(pa.Table.from_pylist(rows,schema=table.schema),cal)
    _refresh_file_metadata(tmp_path,21,cal)
    report=validate_dataset(tmp_path,deep=True)
    assert not report.ok
    assert any('calibration' in e for e in report.errors),report.errors


def test_depth_cross_extent_regression(tmp_path):
    payload=add_depth(tmp_path)
    table=pq.read_table(payload)
    table=table.set_column(0,'timestamp_ns',pa.array([2,1],type=pa.int64()))
    pq.write_table(table,payload,row_group_size=1); _refresh_file_metadata(tmp_path,20,payload)
    report=validate_dataset(tmp_path,deep=True)
    assert any('not monotonic' in e for e in report.errors)
