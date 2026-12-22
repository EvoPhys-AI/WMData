"""H2O source-specific depth conversion tests."""
import numpy as np
import pyarrow.parquet as pq
import pytest
from PIL import Image
from wmdata_h2o import adapter
from wmdata_standard.depth import iter_depth_frames


def test_h2o_publication_rejects_unvalidated_streams(tmp_path,monkeypatch):
    from wmdata_standard import validator
    report=validator.ValidationReport(str(tmp_path),'core+storage+object',
        warnings=['future schema: conformance_unvalidated'])
    assert report.ok and report.validation_status=='PASS_WITH_UNVALIDATED_STREAMS'
    monkeypatch.setattr(validator,'validate_dataset',lambda *args,**kwargs:report)
    with pytest.raises(ValueError,match='PASS_WITH_UNVALIDATED_STREAMS'):
        adapter.optional_validate(tmp_path)


@pytest.mark.parametrize("depth_storage", ["parquet", "uint16-mm"])
def test_small_complete_recording_deep_publication(tmp_path, monkeypatch, depth_storage):
    import shutil
    from types import SimpleNamespace
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        pytest.skip('FFmpeg/FFprobe required for real integration')
    source = tmp_path/'source'
    for cam in adapter.CAMERAS:
        base = source/cam
        for folder in ['rgb','depth','cam_pose','hand_pose','hand_pose_mano']:
            (base/folder).mkdir(parents=True)
        (base/'cam_intrinsics.txt').write_text('30 30 16 12 32 24')
        for i in range(10):
            name=f'{i:06d}'
            Image.fromarray(np.full((24,32,3),i,dtype=np.uint8)).save(base/'rgb'/f'{name}.png')
            Image.fromarray(np.full((24,32),i*100,dtype=np.uint16)).save(base/'depth'/f'{name}.png')
            np.savetxt(base/'cam_pose'/f'{name}.txt',np.eye(4))
            (base/'hand_pose'/f'{name}.txt').write_text(' '.join(map(str,([1]+[0,0,1]*21)*2)))
            (base/'hand_pose_mano'/f'{name}.txt').write_text(' '.join(map(str,([1]+[0,0,1]+[0]*58)*2)))
    args=SimpleNamespace(cam0_static_tolerance=1e-8,encode_workers=1,
        ffmpeg=shutil.which('ffmpeg'),ffprobe=shutil.which('ffprobe'),
        dataset_id='h2o-test',dataset_version='depth-v2',standard_root=None,depth_storage=depth_storage)
    # Explicit tool paths must work even when neither tool is on PATH.
    monkeypatch.setenv('PATH', '')
    output=tmp_path/'dataset'
    receipt=adapter.build_fragment(dict(frame_count=10,source_recording_id='subject1/h1/0',
        trajectory_id='recording',archive_parts=['test.tar.gz.partaa']),source,output,args)
    from wmdata_standard.validator import validate_dataset
    report=validate_dataset(output,deep=True,ffprobe_executable=args.ffprobe)
    assert report.validation_status=='PASS',report.errors
    streams=pq.read_table(output/'meta/streams.parquet').to_pylist()
    assert sum(s['modality']=='depth' for s in streams)==5
    assert len(streams)==24
    assert receipt['depth']['deletion_ready'] is False
    import json
    assert json.loads((output/'dataset.json').read_text())['storage_profile']==adapter.depth_profile(args)
    files=pq.read_table(output/'meta/files.parquet').to_pylist()
    depth_files=[f for f in files if f['content_type']=='depth_image']
    assert len(depth_files)==5
    assert all(f['format_version']==adapter.depth_format(args) for f in depth_files)
    assert receipt['depth']['storage_profile']==adapter.depth_profile(args)
    assert receipt['depth']['compression_level']==(9 if depth_storage=='uint16-mm' else 3)
    from wmdata_reader import DatasetReader
    with DatasetReader(output) as reader:
        for camera in adapter.CAMERAS:
            table=reader.read_rows('depth-'+camera)
            assert 'depth_mm' not in table.column_names
            for i,row in enumerate(table.to_pylist()):
                np.testing.assert_array_equal(row['depth_m'],np.full((24,32),i*100,dtype=np.float32)/np.float32(1000))
                np.testing.assert_array_equal(row['valid_mask'],np.full((24,32),int(i!=0)))
                assert row['timestamp_ns']==adapter.cfr_timestamp(i)
                assert row['status']=='valid' and row['fail_reason'] is None


def test_depth_streaming_native_precision_and_groups(tmp_path):
    paths=[]
    native=np.array([[0,1,500],[3860,10687,65535]],dtype=np.uint16)
    for i in range(10):
        p=tmp_path/f'{i:06d}.png'; Image.fromarray(native).save(p);paths.append(p)
    output=tmp_path/'depth.parquet'
    assert adapter.write_depth(paths,output,3,2)==[8,2]
    assert pq.ParquetFile(output).num_row_groups==2
    for i,frame in enumerate(iter_depth_frames(output)):
        values=np.asarray(frame.depth_m.as_py())
        np.testing.assert_array_equal(np.rint(values*1000).astype(np.uint16),native)
        np.testing.assert_array_equal(frame.valid_mask.as_py(),native!=0)
        assert frame.timestamp_ns==adapter.cfr_timestamp(i)


@pytest.mark.parametrize('compression_level',[3,9])
def test_all_uint16_codes_roundtrip_through_production_writer(tmp_path,compression_level):
    native=np.arange(65536,dtype=np.uint16).reshape(256,256)
    source=tmp_path/'000000.png'
    Image.fromarray(native).save(source)
    output=tmp_path/'depth.parquet'
    adapter.write_depth([source],output,256,256,compression_level=compression_level)
    frame=next(iter_depth_frames(output))
    values=np.asarray(frame.depth_m.as_py(),dtype=np.float64)
    np.testing.assert_array_equal(np.rint(values*1000).astype(np.uint16),native)
    np.testing.assert_array_equal(frame.valid_mask.as_py(),native!=0)


def test_depth_compression_option_and_invalid_level(tmp_path):
    args=adapter.build_parser().parse_args(['--output-root',str(tmp_path),'--depth-zstd-level','9'])
    assert args.depth_zstd_level==9
    for level in (0,23):
        with pytest.raises(ValueError,match='compression level'):
            adapter.write_depth([tmp_path/'missing.png'],tmp_path/'never-created.parquet',1,1,
                                compression_level=level)
    assert not (tmp_path/'never-created.parquet').exists()


@pytest.mark.parametrize('dimensions',['32.5 24','32 0','-32 24'])
def test_source_intrinsics_dimensions_not_truncated(tmp_path,dimensions):
    path=tmp_path/'cam_intrinsics.txt'
    path.write_text('30 30 16 12 '+dimensions)
    with pytest.raises(ValueError,match='positive integers'):
        adapter.read_intrinsics(path)


@pytest.mark.parametrize('depth_ids',[[0],[0,1,2],[0,2]])
def test_archive_inventory_rejects_depth_coverage(tmp_path,depth_ids):
    import tarfile
    import io
    path=tmp_path/'subject1_v1_1.tar.gz.partaa'
    with tarfile.open(path,'w:gz') as archive:
        def add(name):
            member=tarfile.TarInfo('subject1/h1/0/'+name)
            member.size=1
            archive.addfile(member,io.BytesIO(b'0'))
        for camera in adapter.CAMERAS:
            add(f'{camera}/cam_intrinsics.txt')
            for field in ['rgb','cam_pose','depth']:
                ids=depth_ids if camera=='cam2' and field=='depth' else [0,1]
                for frame in ids:
                    add(f'{camera}/{field}/{frame:06d}.'+('txt' if field=='cam_pose' else 'png'))
        for field in ['hand_pose','hand_pose_mano']:
            for frame in [0,1]: add(f'cam0/{field}/{frame:06d}.txt')
    rows=adapter.scan_subject_inventory(tmp_path,'subject1')
    assert len(rows)==1 and not rows[0]['eligible']
    assert rows[0]['issues']==['cam2_depth_coverage_mismatch']


@pytest.mark.parametrize('mode',['missing','extra','dtype','dimensions'])
def test_depth_bad_source_is_not_silently_skipped(tmp_path,mode):
    p=tmp_path/'000000.png'
    Image.fromarray(np.ones((2,3),dtype=np.uint8 if mode=='dtype' else np.uint16)).save(p)
    if mode=='missing':
        with pytest.raises(FileNotFoundError): adapter.source_frame_paths(tmp_path,'.png',2)
    elif mode=='extra':
        Image.fromarray(np.ones((2,3),dtype=np.uint16)).save(tmp_path/'000001.png')
        with pytest.raises(ValueError): adapter.source_frame_paths(tmp_path,'.png',1)
    else:
        with pytest.raises(ValueError): adapter.write_depth([p],tmp_path/'out.parquet',4 if mode=='dimensions' else 3,2)


def test_depth_storage_dynamic_defaults_and_resume(tmp_path):
    import json
    parser=adapter.build_parser()
    legacy=parser.parse_args(['--output-root',str(tmp_path)])
    compact=parser.parse_args(['--output-root',str(tmp_path),'--depth-storage','uint16-mm'])
    assert adapter.depth_compression_level(legacy)==3
    assert adapter.depth_compression_level(compact)==9
    assert adapter.depth_profile(compact)=='wmdata_depth_u16_mm_v1'
    explicit=parser.parse_args(['--output-root',str(tmp_path),'--depth-storage','uint16-mm','--depth-zstd-level','6'])
    assert adapter.depth_compression_level(explicit)==6
    final=tmp_path/'trajectories'/'one';final.mkdir(parents=True)
    (final/'dataset.json').write_text(json.dumps({'storage_profile':'wmdata_base_storage_v1'}))
    entry=dict(trajectory_id='one',eligible=True)
    with pytest.raises(ValueError,match='new output root/version'):
        adapter.pre_disposition(entry,compact)
    assert not (tmp_path/'markers').exists()
    assert adapter.pre_disposition(entry,legacy)=='skipped_complete'


def test_compact_uint16_writer_exact_codes_and_bss(tmp_path):
    from wmdata_standard.depth import DEPTH_U16_FORMAT
    native=np.arange(65536,dtype=np.uint16).reshape(256,256)
    source=tmp_path/'000000.png';Image.fromarray(native).save(source)
    output=tmp_path/'depth.parquet'
    adapter.write_depth([source],output,256,256,depth_storage='uint16-mm')
    physical=pq.read_table(output)
    np.testing.assert_array_equal(physical['depth_mm'][0].as_py(),native)
    frame=next(iter_depth_frames(output,format_version=DEPTH_U16_FORMAT))
    np.testing.assert_array_equal(frame.depth_m.as_py(),native.astype(np.float32)/np.float32(1000))
    column=pq.ParquetFile(output).metadata.row_group(0).column(1)
    assert column.path_in_schema=='depth_mm.list.element.list.element'
    assert 'BYTE_STREAM_SPLIT' in column.encodings
