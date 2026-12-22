"""Physical PTS locators and optional Core metadata on real, trainable videos."""
import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
import pytest
torch = pytest.importorskip("torch")

from wmdata_standard import validate_dataset
from wmtrain.execution.parallel_frames import ParallelFrames
from wmtrain.model.preprocess import encode_wmdata
from wmtrain.model.preprocess import wmdata_reader
from wmtrain.prepare import prepare_run
from wmtrain.views import build_view


OPTIONS = {'max_model_frames': None, 'max_pose_gap_ms': None,
           'max_hand_distance_ms': 100., 'missing_hand_policy': 'allow'}


def video_source(tmp_path, start=25, step=1):
    repo = Path(__file__).resolve().parents[4]
    spec = importlib.util.spec_from_file_location('adapter_video_core_fixture', repo / 'tests/test_validator.py')
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    source = tmp_path / 'source'
    core._build_dataset(source)
    video = source / 'data/rgb/video.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=32x24:rate=30',
        '-frames:v', '90', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-g', '1',
        '-keyint_min', '1', '-sc_threshold', '0', '-y', str(video)], check=True)
    probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_streams', '-show_frames', '-show_entries', 'stream=time_base:frame=pts',
        '-of', 'json', str(video)], text=True))
    pts = [int(frame['pts']) for frame in probe['frames']]
    selected = np.arange(start, 90, step)
    times = np.rint(selected * 1e9 / 30).astype(np.int64)
    path = source / 'meta/extents.parquet'
    rows = pq.read_table(path).to_pylist()
    rows[0].update(logical_sample_count=len(selected), video_pts_start=pts[start],
        video_frame_pts=[pts[i] for i in selected], video_timestamp_ns=times.tolist())
    pq.write_table(pa.Table.from_pylist(rows), path)
    path = source / 'meta/streams.parquet'
    rows = pq.read_table(path).to_pylist()
    rows[0]['sample_count'] = len(selected)
    pq.write_table(pa.Table.from_pylist(rows), path)
    for file_id, relative in ((2, 'data/camera_pose/pose.parquet'), (3, 'data/hand/landmarks.parquet')):
        path = source / relative
        table = pq.read_table(path)
        table = table.set_column(table.schema.get_field_index('timestamp_ns'), 'timestamp_ns',
            pa.array([0, 1_000_000_000, 2_000_000_000, 3_000_000_000], type=pa.int64()))
        pq.write_table(table, path)
        core._refresh_file_metadata(source, file_id, path)
    path = source / 'meta/files.parquet'
    rows = pq.read_table(path).to_pylist()
    numerator, denominator = map(int, probe['streams'][0]['time_base'].split('/'))
    rows[0].update(video_time_base_num=numerator, video_time_base_den=denominator)
    pq.write_table(pa.Table.from_pylist(rows), path)
    core._refresh_file_metadata(source, 1, video)
    path = source / 'meta/trajectories.parquet'
    rows = pq.read_table(path).to_pylist()
    rows[0]['source_recording_id'] = 'recording'
    pq.write_table(pa.Table.from_pylist(rows), path)
    report = validate_dataset(source, deep=True)
    assert report.ok, report.errors
    job = {'id': 'recording', 'package_root': str(source),
           'rgb_stream_ids': ['rgb-0'], 'hand_stream_ids': []}
    return source, job, dict(zip(times.tolist(), selected.tolist()))


@pytest.mark.parametrize('start,step', [(25, 1), (1, 2)], ids=['offset', 'skipped-frames'])
@pytest.mark.parametrize('execution', ['baseline', 'parallel'])
def test_preparation_and_both_frame_readers_follow_extent_pts(tmp_path, start, step, execution):
    source, job, physical_by_time = video_source(tmp_path, start, step)
    index = prepare_run([job], tmp_path / 'prepared', OPTIONS)
    plan = index['sequences'][0]
    with np.load(plan['timeline_path']) as archive:
        arrays = dict(archive)
    expected = [physical_by_time[int(t)] for t in arrays['source_timestamps_ns']]
    assert arrays['source_frame_indices'].tolist() == expected
    reader = encode_wmdata.SequentialVideoReader(source / 'data/rgb/video.mp4')
    try:
        image = Image.fromarray(reader.get(expected[0])).convert('RGB')
    finally:
        reader.close()
    expected_pixels = encode_wmdata.image_tensor(encode_wmdata.apply_letterbox(image, plan['spatial_transform']))
    frames = (encode_wmdata.prepared_frames if execution == 'baseline'
              else ParallelFrames(encode_wmdata, 2).frames)(plan, arrays, plan['model_frame_count'], 2)
    try:
        assert torch.equal(next(frames)[1], expected_pixels)
    finally:
        frames.close()


def test_sequential_reader_preserves_variable_rate_frames(tmp_path):
    video = tmp_path / 'variable-rate.mkv'
    frames = np.stack([np.full((12, 16, 3), i * 30, dtype=np.uint8) for i in range(8)])
    subprocess.run([
        'ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pixel_format', 'rgb24',
        '-video_size', '16x12', '-framerate', '25', '-i', 'pipe:0',
        '-vf', 'settb=1/1000,setpts=N+497*floor(N/3)', '-fps_mode', 'passthrough',
        '-enc_time_base', '1:1000', '-c:v', 'ffv1', '-pix_fmt', 'bgr0', str(video),
    ], input=frames.tobytes(), check=True)
    assert wmdata_reader.decoded_video_pts(str(video)) == [0, 1, 2, 500, 501, 502, 1000, 1001]

    reader = encode_wmdata.SequentialVideoReader(video)
    try:
        for index, frame in enumerate(frames):
            np.testing.assert_array_equal(reader.get(index), frame)
        with pytest.raises(IndexError):
            reader.get(len(frames))
    finally:
        reader.close()


@pytest.mark.parametrize('presence', ['missing', 'null'])
def test_preparation_accepts_optional_source_recording_id(tmp_path, presence):
    source, job, _ = video_source(tmp_path)
    path = source / 'meta/trajectories.parquet'
    table = pq.read_table(path)
    if presence == 'missing':
        table = table.drop(['source_recording_id'])
    else:
        table = table.set_column(table.schema.get_field_index('source_recording_id'),
                                 'source_recording_id', pa.array([None], type=pa.string()))
    pq.write_table(table, path)
    assert validate_dataset(source, deep=True).ok
    index = prepare_run([job], tmp_path / 'prepared', OPTIONS)
    assert len(index['sequences']) == 1
    assert index['sequences'][0]['model_frame_count'] == 65
    assert index['sequences'][0]['source_recording_id'] is None


@pytest.mark.parametrize('layout', ['missing-pts', 'reverse-order'])
def test_preparation_rejects_unresolvable_video_locators(tmp_path, layout):
    source, job, _ = video_source(tmp_path)
    path = source / 'meta/extents.parquet'
    rows = pq.read_table(path).to_pylist()
    points = rows[0]['video_frame_pts']
    if layout == 'missing-pts':
        points[0] = 99999999
    else:
        points[0], points[1] = points[1], points[0]
    rows[0]['video_pts_start'] = points[0]
    pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises(ValueError, match='PTS|physical frame order'):
        prepare_run([job], tmp_path / 'prepared', OPTIONS)


def test_shared_video_is_probed_once_and_quality_views_need_no_rgb(tmp_path, monkeypatch):
    source, job, _ = video_source(tmp_path)
    for table in ('streams', 'extents'):
        path = source / 'meta' / (table + '.parquet')
        rows = pq.read_table(path).to_pylist()
        rows.append({**rows[0], 'stream_id': 'rgb-shared'})
        pq.write_table(pa.Table.from_pylist(rows), path)
    job['rgb_stream_ids'].append('rgb-shared')
    assert validate_dataset(source, deep=True).ok
    original, calls = wmdata_reader.decoded_video_pts, []

    def probe(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(wmdata_reader, 'decoded_video_pts', probe)
    index = prepare_run([job], tmp_path / 'prepared', OPTIONS)
    assert len(index['sequences']) == 2
    assert calls == [str(source / 'data/rgb/video.mp4')]
    assert not (Path(index['packages'][0]['quality_root']) / 'data/rgb/video.mp4').exists()
    policy = {'version': 'all-c', 'bindings': {}, 'rules': [], 'hard': [], 'soft': [],
              'context_required': [], 'target_required': [], 'unknown_target': 'withhold'}
    view = build_view(index, policy, tmp_path / 'unused-cache', tmp_path / 'view',
                      {'mode': 'natural', 'context_frames': 4, 'history_span_ns': 10**10, 'selection': 'recent'})
    assert len(view['reports']) == 2
    assert calls == [str(source / 'data/rgb/video.mp4')]
