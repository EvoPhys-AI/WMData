"""Behavioral checks for selection, exact preprocessing and temporal semantics."""
import av
import numpy as np
import pytest

from wmdata_checks.vision import evaluate_vision, FIELDS
from wmdata_checks.vision import image_pose_conflict, joint_static
from vision import support as rgb_baseline
from vision import support as v1
from wmdata_checks.vision import pose_static
v1.pose_edges=pose_static.edges


class Reader:
    def __init__(self, images, timestamps=None, origin='sensor_capture'):
        self.images = images
        self.times = timestamps if timestamps is not None else [i*100_000_000 for i in range(len(images))]
        self.streams = [dict(schema_id='rgb/frames@v1', stream_id='rgb', sample_count=len(self.times), timestamp_origin=origin, trajectory_index=0, camera_frame_id='cam', pixel_domain_id='pixel')]
        self.decode_count = 0

    def rgb_metadata(self, sid):
        return [dict(timestamp_ns=t) for t in self.times]

    def iter_video_frames(self, sid):
        self.decode_count += 1
        for i, image in enumerate(self.images):
            yield i, av.VideoFrame.from_ndarray(image, format='rgb24')


def constant(value):
    return np.full((120, 160, 3), value, dtype=np.uint8)


def by_id(results):
    return {result.operator_id: result for result in results}


def test_gap_and_pose_do_not_decode(monkeypatch):
    reader = Reader([constant(100)]*4, [0, 100_000_000, 200_000_000, 600_000_000])
    monkeypatch.setattr(reader, 'iter_video_frames', lambda *_: pytest.fail('must not decode'))
    results, _ = evaluate_vision(reader, ['capture_gap', 'pose_static'], {})
    assert by_id(results)['capture_gap'].rows == [dict(timestamp_ns=t, capture_gap_candidate=v) for t,v in zip(reader.times, ['unknown','false','false','true'])]
    assert all(row['pose_static_candidate']=='unknown' for row in by_id(results)['pose_static'].rows)


def test_exposure_only_never_runs_rgb_or_pose(monkeypatch):
    reader = Reader([constant(255), constant(240)])
    monkeypatch.setattr(rgb_baseline.cpu, '_screen_frame', lambda *_a, **_k: pytest.fail('unselected RGB check'))
    monkeypatch.setattr(pose_static, 'edges', lambda *_a, **_k: pytest.fail('unselected pose check'))
    results, _ = evaluate_vision(reader, ['overexposure'], {})
    assert [row['overexposure_candidate'] for row in results[0].rows] == ['true', 'false']
    assert reader.decode_count == 1


def test_one_decode_and_exact_single_label_rows():
    reader = Reader([constant(0), constant(255), constant(100)])
    ids = ['rgb_near_black', 'rgb_near_white', 'rgb_stripe', 'overexposure', 'image_static']
    results, _ = evaluate_vision(reader, ids, {})
    assert reader.decode_count == 1
    for result in results:
        assert result.target is reader.streams[0]
        assert [row['timestamp_ns'] for row in result.rows] == reader.times
        assert all(set(row)=={'timestamp_ns', FIELDS[result.operator_id]} for row in result.rows)


@pytest.mark.parametrize('pixel_format', ['rgb24', 'yuv420p'])
def test_pixel_decisions_match_legacy_with_original_av_preprocessing(pixel_format):
    rng = np.random.default_rng(9)
    images = [constant(0), constant(255), rng.integers(0,256,(120,160,3),dtype=np.uint8)]
    images += [np.repeat(np.repeat((((np.arange(120)//2)%2)*255).astype(np.uint8)[:,None,None],160,axis=1),3,axis=2)]
    frames = [av.VideoFrame.from_ndarray(image,format='rgb24').reformat(format=pixel_format) for image in images]
    reader = Reader(images)
    reader.iter_video_frames = lambda _: iter(enumerate(frames))
    ids = ['rgb_near_black', 'rgb_near_white', 'rgb_stripe', 'overexposure']
    results, _ = evaluate_vision(reader, ids, {})
    expected = [v1.image_checks(frame, v1.parameters({}))[0] for frame in frames]
    for result in results:
        field = FIELDS[result.operator_id]
        assert [row[field] for row in result.rows] == [row[field] for row in expected]


def test_near_black_skips_stripe_and_preserves_baseline_extremes(monkeypatch):
    frame = av.VideoFrame.from_ndarray(constant(0), format='rgb24')
    expected = rgb_baseline.classify_video_frame(frame)
    monkeypatch.setattr(rgb_baseline.cpu, '_stripe_axis_metrics', lambda *_a,**_k: pytest.fail('stripe not selected'))
    monkeypatch.setattr(rgb_baseline.cpu, '_scanline_axis_score', lambda *_a,**_k: pytest.fail('stripe not selected'))
    result = rgb_baseline.classify_video_frame(frame, include_stripe=False)
    assert result.near_black_exception == expected.near_black_exception
    assert result.near_white_exception == expected.near_white_exception
    evaluate_vision(Reader([constant(0)]), ['rgb_near_black'], {})


def test_temporal_composite_gates_edges_before_duration(monkeypatch):
    reader = Reader([constant(100)]*9)
    poses = [None]+[True]*4+[False]*4
    monkeypatch.setattr(pose_static, 'edges', lambda *_a,**_k: (poses.copy(), [None]*9, 'pose', 'test'))
    results,_ = evaluate_vision(reader, ['image_static','pose_static','joint_static','image_pose_conflict'], {'static_min_ms':500})
    result = by_id(results)
    assert all(row['image_static_candidate']=='true' for row in result['image_static'].rows)
    assert all(row['joint_static_candidate']!='true' for row in result['joint_static'].rows)
    assert all(row['image_static_pose_moving_candidate']!='true' for row in result['image_pose_conflict'].rows)
    assert result['joint_static'].support_ids == ['pose']
    assert joint_static.edges([None,True,False], [True,True,True]) == [None,True,False]
    assert image_pose_conflict.edges([None,True,False], [True,True,True]) == [None,False,True]


def test_untrusted_capture_clock_and_single_frame_are_unknown():
    results,_ = evaluate_vision(Reader([constant(100)],origin='derived'), ['capture_gap','image_static'], {})
    assert all(list(result.rows[0].values())[1]=='unknown' for result in results)


@pytest.mark.parametrize('config', [{'quality_streams':{}}, {'stripe_true_score':.9}, {'clip_global_fraction':float('nan')}, {'stream_ids':['missing']}, {'pose_streams':{}}])
def test_irrelevant_unknown_or_invalid_config_rejected(config):
    with pytest.raises(ValueError):
        evaluate_vision(Reader([constant(100)]), ['overexposure'], config)


def test_partial_decoder_never_returns_partial_results():
    reader = Reader([constant(100)], [0,100_000_000])
    with pytest.raises(ValueError, match='every registered frame'):
        evaluate_vision(reader, ['overexposure'], {})


def test_pose_result_does_not_depend_on_other_selected_checks(monkeypatch):
    images = [constant(100)]*3 + [np.full((240,240,3),100,dtype=np.uint8)]*4
    reader = Reader(images)
    monkeypatch.setattr(pose_static, 'edges', lambda *_a,**_k: ([None]+[True]*6, [None]*7, 'pose', 'test'))
    alone,_ = evaluate_vision(reader, ['pose_static'], {})
    together,_ = evaluate_vision(reader, ['pose_static','image_static'], {})
    assert alone[0].rows == by_id(together)['pose_static'].rows
