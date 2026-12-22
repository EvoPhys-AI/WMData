from types import SimpleNamespace

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from wmdata_hand_review import overlay
from wmdata_hand_review.io import find_camera_bundle


@pytest.fixture
def saved_video_case(tmp_path, monkeypatch):
    candidate = tmp_path / "new-hands"
    camera = tmp_path / "saved-f480"
    candidate.mkdir()
    camera.mkdir()
    streams = [
        {"stream_id": "raw-left", "schema_id": "rgb/frames@v1", "camera_frame_id": "camera-left", "pixel_domain_id": "ds"},
        {"stream_id": "saved-left", "schema_id": "rgb/frames@v1", "camera_frame_id": "camera-left", "pixel_domain_id": "f480"},
        {"stream_id": "pose", "schema_id": "camera_pose/pose9@v1", "camera_frame_id": "camera-left"},
        {"stream_id": "ds-cal", "schema_id": "camera_calibration/double_sphere@v1", "camera_frame_id": "camera-left", "pixel_domain_id": "ds"},
        {"stream_id": "f480-cal", "schema_id": "camera_calibration/pinhole@v1", "camera_frame_id": "camera-left", "pixel_domain_id": "f480"},
    ]
    for stream in streams:
        stream["trajectory_index"] = 0
    timestamps = [0, 33_333_333]
    rows = [{"trajectory_index": 0, "trajectory_id": "recording-0", "side": "left", "frame_index": i, "timestamp_ns": t,
             "candidate_positions_ref": [[2., 2., 5.]] * 21} for i,t in enumerate(timestamps)]
    comparison = tmp_path / "comparison.parquet"
    pq.write_table(pa.Table.from_pylist(rows), comparison)
    samples = tmp_path / "samples.json"
    samples.write_text('[{"sample_id":"clip","trajectory_index":0,"start_timestamp_ns":0,"end_timestamp_ns":33333333}]')

    def component(stream_id, _content):
        if stream_id == "pose":
            return pa.Table.from_pylist([{"timestamp_ns":t,"status":"valid","pose9":[1.,2.,3.,1.,0.,0.,0.,1.,0.]} for t in timestamps])
        assert stream_id == "f480-cal"
        return pa.Table.from_pylist([{"timestamp_ns":0,"status":"valid","image_width":1920,"image_height":1200,"fx":480.,"fy":480.,"cx":960.,"cy":600.}])

    def frames(stream_id, wanted):
        assert stream_id == "saved-left" and wanted == {0,1}
        for index in sorted(wanted):
            yield index, av.VideoFrame.from_ndarray(np.full((1200,1920,3),70,np.uint8),format="bgr24")

    reader = SimpleNamespace(root=camera, streams=streams, trajectories=[{"trajectory_index":0,"trajectory_id":"recording-0"}],
                             trajectory_streams=lambda _: streams, component=component, iter_video_frames=frames,
                             rgb_metadata=lambda _: [{"frame_index":i,"timestamp_ns":t} for i,t in enumerate(timestamps)])
    def get_reader(path):
        assert path == camera
        return reader
    monkeypatch.setattr(overlay, "PackageReader", get_reader)
    return candidate, camera, comparison, samples, reader


def test_saved_rgb_selects_its_own_pixel_domain_calibration(saved_video_case):
    reader = saved_video_case[-1]
    with pytest.raises(ValueError, match="expected one RGB"):
        find_camera_bundle(reader, 0)
    rgb, pose, calibration = find_camera_bundle(reader, 0, rgb_stream_id="saved-left")
    assert (rgb["stream_id"],pose["stream_id"],calibration["stream_id"]) == ("saved-left","pose","f480-cal")
    with pytest.raises(ValueError, match="expected one RGB"):
        find_camera_bundle(reader, 0, rgb_stream_id="missing-left")


def test_independent_saved_video_uses_f480_projection_and_reference_pose(saved_video_case, tmp_path, monkeypatch):
    candidate, camera, comparison, samples, _ = saved_video_case
    projected = []
    def draw(image, **kwargs):
        assert np.all(image == 70)
        calibration = kwargs["calibration"]
        assert calibration.model == "pinhole" and calibration.parameters["fx"] == 480
        row = kwargs["rows_by_side_time"]["left"][kwargs["timestamp_ns"]]
        pixels, depth = overlay._project_hand(row,"candidate_positions_ref",kwargs["pose_matrix"],calibration,0.5,0.5)
        np.testing.assert_allclose(pixels, np.tile([600.,300.],(21,1)))
        np.testing.assert_allclose(depth, 2)
        projected.append(kwargs["timestamp_ns"])
        return image
    monkeypatch.setattr(overlay,"_render_frame",draw)
    manifest = overlay.render_overlays(candidate_root=candidate,overlay_root=camera,rgb_stream_ids=["saved-left"],
                                       comparison_path=comparison,samples_path=samples,output_root=tmp_path/"report")
    assert projected == [0,33_333_333]
    assert manifest["camera_root"] == str(camera)
    assert manifest["clips"][0]["pixel_domain_id"] == "f480"
    assert manifest["clips"][0]["calibration_schema_id"] == "camera_calibration/pinhole@v1"
    video=(tmp_path/"report/overlays/clip.mp4").read_bytes()
    assert video.index(b"moov") < video.index(b"mdat")


@pytest.mark.parametrize("mismatch", ["identity", "timestamp"])
def test_saved_video_must_match_comparison_recording_and_timeline(saved_video_case, tmp_path, mismatch):
    candidate, camera, comparison, samples, reader = saved_video_case
    if mismatch == "identity":
        reader.trajectories[0]["trajectory_id"] = "another-recording"
    else:
        reader.rgb_metadata = lambda _: [{"frame_index":0,"timestamp_ns":0},{"frame_index":1,"timestamp_ns":33_333_334}]
    with pytest.raises(ValueError, match="identity differs|timestamps do not exactly match"):
        overlay.render_overlays(candidate_root=candidate,overlay_root=camera,rgb_stream_ids=["saved-left"],
                                comparison_path=comparison,samples_path=samples,output_root=tmp_path/"report")
