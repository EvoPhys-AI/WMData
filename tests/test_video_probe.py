"""Explicit video observations retain the ordinary Core video checks."""
import pytest

import test_validator as fixture
import wmdata_standard.validator as validator


@pytest.fixture
def probe_dataset(tmp_path, monkeypatch):
    observations = {
        "streams": [{"codec_name": "h264", "width": 32, "height": 24,
                     "pix_fmt": "yuv420p", "time_base": "1/4"}],
        "frames": [{"pts": index, "key_frame": 1} for index in range(4)],
    }

    def make_video(path):
        path.write_bytes(b"explicit-probe-fixture")
        return {"video_codec": "h264", "video_width": 32, "video_height": 24,
                "video_pixel_format": "yuv420p", "video_time_base_num": 1,
                "video_time_base_den": 4, "video_gop_size": 1,
                "video_pts_start": 0, "video_frame_pts": list(range(4))}

    monkeypatch.setattr(fixture, "_make_test_video", make_video)
    root = tmp_path / "dataset"
    fixture._build_dataset(root)
    return root, observations


def test_custom_probe_never_resolves_or_runs_ffprobe(probe_dataset, monkeypatch):
    root, observations = probe_dataset
    seen = []

    def forbidden(*args, **kwargs):
        pytest.fail("custom video probe must not use ffprobe")

    def probe(path):
        seen.append(path)
        return observations

    monkeypatch.setattr(validator.shutil, "which", forbidden)
    monkeypatch.setattr(validator.subprocess, "run", forbidden)
    report = validator.validate_dataset(root, deep=True, video_probe=probe)
    assert report.ok, report.errors
    assert seen == [root / "data/rgb/video.mp4"]


@pytest.mark.parametrize(("field", "value"), [
    ("codec_name", "hevc"), ("width", 64), ("height", 48),
    ("pix_fmt", "yuv444p"), ("time_base", "1/8"),
])
def test_custom_probe_metadata_is_still_checked(probe_dataset, field, value):
    root, observations = probe_dataset
    observations["streams"][0][field] = value
    report = validator.validate_dataset(root, deep=True, video_probe=lambda path: observations)
    assert not report.ok
    assert any(field in error and "does not match" in error for error in report.errors)


@pytest.mark.parametrize(("frames", "message"), [
    ([{"pts": 1, "key_frame": 1}], "does not locate a decoded frame"),
    ([{"pts": i, "key_frame": 0} for i in range(4)], "random-access keyframe"),
    ([{"pts": i, "key_frame": 1} for i in (0, 1, 1, 2, 3)], "exactly one decoded frame"),
    ([{"pts": i, "key_frame": 1} for i in (0, 1, 2)], "exactly one decoded frame"),
])
def test_custom_probe_pts_and_keyframes_are_still_checked(probe_dataset, frames, message):
    root, observations = probe_dataset
    observations["frames"] = frames
    report = validator.validate_dataset(root, deep=True, video_probe=lambda path: observations)
    assert not report.ok
    assert any(message in error for error in report.errors)


@pytest.mark.parametrize("observations", [{}, {"streams": [], "frames": []},
                                         {"streams": [{}], "frames": None}])
def test_custom_probe_missing_fields_are_rejected(probe_dataset, observations):
    root, _ = probe_dataset
    report = validator.validate_dataset(root, deep=True, video_probe=lambda path: observations)
    assert not report.ok
    assert any("exactly one decodable video stream" in error for error in report.errors)


@pytest.mark.parametrize("error", [ValueError("invalid video"), OSError("unreadable video")])
def test_custom_probe_failure_is_a_validation_failure(probe_dataset, error):
    root, _ = probe_dataset

    def probe(path):
        raise error

    report = validator.validate_dataset(root, deep=True, video_probe=probe)
    assert not report.ok
    assert any("video probe failed" in item and str(error) in item for item in report.errors)


def test_none_keeps_ffprobe_requirement_and_shallow_does_not_probe(probe_dataset, monkeypatch):
    root, _ = probe_dataset
    monkeypatch.setattr(validator.shutil, "which", lambda name: None)
    report = validator.validate_dataset(root, deep=True, video_probe=None)
    assert not report.ok
    assert any("requires ffprobe" in error for error in report.errors)

    def forbidden(path):
        pytest.fail("shallow validation must not probe videos")

    assert validator.validate_dataset(root, video_probe=forbidden).ok
