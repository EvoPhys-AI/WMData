from __future__ import annotations

import pytest
from wmdata_hand_review.io import (
    DEFAULT_CANDIDATE_METHOD,
    LANDMARK_SCHEMA,
    PackageReader,
    discover_stream_pairs,
)


@pytest.fixture
def multi_source_reader() -> PackageReader:
    reader = object.__new__(PackageReader)
    reader.trajectories = [
        {"trajectory_index": index, "trajectory_id": f"trajectory-{index}"}
        for index in range(2)
    ]
    reader.provenance_by_id = {
        "original": {"method_id": "original-method", "origin": "exact_conversion"},
        "candidate": {"method_id": DEFAULT_CANDIDATE_METHOD, "origin": "derived"},
    }
    reader.streams = [
        {
            "stream_id": f"t{index}-{source}-{side}",
            "trajectory_index": index,
            "schema_id": LANDMARK_SCHEMA,
            "side": side,
            "provenance_id": "candidate" if source == "candidate" else "original",
        }
        for index in range(2)
        for side in ("left", "right")
        for source in ("left-eye", "right-eye", "candidate")
    ]
    return reader


def _left_eye_ids() -> list[str]:
    return [f"t{index}-left-eye-{side}" for index in range(2) for side in ("left", "right")]


def test_same_method_original_sources_remain_ambiguous_without_explicit_ids(
    multi_source_reader: PackageReader,
) -> None:
    with pytest.raises(ValueError, match=r"expected one baseline.*found 2"):
        discover_stream_pairs(multi_source_reader, multi_source_reader)


def test_explicit_baseline_ids_select_one_source_for_every_trajectory_and_side(
    multi_source_reader: PackageReader,
) -> None:
    selected = _left_eye_ids()
    pairs = discover_stream_pairs(
        multi_source_reader,
        multi_source_reader,
        baseline_stream_ids=selected,
        baseline_method="original-method",
    )

    assert len(pairs) == 4
    assert {pair.baseline["stream_id"] for pair in pairs} == set(selected)
    assert all(pair.candidate["stream_id"].endswith(f"candidate-{pair.side}") for pair in pairs)


@pytest.mark.parametrize(
    ("selected", "message"),
    [
        ([], "must not be empty"),
        ([*_left_eye_ids(), _left_eye_ids()[0]], "duplicate Stream IDs"),
        ([*_left_eye_ids(), "unknown"], "unknown baseline Stream IDs"),
        (_left_eye_ids()[:-1], r"expected one baseline.*found 0"),
        ([*_left_eye_ids(), "t0-right-eye-left"], r"expected one baseline.*found 2"),
        (["t0-candidate-left", *_left_eye_ids()[1:]], r"expected one baseline.*found 0"),
    ],
)
def test_explicit_baseline_ids_fail_closed(
    multi_source_reader: PackageReader,
    selected: list[str],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        discover_stream_pairs(
            multi_source_reader, multi_source_reader, baseline_stream_ids=selected,
        )


def test_explicit_baseline_ids_do_not_bypass_method_filter(
    multi_source_reader: PackageReader,
) -> None:
    with pytest.raises(ValueError, match=r"expected one baseline.*found 0"):
        discover_stream_pairs(
            multi_source_reader,
            multi_source_reader,
            baseline_stream_ids=_left_eye_ids(),
            baseline_method="another-method",
        )


@pytest.mark.parametrize(
    "changes",
    [{"schema_id": "rgb/frames@v1"}, {"side": "unspecified"}],
)
def test_explicit_baseline_ids_must_select_hand_landmarks(
    multi_source_reader: PackageReader,
    changes: dict[str, str],
) -> None:
    multi_source_reader.streams[0].update(changes)
    with pytest.raises(ValueError, match="must select left/right landmarks"):
        discover_stream_pairs(
            multi_source_reader, multi_source_reader, baseline_stream_ids=_left_eye_ids(),
        )


def test_selected_stream_outside_discovered_trajectories_is_not_silently_ignored(
    multi_source_reader: PackageReader,
) -> None:
    multi_source_reader.streams.append({
        **multi_source_reader.streams[0],
        "stream_id": "orphan-hand",
        "trajectory_index": 99,
    })
    with pytest.raises(ValueError, match="unused baseline Stream IDs.*orphan-hand"):
        discover_stream_pairs(
            multi_source_reader,
            multi_source_reader,
            baseline_stream_ids=[*_left_eye_ids(), "orphan-hand"],
        )


def test_unambiguous_default_baselines_remain_supported(
    multi_source_reader: PackageReader,
) -> None:
    multi_source_reader.streams = [
        row for row in multi_source_reader.streams if "right-eye" not in row["stream_id"]
    ]
    pairs = discover_stream_pairs(multi_source_reader, multi_source_reader)
    assert {pair.baseline["stream_id"] for pair in pairs} == set(_left_eye_ids())


def test_sparse_video_samples_seek_between_clips(tmp_path, monkeypatch):
    import av
    import numpy as np
    path = tmp_path / "source.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 32, 24, "yuv420p"
        stream.options = {"crf": "0", "g": "10", "bf": "0"}
        for index in range(120):
            frame = av.VideoFrame.from_ndarray(np.full((24, 32, 3), index, np.uint8), format="bgr24")
            for packet in stream.encode(frame): out.mux(packet)
        for packet in stream.encode(): out.mux(packet)
    with av.open(str(path)) as source:
        pts = [frame.pts for frame in source.decode(video=0)]
    reader = object.__new__(PackageReader)
    reader.root, reader.files_read = tmp_path, set()
    reader.files_by_id = {"1": {"relative_path": "source.mp4", "content_type": "rgb_video", "storage_type": "video"}}
    reader.extents = [{"stream_id": "rgb", "file_id": "1", "logical_sample_start": 0,
                       "logical_sample_count": 120, "video_frame_pts": pts}]
    original_open = av.open
    decoded = []
    class CountingContainer:
        def __init__(self, *args, **kwargs): self.inner = original_open(*args, **kwargs)
        def __getattr__(self, name): return getattr(self.inner, name)
        def decode(self, *args, **kwargs):
            for frame in self.inner.decode(*args, **kwargs):
                decoded.append(frame.pts)
                yield frame
    monkeypatch.setattr(av, "open", CountingContainer)
    selected = list(reader.iter_video_frames("rgb", {12, 13, 100, 101}))
    assert [index for index, frame in selected] == [12, 13, 100, 101]
    assert [frame.pts for index, frame in selected] == [pts[i] for i in (12, 13, 100, 101)]
    assert len(decoded) < 30
