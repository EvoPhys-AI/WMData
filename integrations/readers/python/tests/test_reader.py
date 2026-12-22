import hashlib
import json
import copy
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wmdata_reader import DatasetReader


def signature(sample):
    return sample.index, sample.pts, hashlib.sha256(sample.frame.to_ndarray(format="rgb24").tobytes()).hexdigest()


@pytest.mark.parametrize("cache_bytes", [0, 1000, 128 << 20])
def test_rows_batch_order_nulls_projection_time_and_whole_scan(package, cache_bytes):
    root, rows, _ = package
    with DatasetReader(root, cache_bytes=cache_bytes) as reader:
        assert reader.read_rows("pose").to_pylist() == rows
        requests = [[95, 2, 95, 64], [], [3, 1, 70]]
        actual = reader.read_rows_batch("pose", requests, columns=["pose9"])
        for request, table in zip(requests, actual):
            assert table.to_pylist() == [{"pose9": rows[i]["pose9"]} for i in request]
        assert reader.read_rows("pose", start=62, stop=66).to_pylist() == rows[62:66]
        assert reader.read_rows("pose", start=65, stop=65).num_rows == 0
        assert reader.read_time("pose", rows[62]["timestamp_ns"], rows[66]["timestamp_ns"]).to_pylist() == rows[62:66]
        assert reader._table_bytes <= cache_bytes
    with pytest.raises(ValueError, match="closed"):
        reader.read_rows("pose")


def test_table_reads_skip_irrelevant_groups_and_batch_merge(package):
    with DatasetReader(package[0], cache_bytes=0) as reader:
        reader.read_rows_batch("pose", [[1, 2], [2, 3], [3, 2]])
        assert reader.stats["row_groups_read"] == 1
    with DatasetReader(package[0]) as reader:
        reader.read_rows("pose", [1])
        reader.read_rows("pose", [2])
        assert reader.stats["row_groups_read"] == 1
        assert reader.stats["table_cache_hits"] == 1


@pytest.mark.parametrize("indices", [[-1], [128], [1.5], [True], [[1]], [2**64 - 1]])
def test_invalid_indices_fail(package, indices):
    with DatasetReader(package[0]) as reader:
        with pytest.raises((ValueError, IndexError)):
            reader.read_rows("pose", indices)


@pytest.mark.parametrize("cache_size", [0, 1, 2])
def test_video_vfr_nonzero_pts_batch_duplicates_multifile_and_full_coverage(package, cache_size):
    root, _, expected = package
    with DatasetReader(root, video_cache_size=cache_size) as reader:
        assert [signature(s) for s in reader.iter_video("rgb")] == expected
        requests = [[45, 4, 4, 60], [5, 4], [], [17, 18]]
        outputs = reader.read_video_batch("rgb", requests)
        for request, samples in zip(requests, outputs):
            assert [signature(s) for s in samples] == [expected[i] for i in request]
        assert [signature(s) for s in reader.iter_video("rgb")] == expected
        assert len(reader._videos) <= cache_size


def test_video_merged_batch_decodes_once_and_exclusive_iterator(package):
    with DatasetReader(package[0]) as reader:
        reader.read_video_batch("rgb", [[4, 5], [5, 4], [4]])
        assert reader.stats["video_seeks"] == 1
        assert reader.stats["frames_decoded"] < 20
        first = reader.iter_video("rgb")
        next(first)
        with pytest.raises(RuntimeError, match="previous video"):
            next(reader.iter_video("rgb"))
        first.close()
        assert len(list(reader.iter_video("rgb"))) == 64


def test_corrupt_locators_rejected(package):
    with DatasetReader(package[0]) as reader:
        e = reader._extents["pose"][0]
        e["row_offset_in_group"] = 1
        with pytest.raises(ValueError, match="packed"):
            reader.read_rows("pose")
    with DatasetReader(package[0]) as reader:
        reader._extents["pose"][0]["logical_sample_count"] -= 1
        with pytest.raises(ValueError, match="noncontiguous"):
            reader.read_rows("pose")
    with DatasetReader(package[0]) as reader:
        reader._extents["rgb"][0]["video_frame_pts"][0] = 999999999
        with pytest.raises(ValueError, match="missing registered"):
            list(reader.iter_video("rgb", [0]))
    with DatasetReader(package[0]) as reader:
        with pytest.raises(ValueError, match="unsafe"):
            reader.path("../dataset.json")


def test_close_releases_active_iterator(package):
    reader = DatasetReader(package[0])
    frames = reader.iter_video("rgb")
    next(frames)
    reader.close()
    frames.close()
    assert not reader._videos and reader._active is None


def test_logical_video_order_when_a_file_is_reused_later(package):
    with DatasetReader(package[0]) as reader:
        # Logical order A:first, B:first, A:last, B:last. The pixel/PTS map is
        # still valid; only file-order iteration differs from logical order.
        extents = reader._extents["rgb"]
        extents[1]["logical_sample_start"], extents[2]["logical_sample_start"] = 32, 16
        extents.sort(key=lambda e: e["logical_sample_start"])
        frames = list(reader.iter_video_ordered("rgb"))
        assert [sample.index for sample in frames] == list(range(64))
        assert [sample.file_id for sample in frames[::16]] == ["0", "1", "0", "1"]
        batches = reader.read_video_batch("rgb", [[33, 4], [17, 33]])
        assert [[sample.index for sample in batch] for batch in batches] == [[33, 4], [17, 33]]


def test_empty_stream_has_no_file_or_invented_physical_types(package):
    with DatasetReader(package[0]) as reader:
        reader.streams_by_id["empty"] = {"sample_count": 0}
        assert reader.stream_extents("empty") == []
        assert reader.read_rows("empty").num_rows == 0
        result = reader.read_time("empty", 0, 100, columns=["timestamp_ns"])
        assert result.num_rows == 0 and result.schema.field("timestamp_ns").type == pa.null()
        assert reader.video_metadata("empty") == []
        assert list(reader.iter_video("empty")) == []
        with pytest.raises(IndexError):
            reader.read_rows("empty", [0])
        with pytest.raises(IndexError):
            reader.read_rows("empty", start=0, stop=1)
        assert reader.stats["row_groups_read"] == 0


def test_component_selection_matches_base_coverage_per_content_type(package, tmp_path):
    root = tmp_path / "package"
    shutil.copytree(package[0], root)
    shutil.copyfile(root / "data/pose.parquet", root / "data/aux.parquet")
    with DatasetReader(root) as reader:
        reader.files_by_id["aux"] = {**reader.files_by_id["pose"], "file_id": "aux",
                                     "relative_path": "data/aux.parquet", "content_type": "example/aux"}
        other = [{**e, "file_id": "aux"} for e in reader._extents["pose"]]
        reader._extents["pose"] += other
        reader._extents["pose"].sort(key=lambda e: e["logical_sample_start"])
        with pytest.raises(ValueError, match="content_type"):
            reader.read_rows("pose")
        assert reader.read_rows("pose", content_type="camera_pose").to_pylist() == package[1]
        assert reader.read_rows("pose", [1, 3, 1], content_type="example/aux").to_pylist() == [package[1][i] for i in (1, 3, 1)]
