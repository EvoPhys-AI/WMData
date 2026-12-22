"""Read registered Base-profile objects without modifying a Dataset.

No temporal interpolation, preferred-stream selection, or model sampling policy
belongs here. Use one Reader per worker; active video iterators are exclusive.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import json
import time

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from wmdata_standard.contracts import storage_contract, validate_storage_dispatch
from wmdata_standard.depth import check_depth_arrow_schema, decode_depth_table, depth_physical_columns


@dataclass(frozen=True)
class VideoSample:
    index: int
    timestamp_ns: int
    file_id: str
    pts: int
    frame: av.VideoFrame


class DatasetReader:
    def __init__(self, root, *, cache_bytes=128 << 20, video_cache_size=2):
        if cache_bytes < 0 or video_cache_size < 0:
            raise ValueError("cache limits must be nonnegative")
        self.root = Path(root).expanduser().resolve(strict=True)
        self.cache_bytes, self.video_cache_size = cache_bytes, video_cache_size
        self._tables, self._videos, self._keys = OrderedDict(), OrderedDict(), OrderedDict()
        self._table_bytes = 0
        self._closed, self._active = False, None
        self.stats = defaultdict(float)
        self.dataset = json.loads(self.path("dataset.json").read_text())
        self.storage_profile = self.dataset.get("storage_profile", "wmdata_base_storage_v1")
        storage_contract(self.storage_profile)
        for name in ("trajectories", "streams", "files", "extents", "provenance"):
            setattr(self, name, pq.read_table(self.path(f"meta/{name}.parquet")).to_pylist())
        self.files_by_id = self._unique(self.files, "file_id")
        self.streams_by_id = self._unique(self.streams, "stream_id")
        self._extents = defaultdict(list)
        for extent in self.extents:
            file = self.files_by_id[extent["file_id"]]
            stream = self.streams_by_id[extent["stream_id"]]
            validate_storage_dispatch(self.storage_profile, stream.get("schema_id"),
                                      file.get("content_type"), file.get("format_version"),
                                      file.get("storage_type"))
            self._extents[extent["stream_id"]].append(extent)
        for extents in self._extents.values():
            extents.sort(key=lambda e: e["logical_sample_start"])

    @staticmethod
    def _unique(rows, key):
        result = {row[key]: row for row in rows}
        if len(result) != len(rows):
            raise ValueError(f"duplicate {key}")
        return result

    def path(self, relative):
        relative = PurePosixPath(str(relative))
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("unsafe Dataset relative path")
        path = self.root.joinpath(*relative.parts).resolve(strict=True)
        if not path.is_relative_to(self.root):
            raise ValueError("registered path escapes Dataset")
        return path

    def file_path(self, file_id):
        return self.path(self.files_by_id[file_id]["relative_path"])

    def _check(self):
        if self._closed:
            raise ValueError("DatasetReader is closed")

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._closed = True
        if self._active is not None:
            self._active.close()
            self._active = None
        for video in self._videos.values():
            video.close()
        self._videos.clear()
        self._keys.clear()
        self._tables.clear()
        self._table_bytes = 0

    def stream_extents(self, stream_id, storage_type=None, content_type=None):
        self._check()
        stream = self.streams_by_id[stream_id]
        extents = [e for e in self._extents[stream_id]
                   if (storage_type is None or self.files_by_id[e["file_id"]]["storage_type"] == storage_type)
                   and (content_type is None or self.files_by_id[e["file_id"]].get("content_type") == content_type)]
        kinds = {self.files_by_id[e["file_id"]].get("content_type") for e in extents}
        if len(kinds) > 1:
            raise ValueError("multiple physical components; specify content_type")
        expected = 0
        for extent in extents:
            if extent["logical_sample_start"] != expected or extent["logical_sample_count"] <= 0:
                raise ValueError("noncontiguous or empty logical extent")
            if storage_type and self.files_by_id[extent["file_id"]]["storage_type"] != storage_type:
                raise ValueError("unexpected storage type")
            expected += extent["logical_sample_count"]
        if expected != stream["sample_count"]:
            raise ValueError("stream sample count does not close")
        return extents

    def _indices(self, stream_id, indices):
        values = np.asarray(indices)
        if values.ndim != 1 or (len(values) and values.dtype.kind not in "iu"):
            raise ValueError("indices must be a one-dimensional integer sequence")
        if len(values) and (np.any(values < 0) or np.any(values >= self.streams_by_id[stream_id]["sample_count"])):
            raise IndexError("sample index out of range")
        return values.astype(np.int64)

    def _row_group(self, extent, columns):
        if extent.get("row_offset_in_group") is not None:
            raise ValueError("Base profile forbids packed row offsets")
        key = (extent["file_id"], extent["row_group_id"], None if columns is None else tuple(columns))
        table = self._tables.pop(key, None)
        if table is not None:
            self.stats["table_cache_hits"] += 1
            self._tables[key] = table
            return table
        started = time.perf_counter()
        file = self.files_by_id[extent["file_id"]]
        is_depth = file.get("content_type") == "depth_image"
        format_version = file.get("format_version")
        physical = depth_physical_columns(columns, format_version=format_version) if is_depth else columns
        with pq.ParquetFile(self.file_path(extent["file_id"])) as source:
            if is_depth:
                check_depth_arrow_schema(source.schema_arrow, format_version=format_version)
            table = source.read_row_group(extent["row_group_id"], columns=physical)
        if is_depth:
            table = decode_depth_table(table, format_version=format_version)
            if columns is not None:
                table = table.select(columns)
        self.stats["table_read_seconds"] += time.perf_counter() - started
        self.stats["row_groups_read"] += 1
        if len(table) != extent["logical_sample_count"]:
            raise ValueError("Parquet extent does not own its complete row group")
        if 0 < table.nbytes <= self.cache_bytes:
            while self._tables and self._table_bytes + table.nbytes > self.cache_bytes:
                self._table_bytes -= self._tables.popitem(last=False)[1].nbytes
            self._tables[key] = table
            self._table_bytes += table.nbytes
        return table

    def read_rows(self, stream_id, indices=None, *, columns=None, start=None, stop=None, content_type=None):
        """Arrow table; preserve requested order, duplicates and true nulls.

        start/stop are a half-open logical range. Whole-stream reads concatenate
        row groups directly, without constructing an index for every row.
        """
        extents = self.stream_extents(stream_id, "parquet", content_type)
        if indices is not None and (start is not None or stop is not None):
            raise ValueError("use indices or start/stop")
        if not extents:
            if indices is not None:
                self._indices(stream_id, indices)
            if (start is not None and start != 0) or (stop is not None and stop != 0):
                raise IndexError("invalid sample range")
            # A zero-sample Base Stream has no physical File/schema. Do not
            # invent numeric Arrow types: expose explicit empty/null columns.
            return pa.table({name: pa.array([], type=pa.null()) for name in (columns or [])})
        if start is not None or stop is not None:
            start = 0 if start is None else start
            stop = self.streams_by_id[stream_id]["sample_count"] if stop is None else stop
            if not 0 <= start <= stop <= self.streams_by_id[stream_id]["sample_count"]:
                raise IndexError("invalid sample range")
            pieces = []
            for e in extents:
                a, b = max(start, e["logical_sample_start"]), min(stop, e["logical_sample_start"] + e["logical_sample_count"])
                if b > a:
                    pieces.append(self._row_group(e, columns).slice(a - e["logical_sample_start"], b - a))
            return pa.concat_tables(pieces) if pieces else self._row_group(extents[0], columns).slice(0, 0)
        if indices is None:
            return pa.concat_tables([self._row_group(e, columns) for e in extents])
        requested = self._indices(stream_id, indices)
        if not len(requested):
            return self._row_group(extents[0], columns).slice(0, 0)
        pieces, positions = [], []
        for e in extents:
            start = e["logical_sample_start"]
            selected = np.flatnonzero((requested >= start) & (requested < start + e["logical_sample_count"]))
            if len(selected):
                pieces.append(self._row_group(e, columns).take(pa.array(requested[selected] - start)))
                positions.extend(selected)
        return pa.concat_tables(pieces).take(pa.array(np.argsort(positions)))

    def read_time(self, stream_id, start_ns, stop_ns, *, columns=None, content_type=None):
        """Exact records in [start_ns, stop_ns); no nearest match/interpolation.

        Base has no per-extent time bounds: first read only the timestamp column,
        then fetch matching payload groups. Timestamp columns use the same LRU.
        """
        if start_ns > stop_ns:
            raise ValueError("invalid time range")
        stamps = self.read_rows(stream_id, columns=["timestamp_ns"], content_type=content_type)["timestamp_ns"].to_numpy()
        indices = np.flatnonzero((stamps >= start_ns) & (stamps < stop_ns))
        return self.read_rows(stream_id, indices, columns=columns, content_type=content_type)

    def read_rows_batch(self, stream_id, requests, *, columns=None, content_type=None):
        self._check()
        requests = [self._indices(stream_id, request) for request in requests]
        if not requests:
            return []
        flat = np.concatenate(requests)
        unique, inverse = np.unique(flat, return_inverse=True)
        rows = self.read_rows(stream_id, unique, columns=columns, content_type=content_type)
        outputs, offset = [], 0
        for request in requests:
            outputs.append(rows.take(pa.array(inverse[offset:offset + len(request)])))
            offset += len(request)
        return outputs

    def video_metadata(self, stream_id):
        rows, owned = [], set()
        for e in self.stream_extents(stream_id, "video"):
            pts, stamps = e["video_frame_pts"], e["video_timestamp_ns"]
            if len(pts) != e["logical_sample_count"] or len(stamps) != len(pts):
                raise ValueError("incomplete video frame mapping")
            for offset, (pt, stamp) in enumerate(zip(pts, stamps)):
                key = (e["file_id"], int(pt))
                if key in owned:
                    raise ValueError("duplicate video PTS ownership")
                owned.add(key)
                rows.append(dict(index=e["logical_sample_start"] + offset, timestamp_ns=int(stamp), file_id=e["file_id"], pts=int(pt)))
        return rows

    def _acquire(self, file_id):
        if self._active is not None:
            raise RuntimeError("finish or close the previous video iterator first")
        source = self._videos.pop(file_id, None)
        if source is None:
            while self._videos and len(self._videos) >= self.video_cache_size:
                self._videos.popitem(last=False)[1].close()
            source = av.open(str(self.file_path(file_id)))
            self.stats["video_opens"] += 1
        self._active = source
        return source

    def _keyframes(self, file_id, source, stream):
        keys = self._keys.pop(file_id, None)
        if keys is None:
            started = time.perf_counter()
            source.seek(int(stream.start_time or 0), stream=stream, backward=True, any_frame=False)
            keys = sorted({int(p.pts) for p in source.demux(stream) if p.is_keyframe and p.pts is not None})
            self.stats["video_index_seconds"] += time.perf_counter() - started
        if self.video_cache_size:
            while len(self._keys) >= self.video_cache_size:
                self._keys.popitem(last=False)
            self._keys[file_id] = keys
        return keys

    def iter_video(self, stream_id, indices=None):
        """Yield each selected logical frame once in file/decode order.

        Use read_video_batch for request order/duplicates. Missing registered
        frames raise, including a truncated whole-stream scan.
        """
        metadata = self.video_metadata(stream_id)
        wanted = None if indices is None else set(self._indices(stream_id, indices).tolist())
        files = defaultdict(dict)
        for row in metadata:
            if wanted is None or row["index"] in wanted:
                files[row["file_id"]][row["pts"]] = row
        for file_id, targets in files.items():
            source = self._acquire(file_id)
            reusable = False
            try:
                if len(source.streams.video) != 1:
                    raise ValueError("expected exactly one video track")
                stream = source.streams.video[0]
                runs = []
                if wanted is not None:
                    keys = self._keyframes(file_id, source, stream)
                    groups = defaultdict(set)
                    for pts in targets:
                        groups[bisect_right(keys, pts) - 1].add(pts)
                    if keys and -1 not in groups:
                        for group in sorted(groups):
                            if runs and runs[-1][1] + 1 == group:
                                runs[-1][1] = group
                                runs[-1][2].update(groups[group])
                            else:
                                runs.append([keys[group], group, set(groups[group])])
                if not runs:
                    runs = [[int(stream.start_time or 0), 0, set(targets)]]
                for pts, _, pending in runs:
                    source.seek(pts, stream=stream, backward=True, any_frame=False)
                    self.stats["video_seeks"] += 1
                    decoder = source.decode(stream)
                    while True:
                        started = time.perf_counter()
                        try:
                            frame = next(decoder)
                        except StopIteration:
                            break
                        self.stats["video_decode_seconds"] += time.perf_counter() - started
                        self.stats["frames_decoded"] += 1
                        if frame.pts is not None and int(frame.pts) in pending:
                            pending.remove(int(frame.pts))
                            yield VideoSample(**targets[int(frame.pts)], frame=frame)
                            if not pending and wanted is not None:
                                break
                    if pending:
                        raise ValueError(f"missing registered video PTS: {sorted(pending)[:8]}")
                reusable = True
            except GeneratorExit:
                reusable = True
                raise
            finally:
                self._active = None
                if reusable and not self._closed and self.video_cache_size:
                    self._videos[file_id] = source
                else:
                    source.close()

    def read_video_batch(self, stream_id, requests):
        """Merge a bounded batch, decode unique frames once, restore order.

        Returned frames belong to the caller, outside the Reader cache budget.
        Supply bounded batches rather than materializing a whole dataset.
        """
        requests = [self._indices(stream_id, request) for request in requests]
        wanted = sorted({int(i) for request in requests for i in request})
        frames = {sample.index: sample for sample in self.iter_video(stream_id, wanted)}
        return [[frames[int(i)] for i in request] for request in requests]

    def iter_video_ordered(self, stream_id, indices=None):
        """Stream unique selected frames in logical order with bounded memory.

        Consecutive extents in the same physical video can share one decode run.
        A file reused later in logical time is revisited rather than buffering
        arbitrarily many decoded frames until its next logical position.
        """
        metadata = self.video_metadata(stream_id)
        wanted = None if indices is None else set(self._indices(stream_id, indices).tolist())
        groups = []
        for row in metadata:
            if wanted is not None and row["index"] not in wanted:
                continue
            if groups and row["file_id"] == groups[-1][-1]["file_id"] and row["pts"] > groups[-1][-1]["pts"]:
                groups[-1].append(row)
            else:
                groups.append([row])
        for rows in groups:
            expected = iter(r["index"] for r in rows)
            frames = self.iter_video(stream_id, [r["index"] for r in rows])
            try:
                for sample in frames:
                    if sample.index != next(expected):
                        raise ValueError("physical video PTS order differs from registered logical order")
                    yield sample
            finally:
                frames.close()
