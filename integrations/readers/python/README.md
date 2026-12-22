# WMData Python Reader

`wmdata-reader` is a standalone, read-only file and video access library for published WMData Datasets. It resolves payloads strictly through registered `files` and `extents` catalogs, supporting both the Base storage profile and `wmdata_depth_u16_mm_v1` across Parquet tables and video containers—without guessing preferred Streams, interpolating across timestamps, or reinterpreting canonical source facts.

```bash
python -m pip install . ./integrations/readers/python
```

```python
from wmdata_reader import DatasetReader

with DatasetReader("/path/to/wmdata", cache_bytes=128 << 20, video_cache_size=2) as reader:
    # Half-open logical sample range [100, 133), projecting two columns only.
    pose = reader.read_rows(pose_stream_id, start=100, stop=133,
                            columns=["timestamp_ns", "pose9"])
    records = reader.read_time(pose_stream_id, 10_000_000_000, 12_000_000_000)
    batches = reader.read_rows_batch(pose_stream_id, [[100, 101], [101, 99, 101]])
    clips = reader.read_video_batch(rgb_stream_id, [range(100, 133), range(120, 153)])
    # Overlapping frames within one batch are decoded only once while preserving
    # requested clip order and duplicate indices.
    pixels = clips[0][0].frame.to_ndarray(format="rgb24")
    # Stream long video ranges frame-by-frame without buffering all RGB frames in RAM.
    for sample in reader.iter_video_ordered(rgb_stream_id, range(100, 300)):
        consume(sample.index, sample.timestamp_ns, sample.frame)
```

API semantics and boundaries:

- `read_rows(stream_id)` concatenates Parquet row groups across the full Stream without materializing a per-row random-access index.
- `read_rows(..., indices=[...])` preserves caller-requested ordering, duplicate indices, and genuine null values; out-of-range indices fail explicitly.
- When a single Stream spans multiple physical content components, select the component explicitly via `content_type="..."`; sample coverage is validated independently per component rather than misreporting valid multi-component Streams as overlapping Extents.
- A valid empty Stream has zero Files and Extents and returns zero rows. Because no physical Arrow schema exists on disk, empty reads return zero columns by default; explicitly requested `columns` return zero-row `null`-typed arrays so callers requiring fixed dtypes can cast against their chosen semantic schema contract.
- `read_time` returns raw records within the half-open interval `[start_ns, stop_ns)` without nearest-neighbor matching. Because the Base profile does not store per-Extent timestamp bounds, the first time query scans the `timestamp_ns` column before reading matching row groups.
- `video_metadata` returns logical frame indices, canonical `timestamp_ns`, physical `file_id`, and container PTS values.
- `iter_video` yields requested frames once each in physical file/decode order; `iter_video_ordered` streams frames in logical sample order, supporting physical video files referenced across multiple non-contiguous logical Extents.
- Video seeking uses exact container PTS and keyframe indices; variable-frame-rate streams, non-zero start PTS, and B-frame reordering are never approximated via `timestamp * average_fps`.
- Batched video reads coalesce requests per file and across adjacent keyframe intervals. Building the keyframe index scans compressed packet headers on first access to a video file.
- Row-group caching is bounded by Arrow table `nbytes`, and open video container/index caching is bounded by file count. Tables/frames returned to the caller, catalog metadata, and internal codec buffers are outside those cache budgets.
- Instantiate one `DatasetReader` per process or worker; instances are not thread-safe. Exhaust or `.close()` an active video iterator before starting another on the same reader, and size `read_video_batch` requests appropriately since caller-held decoded frames remain in memory.
- Missing registered video frames, path escapes outside Dataset Root, logical sample gaps, ambiguous duplicate PTS assignments, and non-Base packed offsets fail closed on read. `DatasetReader` is a runtime access library rather than a full conformance suite; pre-publication validation remains owned by `wmdata-validate`.

`reader.stats` exposes row-group read counts, cache hits, video open/seek/decoded-frame counters, and cumulative wall times for Parquet reads, keyframe indexing, and video decoding (for diagnostics rather than raw disk I/O bytes or end-to-end training throughput).

## Reading Depth Streams

Select a non-empty `depth/z_image@v1` Stream explicitly from `meta/streams.parquet` and read logical samples while preserving canonical timestamps and validity masks:

```python
with DatasetReader("/path/to/wmdata") as reader:
    depth = reader.read_rows(depth_stream_id, start=0, stop=1,
                             content_type="depth_image",
                             columns=["timestamp_ns", "depth_m", "valid_mask"])
```

For direct per-frame inspection over a physical depth Parquet file, use the Arrow iterator provided by `evophys-wmdata-standard >= 1.4.0`:

```python
from wmdata_standard.depth import iter_depth_frames

for frame in iter_depth_frames("/path/to/wmdata/data/depth/cam0.parquet"):
    print(frame.timestamp_ns, frame.width, frame.height, frame.status)
```

The path above illustrates an H2O-style single-camera file layout; in general, resolve physical files and row groups through the Dataset's File/Extent catalogs and consume frames in logical sample order across Extents. Depth values represent camera optical-axis `Z` in meters, paired with `0/1` validity masks. `iter_depth_frames` validates raster layout, monotonic timestamps, and fixed dimensions within the selected sequence, while dataset-wide camera bindings, cross-Extent continuity, and valid calibration coverage are verified by `wmdata-validate --deep`. Reading depth never implicitly resamples onto RGB timestamps or transforms points into the trajectory reference frame `R`.

```bash
PYTHONPATH=src:integrations/readers/python/src python -m pytest integrations/readers/python/tests
```

`wmdata-reader` 0.2.0 requires WMData Core `>= 1.4.0`. At construction time, `DatasetReader` validates the Dataset storage profile and File/Stream physical format bindings, failing closed on unknown profiles or mismatched format bindings before any payload read. Legacy depth files use `parquet_aligned_v1`, whereas Datasets under the compact depth storage profile store all depth payloads as `parquet_depth_u16_mm_v1`. `DatasetReader` decodes compact `uint16` millimeter rasters back into logical `float32` `depth_m` meters through the shared Core decoder (`depth_mm` exists only on disk and cannot be projected through `DatasetReader`). All index, slice, time-range, and batch methods preserve ordering, duplicate indices, and nulls, and projecting `timestamp_ns` alone skips raster decoding entirely. Decoded logical Arrow tables are cached under the same `cache_bytes` budget.

When invoking `iter_depth_frames` directly on compact depth Parquet files outside `DatasetReader`, pass `format_version="parquet_depth_u16_mm_v1"` explicitly (`DatasetReader` resolves this automatically from `meta/files.parquet`).
