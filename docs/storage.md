# Storage Profiles and Payload Sizing

WMData Core defines logical data semantics; a registered **Storage Profile** defines how logical Stream samples map onto physical files. Subdirectories under `data/` (such as `data/rgb/` and `data/depth/`) are organizational conventions—authoritative paths and sample locators always come from `meta/files.parquet` and `meta/extents.parquet`.

## RGB Video Storage

`rgb/frames@v1` pixels are stored exclusively as `content_type = rgb_video`. Converters should determine whether pixel values must change before choosing a container/encoding path:

| Source & Transformation | Recommended Handling | Required Verification |
| :--- | :--- | :--- |
| Existing video with unchanged pixels and frame range | Remux or reuse the source compressed stream | Frame count, decoded frames, and exact PTS-to-`timestamp_ns` mapping |
| Raw JPEG sequence with unchanged pixels | Mux compressed frames directly into a standard video container | Frame integrity, ordering, dimensions, and timestamp mapping |
| PNG or uncompressed raw frames | Encode with precision-preserving codec settings | Decoded pixel fidelity, color space, bit depth, size, and random-access GOPs |
| Stereo splitting, cropping, or undistortion | Apply explicit geometric transform, then encode | Updated pixel domain + bound calibration, visual quality, and timestamp mapping |

Key invariants:
- "Lossless re-encoding" does not guarantee smaller files: decoding compressed images into all-intra lossless video frequently expands storage substantially, nor does a codec's lossless flag alone prevent colorspace conversion drift.
- Never sacrifice visible RGB fidelity merely to hit a preset compression ratio.
- Container PTS never replaces canonical capture time: after muxing or transcoding, record the exact output `video_frame_pts` alongside the original `video_timestamp_ns` in `meta/extents.parquet`. Valid irregular sensor timestamps must never be overwritten with synthetic uniform intervals.

## Optical-Z Depth Storage Profiles

`depth/z_image@v1` defines logical `float32` optical-axis depth `Z` in meters paired with a same-shape `uint8` validity mask. Physical storage is governed by `storage_profile` in `dataset.json`:

| Storage Profile | Physical Depth Representation | Minimum Software Requirement |
| :--- | :--- | :--- |
| `wmdata_base_storage_v1` | `depth_m: float32` (`parquet_aligned_v1`) | Core `>= 1.2.0`, Reader `>= 0.1.0` |
| `wmdata_depth_u16_mm_v1` | `depth_mm: uint16` + explicit `valid_mask: uint8` (`parquet_depth_u16_mm_v1`) | Core `>= 1.4.0`, Reader `>= 0.2.0` |

Rules for `wmdata_depth_u16_mm_v1`:
- Accepts **only** verified exact `uint16` millimetre source depth codes (such as 16-bit PNG millimetre depth sensors); arbitrary quantization of general `float32` depth maps is prohibited.
- Readers deterministically reconstruct `depth_m = float32(depth_mm) / float32(1000.0)` so downstream consumers observe identical logical `depth/z_image@v1` rasters, timestamps, masks, calibration bindings, and one-row-group-per-Extent semantics.
- All Depth streams in a `wmdata_depth_u16_mm_v1` package use `parquet_depth_u16_mm_v1`, while non-Depth modalities retain their standard Base physical formats.

### Empirical Sizing Benchmark (ETHZ H2O)

On a 32-frame 5-camera ETHZ H2O real-recording benchmark (reproducible via [`scripts/benchmark_h2o_uint16.py`](../scripts/benchmark_h2o_uint16.py)):
- Source 16-bit PNG depth: **8,134,970 B**
- Base `float32` Parquet (`Zstd 3`): **13,346,077 B**
- `wmdata_depth_u16_mm_v1` (`BYTE_STREAM_SPLIT` + `Zstd 9`): **8,121,776 B** (**-39.14%** vs. Base `float32` Parquet, lossless round-trip verified).

`wmdata-h2o >= 0.4.0` exposes `--depth-storage uint16-mm` (defaulting to `BYTE_STREAM_SPLIT` + `Zstd 9`) alongside `--depth-zstd-level`. Switching storage profiles requires a fresh `--output-root` and a new `--dataset-version`.

### PyArrow Dependency Floor (`pyarrow>=16.1`)

Apache Arrow 16.0 added `BYTE_STREAM_SPLIT` support for integer widths used by `uint16` Parquet columns, and Arrow 16.1 resolved a null-handling regression ([Arrow 16.0](https://arrow.apache.org/release/16.0.0.html), [Arrow 16.1](https://arrow.apache.org/release/16.1.0.html)). Core therefore requires `pyarrow >= 16.1`.

## Delivery Hygiene

- `files.byte_size` records logical file bytes; when unchanged media files are hard-linked across `dataset_version` snapshots, summed logical sizes exceed physical disk usage.
- Always compare storage profiles on identical source trajectories and record codec/compression parameters alongside `--deep` readback verification.
- See [`standard/STANDARD.md`](../standard/STANDARD.md) for normative storage constraints and [`docs/python-packages.md`](python-packages.md) for package dependencies.
