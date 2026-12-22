# H2O ETHZ Converter

Standalone WMData source converter for the H2O ETHZ multi-camera RGB-D dataset.

Install from the repository root (an isolated virtual environment is recommended):

```bash
python -m pip install .
python -m pip install ./integrations/readers/python
python -m pip install './converters/h2o[test]'
wmdata-h2o --help
python -m pytest --import-mode=importlib converters/h2o/tests
```

The CLI can also be invoked via `python -m wmdata_h2o`. WMData Core is accessed strictly through the installed public `evophys-wmdata-standard` package. System tools (`ffmpeg` / `ffprobe`) and raw split archives (defaulting to `./data/raw/h2o`, configurable via `WMDATA_H2O_RAW_ROOT` or CLI flags) must be provided separately. Keep run outputs, logs, and caches outside both this repository and immutable WMData Datasets.

The bundled test suite verifies standalone installation, source parsing, coordinate transforms, depth encoding profiles, and small-sample WMData round-trip reading.

## Scope

Converts the 184 complete `subject/sequence/recording` entries across the four H2O ETHZ subject split archives. CASA annotations, scene point clouds, `rgb256` thumbnails, and object/action extensions are outside the scope of this Core + depth + hand + calibration conversion.

## Inventory and Sharded Execution

First, run a single sequential pass across each of the four subject archives to freeze the inventory:

```bash
export WMDATA_H2O_RAW_ROOT=/path/to/raw/h2o

wmdata-h2o \
  --output-root /path/to/output/h2o_wmdata \
  --inventory-only
```

If a precomputed `source_list_inventory.json` covering the 184 recordings with joint official action/pose coverage is already available, pass `--source-list-inventory` to avoid re-scanning the large archives:

```bash
wmdata-h2o \
  --output-root /path/to/output/h2o_wmdata \
  --inventory-only \
  --source-list-inventory /path/to/source_list_inventory.json
```

Next, execute conversion across subject-coherent shards. A complete shard group ensures no two archive readers scan the same subject archive redundantly; `--shard-count 4` assigns exactly one shard per subject. `--ids-file` can further filter target trajectories using plain `trajectory_id` lines, `source_recording_id` lines, or JSONL rows containing those fields:

```bash
wmdata-h2o \
  --output-root /path/to/output/h2o_wmdata \
  --shard-index 0 --shard-count 4 \
  --workers 3 --encode-workers 2
```

The split-archive reader accepts only finalized split members (such as `.partaa`, `.partab`, `.partac`) and explicitly ignores incomplete `.partaa.part` or trailing `.part` download artifacts. Each source recording is extracted only once as it streams through the reader; converter-owned transient staging is cleaned up upon success and retained under quarantine on failure.

Each trajectory builds inside a unique `.building` directory, atomically promotes to `trajectories/<trajectory_id>`, and atomically writes its completion marker. Failures write only a per-trajectory quarantine marker without interrupting subsequent recordings in the same subject archive.

## Canonical Streams and Coordinate Semantics

Every converted trajectory publishes:

- 5 native RGB streams (`rgb/frames@v1`);
- 5 optical-axis depth streams (`depth/z_image@v1`);
- 5 camera pose streams (`camera_pose/pose9@v1`);
- 5 static pinhole calibration streams (`camera_calibration/pinhole@v1`);
- `cam0` left and right 21-keypoint hand streams (`hand/landmarks21@v1`);
- `cam0` left and right flat-mean MANO hand streams (`hand/mano_flat_mean@v1`).

The shared reference frame `R` is explicitly defined as `cam0`'s first-frame optical frame, and every camera pose is computed as `inv(T_W_C0_anchor) @ T_W_Ci(t)`. MANO parameters are transformed from source `cam0` placement into `R` via explicit `T_R_C0` before unpacking into central payloads (never by relabeling legacy dataset-local Parquet files). Because the source specifies `use_pca=false, flat_hand_mean=true`, the converter does not load a MANO model, run fitting, or generate meshes.

Derived enrichments (such as WiLoR or motion blur) are disabled by default. Every trajectory passes the installed Standard deep validator (verifying all depth values, raster dimensions, and calibration coverage) prior to atomic promotion. `--standard-root` is retained solely as a no-op compatibility flag and its path is ignored.

## Depth Conversion and Storage Profiles

H2O integration `0.4.0` requires `evophys-wmdata-standard >= 1.4.0`. Raw `uint16` PNG optical-axis Z values in millimeters are mapped to `float32` meters (`0` indicates invalid pixels with `valid_mask = 0`, preserving all positive codes without display clipping thresholds). Published H2O depth shares the exact camera/pixel domain of its paired RGB stream and reuses `camera_calibration/pinhole@v1` with independent provenance `evophys/h2o_uint16_mm_z_to_depth_z_image@v1`. Depth Parquet files store 8 frames per row group (preserving any trailing partial row group). Inventory creation checks 5-camera depth coverage; builds reusing `--source-list-inventory` re-verify depth coverage at build time.

Two depth storage modes are supported:

- `--depth-storage parquet` (default): Uses the Base storage profile, `float32` meters, and Zstd compression level `3`.
- `--depth-storage uint16-mm`: Uses profile `wmdata_depth_u16_mm_v1` and physical format `parquet_depth_u16_mm_v1` to store raw `uint16` millimeter codes directly with Byte Stream Split (BSS) on the depth leaf column and Zstd level `9`. Python Reader `>= 0.2.0` decodes this transparently to the identical logical `depth_m` array. This mode never quantizes arbitrary `float32` inputs.

`--depth-zstd-level` (`1`–`22`) explicitly overrides the default compression level in either mode. Conversion receipts record the active storage profile, physical format, column schema, BSS setting, and compression level. Changing storage parameters requires a new `--output-root` and `--dataset-version`. If an existing completed output under `--output-root` uses a different profile than requested, execution fails explicitly before skipping or resuming so completed outputs are never overwritten. For small-scale storage benchmarks and trade-offs, see [Storage and Size](../../docs/storage.md).

Upgrading from pre-depth outputs `MUST` use a new `--output-root` and `--dataset-version` (default `2026-09-20-depth-v2`); legacy completion markers must never be treated as evidence of depth conversion. In conversion receipts, `source_retention_complete=false` and `deletion_ready=false` indicate that out-of-scope source files are not preserved in the WMData output, so passing Core deep validation does not authorize deleting the raw source archives.

## Requirements

Python 3.10+, NumPy, PyArrow, Pillow, `ffmpeg`, and `ffprobe`.
