# EgoVerse Converter

Standalone WMData source converter for the EgoVerse dataset.

Install from the repository root (an isolated virtual environment is recommended):

```bash
python -m pip install .
python -m pip install './converters/egoverse[test]'
wmdata-egoverse --help
python -m pytest --import-mode=importlib converters/egoverse/tests
```

The CLI can also be invoked via `python -m wmdata_egoverse`. WMData Core is accessed strictly through the installed public `evophys-wmdata-standard` package. System tools (`ffmpeg` / `ffprobe`) and raw source files (defaulting to `./data/raw/egoverse`, configurable via `WMDATA_EGOVERSE_RAW_ROOT` or CLI flags) must be provided separately. Keep run outputs, logs, and caches outside both this repository and immutable WMData Datasets.

The bundled test suite verifies standalone installation, source parsing, coordinate transforms, and small-sample WMData round-trip reading.

## Scope and Semantics

Converts EgoVerse episodes either directly from raw `*.zarr` directories under `--raw-root` (auto-locating paired `<id>.mp4` videos alongside/inside `<id>.zarr`, under `--raw-root`, or under `--context-root/videos/`, and reading `obs_head_pose`, hand keypoints, and `zarr.json` camera intrinsics) or from an optional filtered index (`accepted_index.json` + `--context-root`):

- **RGB**: Uses paired MP4 RGB videos (`rgb/frames@v1`) or overlay-verified `640x360` context RGB videos when `--context-root` JSON metadata is present.
- **Camera Pose and Hands**: Reads camera poses (`camera_pose/pose9@v1`) and left/right 21-keypoint hand landmarks (`hand/landmarks21@v1`) directly from raw Zarr archives, preserving the verified right-handed, OpenCV-like (`+Z` optical forward) convention without legacy reflection transforms.
- **Camera Calibration**: Reads native pinhole intrinsics directly from `zarr.json` attributes (scaling if native `images.front_1` dimensions differ from the video) or records context calibration sources under distinct `provenance` entries.
- **No Derived Enrichments**: WiLoR hand fitting, motion-blur tagging, cropping, and training-window slicing are not performed by this converter.

## Usage

Direct raw-directory usage (no `accepted_index.json` or `context_json` required):

```bash
export WMDATA_EGOVERSE_RAW_ROOT=/path/to/raw/egoverse

wmdata-egoverse --inventory-only --output-root /path/to/output/egoverse_run
wmdata-egoverse --output-root /path/to/output/egoverse_run
```

Optional filtered index and context usage:

```bash
wmdata-egoverse \
  --raw-root /path/to/raw/egoverse \
  --context-root /path/to/raw/egoverse_context \
  --accepted-index /path/to/accepted_index.json \
  --output-root /path/to/output/egoverse_run \
  --ids-file shard-000.jsonl
```

The inventory is deterministically sorted, and per-trajectory packages along with completion or quarantine markers are written atomically to disk. Outputs are per-trajectory scale fragments intended for downstream aggregation into a final immutable WMData Dataset.

## Requirements

Python 3.10+, NumPy, NumCodecs or Zstandard, PyArrow, `evophys-wmdata-standard`, and `ffprobe`.
