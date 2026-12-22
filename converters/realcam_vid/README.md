# RealCam-Vid (RealEstate10K) Converter

Standalone WMData source converter for RealEstate10K source clips.

Install from the repository root (an isolated virtual environment is recommended):

```bash
python -m pip install .
python -m pip install './converters/realcam_vid[test]'
wmdata-realcam-vid --help
python -m pytest --import-mode=importlib converters/realcam_vid/tests
```

The CLI can also be invoked via `python -m wmdata_realcam_vid`. WMData Core is accessed strictly through the installed public `evophys-wmdata-standard` package. System tools (`ffmpeg` / `ffprobe`) and raw source files (defaulting to `./data/raw/realcam_vid`, configurable via `WMDATA_REALCAM_VID_RAW_ROOT`, legacy `WMDATA_REALCAM_SOURCE_ROOT`, or `--source-root`) must be provided separately. Keep run outputs, logs, and caches outside both this repository and immutable WMData Datasets.

The bundled test suite verifies standalone installation, source parsing, coordinate transforms, and small-sample WMData round-trip reading.

## Scope and Semantics

Processes RealEstate10K recordings from RealCam-Vid metadata NPZ archives (`RealCam-Vid_train.npz` and/or `RealCam-Vid_test.npz` resolved dynamically under `--source-root`, or explicit `--metadata-npz`):

- **Direct Raw or Accepted-Subset Discovery**: Converts all `RealEstate10K` entries discovered in `--metadata-npz` out of the box when no accepted-subset directory is provided, or filters to an accepted B26 subset when `--accepted-root` (or `./data/raw/realcam_vid_accepted/samples`) is present.
- **Deduplication**: Duplicate or forward/backward clip entries collapse into unique source videos.
- **Camera Pose**: Canonical poses (`camera_pose/pose9@v1`) are reconstructed from NPZ world-to-camera (`w2c`) extrinsics with `align_factor` applied to the camera-to-world (`c2w`) translation.
- **No Derived Enrichments**: WiLoR hand fitting, motion-blur repair or tagging, cropping, and training-window slicing are not performed by this converter.

## Usage

```bash
export WMDATA_REALCAM_VID_RAW_ROOT=/path/to/raw/realcam_vid

wmdata-realcam-vid --inventory-only --output-root /path/to/output/realcam_vid_run
wmdata-realcam-vid --output-root /path/to/output/realcam_vid_run --ids-file shard-000.jsonl
```

The inventory is deterministically sorted by `trajectory_id`. `--ids-file` accepts plain trajectory IDs or inventory JSONL lines. Each trajectory writes to `staging/`, passes the installed `wmdata_standard.validator`, atomically moves into `packages/`, and atomically writes a completion record under `markers/complete/`; failures are isolated under `markers/quarantine/` without blocking other trajectories. Outputs are single-trajectory WMData scale fragments intended for downstream aggregation into a final immutable Dataset.

Default runs perform package and storage metadata validation; pass `--deep-validate` for pilot runs or spot checks.

## Requirements

Python 3.10+, NumPy, PyArrow, `evophys-wmdata-standard`, and `ffprobe`.
