# HoloAssist Converter

Standalone WMData source converter for the HoloAssist dataset.

Install from the repository root (an isolated virtual environment is recommended):

```bash
python -m pip install .
python -m pip install './converters/holoassist[test]'
wmdata-holoassist --help
python -m pytest --import-mode=importlib converters/holoassist/tests
```

The CLI can also be invoked via `python -m wmdata_holoassist`. WMData Core is accessed strictly through the installed public `evophys-wmdata-standard` package. System tools (`ffmpeg` / `ffprobe`) and raw source recordings (defaulting to `./data/raw/holoassist`, configurable via `WMDATA_HOLOASSIST_RAW_ROOT` or CLI flags) must be provided separately. Keep run outputs, logs, and caches outside both this repository and immutable WMData Datasets.

The bundled test suite verifies standalone installation, source parsing, coordinate transforms, and small-sample WMData round-trip reading.

## Scope and Usage

Supports both stock upstream HoloAssist `Export_py` directories directly under `--raw-root` (`<raw_root>/<recording_id>/Export_py` containing `Video_compress.mp4` or `Video_pitchshift.mp4`, `Video/Pose_sync.txt`, `Video/VideoMp4Timing.txt`, `Video/Intrinsics.txt`, `Hands/Left_sync.txt`, and `Hands/Right_sync.txt`) and optional pre-extracted context directories via `--context-root`. Single-recording or partial checkouts convert out of the box; pass `--expected-recordings 2111` when asserting a full release checkout.

```bash
export WMDATA_HOLOASSIST_RAW_ROOT=/path/to/raw/holoassist

wmdata-holoassist \
  --output-root /path/to/output/holoassist_wmdata \
  --inventory-only

wmdata-holoassist \
  --output-root /path/to/output/holoassist_wmdata \
  --ids-file shard-00.ids \
  --workers 4
```

Deterministic hash sharding is also supported via `--shard-index I --shard-count N`. Each line of `--ids-file` accepts either `trajectory_id` or `source_recording_id` from the inventory, or JSONL rows containing those fields.

Each converted trajectory stages into a unique `.building` directory, runs the installed Standard metadata validator, atomically promotes to `trajectories/<trajectory_id>`, and atomically writes `markers/complete/*.json`. Failures isolate only the affected trajectory—writing `markers/quarantine/*.json` and preserving the failed build directory for inspection. Source observations are never dropped by default due to motion blur, hand-tracking failure frames, or low hand coverage.

## Canonical Streams and Semantics

Every converted trajectory publishes:

- Source MP4 RGB video (`rgb/frames@v1`);
- Camera pose (`camera_pose/pose9@v1`);
- Left and right 21-keypoint hand landmarks (`hand/landmarks21@v1`);
- Pinhole camera calibration (`camera_calibration/pinhole@v1`).

Camera poses and hand landmarks use the verified right-handed metric reference frame mapping. Camera calibration uses the approved `evophys/calibration_source_contract_fit@v1` source-parameter fit bound directly to the actual MP4 pixel domain. Derived enrichments (WiLoR, motion blur, wrist pose, or `joint_poses25`) are not executed by default.

Every trajectory runs the installed Standard metadata validator prior to atomic promotion. `--standard-root` is retained solely as a no-op compatibility flag and its path is ignored.

## Requirements

Python 3.10+, NumPy, PyArrow, `evophys-wmdata-standard`, and `ffprobe`.
