# EgoDex Converter

Standalone WMData source converter for the EgoDex dataset.

Install from the repository root (an isolated virtual environment is recommended):

```bash
python -m pip install .
python -m pip install './converters/egodex[test]'
wmdata-egodex --help
python -m pytest --import-mode=importlib converters/egodex/tests
```

The CLI can also be invoked via `python -m wmdata_egodex`. WMData Core is accessed strictly through the installed public `evophys-wmdata-standard` package. System tools (`ffmpeg` / `ffprobe`) and raw source archives (defaulting to `./data/raw/egodex`, configurable via `WMDATA_EGODEX_RAW_ROOT` or CLI flags) must be provided separately. Keep run outputs, logs, and caches outside both this repository and immutable WMData Datasets.

The bundled test suite verifies standalone installation, source parsing, coordinate transforms, and small-sample WMData round-trip reading.

## Scope and Semantics

Converts EgoDex recordings either directly from stock upstream downloads under `--raw-root` (auto-discovering raw `.zip` archives and extracted `<stem>.mp4` + `<stem>.hdf5` pairs) or from an optional filtered manifest (`accepted_index.json` + `scene_manifest.jsonl` resolved relative to `--raw-root` or passed explicitly):

- **RGB**: Copied directly from raw ZIP archives or extracted `<stem>.mp4` files without re-encoding.
- **Camera Pose**: Read directly from HDF5 `transforms/camera` as metric ARKit-origin / OpenCV camera-to-world (`c2w`) transforms (`camera_pose/pose9@v1`), without legacy reflection transforms.
- **Hands**: Left and right hands map the wrist plus corrected four-finger joint groups to `hand/landmarks21@v1` using a default confidence threshold of `0.2`.
- **No Derived Enrichments**: WiLoR hand fitting, motion-blur tagging, cropping, and training-window slicing are not performed by this converter.

## Usage

Direct raw-directory usage (no `accepted_index.json` or `scene_manifest.jsonl` required):

```bash
export WMDATA_EGODEX_RAW_ROOT=/path/to/raw/egodex

wmdata-egodex --inventory-only --output-root /path/to/output/egodex_run
wmdata-egodex --output-root /path/to/output/egodex_run
```

Optional filtered manifest usage:

```bash
wmdata-egodex \
  --raw-root /path/to/raw/egodex \
  --accepted-index /path/to/accepted_index.json \
  --scene-manifest /path/to/scene_manifest.jsonl \
  --output-root /path/to/output/egodex_run \
  --ids-file shard-000.jsonl
```

The inventory is deterministically sorted, and per-trajectory packages along with completion or quarantine markers are written atomically to disk. Outputs are per-trajectory scale fragments intended for downstream aggregation into a final immutable WMData Dataset.

## Requirements

Python 3.10+, NumPy, h5py, PyArrow, `evophys-wmdata-standard`, and `ffprobe`.
