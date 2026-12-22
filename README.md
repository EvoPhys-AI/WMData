<div align="center">

# EvoPhys WMData

**Canonical Trajectory Dataset Standard, Quality Filtering & Benchmark Decontamination Toolkit for Interactive World Models**

<p align="center">
  <a href="https://evophys.com/"><b>Website</b></a> &nbsp;|&nbsp;
  <a href="https://github.com/EvoPhys-AI/PhyStory"><b>PhyStory</b></a> &nbsp;|&nbsp;
  <a href="https://evophys.com/research/phystory/"><b>Technical Report</b></a> &nbsp;|&nbsp;
  <a href="https://github.com/EvoPhys-AI/LotusTea"><b>LotusTea-Bench</b></a> &nbsp;|&nbsp;
  <a href="standard/STANDARD.md"><b>Specification 1.3.0 (Core 1.0)</b></a>
</p>

<p align="center">
  <a href="standard/STANDARD.md"><img src="https://img.shields.io/badge/WMData-Core%201.0-94070A.svg" alt="WMData Core 1.0"></a>
  <a href="docs/python-packages.md"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License"></a>
</p>

</div>

**EvoPhys WMData** is the open-source canonical dataset standard and data-curation toolkit behind **PhyStory**. It bridges heterogeneous raw egocentric recordings (head-mounted XR, calibrated teleoperation rigs, RGB-D studios, mobile AR, and monocular ego-video) and downstream world-model pre-training / post-training by separating **immutable trajectory facts** from **versioned quality annotations**, **session-level benchmark decontamination**, and **model-specific training adapters**.

---

## Architecture & Authority Layers

This repository provides three distinct layers with strict authority boundaries:

```text
1. Normative Standard & Central Registry   Defines what a valid WMData Dataset MUST be
               ↓
2. Processing Protocol                     Recommends how raw sources enter WMData with auditable evidence
               ↓
3. Reference Tooling & Integrations         modular converters, 17 quality/geometry operators,
                                           4-layer benchmark decontamination, and model training adapters
```

Whether a published package conforms to WMData is determined solely by [`standard/STANDARD.md`](standard/STANDARD.md), the Central Schema Registry ([`registry/index.json`](registry/index.json)), and the declared Storage Profile. Producers may use any external pipeline as long as the resulting package satisfies Core conformance.

```text
Raw Source Dataset
    ↓  converters/<dataset>/
Immutable WMData Package (source Streams + registered calibration & poses)
    ↓  pipelines/ & operators/ (15 atomic checks + motion_blur + global_pinhole_video)
Enriched WMData Version (appends tri-state quality Streams without mutating source Streams)
    ↓  integrations/decontamination/ + integrations/selection/ + integrations/adapters/
Zero-Leakage, Policy-Filtered Model Training Views (e.g., PhyStory 30 fps / 2 fps latents)
```

---

## Semantic Model & Core 1.0 Invariants

Every WMData package follows a three-level logical hierarchy decoupled from physical file sharding:

```text
Dataset (dataset_id + immutable dataset_version)
└── Trajectory (continuous recording with one shared time origin & metric frame R)
    └── Stream (single modality + immutable schema_id)
        ├── independent trajectory-relative nanosecond timeline
        ├── explicit camera / pixel-domain / hand-side binding
        └── coherent provenance_id (native / exact_conversion / derived)
```

| Dimension | Core 1.0 Invariant |
| :--- | :--- |
| **Timebase** | Each Trajectory shares one time origin; every Stream preserves its native asynchronous nanosecond timeline (`timestamp_ns >= 0`). |
| **Spatial Frame `R`** | Exactly one right-handed, metric, trajectory-stable reference frame `R` per Trajectory (no forced gravity or cross-trajectory alignment). |
| **Optical Frame `C`** | Fixed OpenCV optical convention (`+X` right, `+Y` down, `+Z` forward); `camera_pose/pose9@v1` always stores `T_R_from_C` (`camera-to-reference`). |
| **Calibration Closure** | Every RGB and non-empty Depth `camera_frame_id + pixel_domain_id` pair requires valid registered camera calibration covering all image timestamps. |
| **RGB Storage** | `rgb/frames@v1` is stored exclusively as `rgb_video`, with exact per-frame PTS-to-`timestamp_ns` mappings in `meta/extents.parquet`. |
| **Depth Storage** | `depth/z_image@v1` defines float32 optical-axis `Z` (meters) + uint8 validity mask, stored via Base float32 Parquet or lossless `wmdata_depth_u16_mm_v1` (`uint16` mm). |
| **Strict Validity** | `status="valid"` requires finite conformant payloads; `status="fail"` requires primary payloads to be `null` (never zero-filled, `NaN`, or extrapolated). |
| **Append-Only Registry** | Central schemas use `<modality>/<representation>@vN` in `registry/index.json`; dataset-local experimental schemas live under `extensions/registry.json`. |

---

## Canonical Dataset Layout

A published WMData Dataset directory contains only `dataset.json`, five fixed Parquet catalog tables under `meta/`, payload objects under `data/`, and optional dataset-local contracts under `extensions/`:

```text
wmdata_package/
├── dataset.json                       # wmdata_version="1.0", dataset_id, dataset_version, storage_profile
├── meta/
│   ├── trajectories.parquet
│   ├── streams.parquet
│   ├── provenance.parquet
│   ├── files.parquet
│   └── extents.parquet
├── data/
│   ├── rgb/                           # required: rgb/frames@v1 video files
│   ├── camera_pose/                   # required: camera_pose/pose9@v1 (T_R_from_C)
│   ├── camera_calibration/            # required: pinhole, radtan5, fisheye4, fisheye624, double_sphere
│   ├── hand/                          # optional: landmarks21@v1, wrist_pose@v1, joint_poses25@v1, mano*@v1
│   ├── depth/                         # optional: depth/z_image@v1
│   ├── quality/                       # optional: atomic check streams, motion_blur@v2, rgb_exception@v1
│   └── caption/                       # optional: segment@v1, context@v1, key_event@v1
└── extensions/                        # optional: dataset-local Experimental Extensions
    ├── registry.json
    └── schemas/
```

---

## Repository Structure

The repository distributes **17 independently installable Python packages** (1 Core validator, 5 public source converters, 4 operator distributions exposing 17 runnable operators, and 7 downstream integrations):

```text
WMData/
├── standard/STANDARD.md               # Normative EvoPhys WMData Specification 1.3.0 (Core 1.0)
├── registry/                          # Append-only Central Schema Registry (21 immutable schemas)
├── protocol/PROCESSING_PROTOCOL.md    # 4-stage onboarding & semantic audit protocol
├── src/wmdata_standard/               # Core validator CLI (wmdata-validate), contracts & version writer
├── docs/                              # Human guide, package anatomy, storage, caption & package catalog
├── examples/                          # Dataset-neutral metadata and caption payload examples
├── converters/                        # Public source converters: egodex, egoverse, h2o, holoassist, realcam_vid
├── operators/                         # Non-destructive derived Stream operators
│   ├── checks/                        # 15 atomic visual, pose & hand quality checks (CPU & CUDA)
│   ├── motion_blur/                   # Gate-aware motion-blur detector (quality/motion_blur@v2)
│   ├── global_pinhole_video/          # Double-Sphere / fisheye to calibrated pinhole video rectifier
│   └── _shared/                       # Shared publication and geometry support library
├── pipelines/                         # Multi-step resumable annotation pipeline runner
├── integrations/
│   ├── readers/python/                # Standalone Python DatasetReader (wmdata-reader)
│   ├── selection/                     # Tri-state quality label policy & window index compiler (wmdata-select)
│   ├── decontamination/               # 4-layer session & DINOv2 perceptual benchmark decontamination
│   ├── reviewers/                     # Read-only post-conversion QC & hand-stream comparison reports
│   └── adapters/phystory/    # PhyStory 30 fps / 2 fps latent & tiered policy adapter
├── scripts/                           # Isolated wheel builder/checker & append-only registry CI verifier
└── tests/                             # Core specification and validator conformance test suite
```

> **Scope Boundary with PhyStory Technical Report**: Upstream monocular raw-archive SfM recovery (dense optical-flow + epipolar pose verification prior to canonical ingestion) and foundation pre-training curriculum mixture ratios (`75:15:10` capability sampling and `5%–15%` stationary segment sampling) operate in the upstream archive ingestion and training data-loader layers, respectively. This repository provides the open-source **WMData Core 1.0** trajectory standard, public source converters, wide-FOV pinhole rectification, 15+ visual–kinematic quality checks, 4-layer benchmark decontamination, and the PhyStory dual-rate VAE / A-B-C policy view adapter.

---

## Quick Start

### 1. Install Core Validator & Validate a WMData Package

Core installation requires Python 3.10+ (`numpy>=1.26`, `pyarrow>=16.1`), plus `ffprobe` on `PATH` for `--deep` video verification:

```bash
git clone https://github.com/EvoPhys-AI/WMData.git
cd WMData

python -m pip install -e ".[test]"

# Metadata & structural conformance check
wmdata-validate /path/to/wmdata_package

# Deep payload, row-group, rotation, calibration coverage & video PTS/keyframe verification
wmdata-validate --deep --json /path/to/wmdata_package
```

### 2. Run Visual, Kinematic & Hand Quality Operators

`operators/` provides **17 runnable operators** (15 atomic quality checks via `wmdata-checks`, plus `wmdata-motion-blur` and `wmdata-global-pinhole-video`). Operators never overwrite input packages; they publish a new `dataset_version` reusing unchanged media files:

```bash
python -m pip install -e . \
  -e integrations/reviewers/assets -e integrations/reviewers/qc \
  -e operators/_shared -e "operators/checks[test]"

wmdata-checks list

wmdata-checks run \
  --input /path/to/wmdata_v1 \
  --output /path/to/wmdata_checked_v2 \
  --dataset-version checked-v2 \
  --work-dir ./work/checks_run \
  --config pipelines/configs/vision_checks.json \
  --backend cpu
```

See [`operators/README.md`](operators/README.md) and [`docs/atomic-operators.md`](docs/atomic-operators.md) for the full operator catalog and optional `--backend cuda` execution.

### 3. Run Four-Layer Benchmark Decontamination

`wmdata-decontamination` enforces session-level and perceptual separation against evaluation benchmarks (such as **LotusTea-Bench**, **WorldOracle**, and **WorldMemBench**) across exact IDs, capture-time session windows, transitive alias graphs, and DINOv2 near-duplicate embeddings:

```bash
python -m pip install -e . -e "integrations/decontamination[test]"

wmdata-decontaminate audit-package \
  --dataset /path/to/wmdata_package \
  --benchmark lotustea=/path/to/lotustea_manifest.jsonl \
  --session-window-seconds 1800 \
  --work-dir ./work/decontam_audit \
  --output ./work/decontamination_report.json
```

See [`integrations/decontamination/README.md`](integrations/decontamination/README.md) for Python API and DINOv2 perceptual screening examples.

### 4. Run Tests & Isolated Wheel Verification

```bash
# Core conformance suite
pytest tests

# Build and verify all 17 first-party Python wheels in isolated virtual environments (Python 3.11+)
python scripts/check_packages.py build --wheel-dir ./dist/wheels
python scripts/check_packages.py check --wheel-dir ./dist/wheels
```

---

## Documentation Map & Authority Precedence

When resolving any ambiguity, higher-ranked documents always govern lower-ranked ones:

1. [`standard/STANDARD.md`](standard/STANDARD.md) — Normative Core 1.0 & Specification 1.3.0 contract
2. [`registry/index.json`](registry/index.json) — Registered immutable schema contracts (`registry/schemas/`)
3. `src/wmdata_standard/contracts/storage-profiles.json` — Registered physical Storage Profiles
4. [`protocol/PROCESSING_PROTOCOL.md`](protocol/PROCESSING_PROTOCOL.md) — Source audit and conversion evidence protocol
5. [`docs/guides/HUMAN_GUIDE.md`](docs/guides/HUMAN_GUIDE.md) — Design rationale, coordinate examples, and walkthroughs
6. [`docs/package-anatomy.md`](docs/package-anatomy.md) · [`docs/storage.md`](docs/storage.md) · [`docs/caption.md`](docs/caption.md) · [`docs/conformance.md`](docs/conformance.md) · [`docs/python-packages.md`](docs/python-packages.md)

---

## Versions

- **Specification**: `EvoPhys WMData Specification 1.3.0`
- **Dataset Core**: `EvoPhys WMData Core 1.0` (`wmdata_version = "1.0"`)
- **Core Python Package**: `evophys-wmdata-standard == 1.4.0`

---

## Citation

If you use WMData or its curation and decontamination toolkit in your research, please cite:

```bibtex
@techreport{evophys2026phystory,
  author      = {{EvoPhys Team}},
  title       = {{PhyStory Technical Report: Persistent Chronological Memory and Real-Time Egocentric World Modeling}},
  institution = {EvoPhys AI},
  year        = {2026},
  url         = {https://evophys.com/research/phystory/PhyStory.pdf}
}
```

## License

Source code and specifications are released under the [Apache-2.0 License](LICENSE). Bundled third-party font assets (`SourceHanSansCN-Regular.otf` in `wmdata-review-assets`) are distributed under the **SIL Open Font License 1.1**; see [`NOTICE`](NOTICE) for full third-party attributions.
