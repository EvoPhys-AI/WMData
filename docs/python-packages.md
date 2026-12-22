# Python Packages and Distribution Boundaries

This repository contains **17 independently installable first-party Python distributions**:
- **1 Core package** (`evophys-wmdata-standard`)
- **5 Public source converters** (`converters/*`)
- **3 Operator packages + 1 shared operator support library** (`operators/*`, exposing 17 runnable operators)
- **7 Downstream integrations** (`integrations/*`, including reader, selection, benchmark decontamination, QC reviewers, and the PhyStory training adapter)

Running `pip install .` at the repository root installs **only** `evophys-wmdata-standard` and its minimal runtime dependencies (`numpy>=1.26`, `pyarrow>=16.1`). When installing subpackages locally from a repository clone prior to PyPI publication, install their first-party prerequisites from the monorepo first (for example `python -m pip install -e .` or `--find-links ./dist/wheels`).

Note that Python wheel distributions and immutable **WMData Dataset releases** ([`package-anatomy.md`](package-anatomy.md)) are distinct layers with independent version numbers.

## Version Objects

| Version Object | Meaning |
| :--- | :--- |
| **Specification `1.3.0`** | Normative specification revision ([`standard/STANDARD.md`](../standard/STANDARD.md)). |
| **Core `1.0`** | Canonical `Dataset / Trajectory / Stream` semantic contract (`wmdata_version = "1.0"` in `dataset.json`). |
| **Python package version** | Independent PEP 440 software version declared in each subproject's `pyproject.toml` (Core is `1.4.0`). |
| **`schema_id@vN`** | Immutable payload contract version in `registry/index.json`. |
| **`dataset_id + dataset_version`** | Identity of one immutable published WMData Dataset directory. |

To build and verify all 17 wheels in isolated, source-free virtual environments (requires Python 3.11+):

```bash
python scripts/check_packages.py list
python scripts/check_packages.py build --wheel-dir ./dist/wheels
python scripts/check_packages.py check --wheel-dir ./dist/wheels
```

`check_packages.py` creates a fresh virtual environment per distribution, installs only its declared runtime dependencies (pinning first-party dependencies to the freshly built wheels), verifies `pip check`, validates packaged JSON/CUDA resources and module import origins, and smoke-tests every declared CLI entry point.

---

## 1. Core (1 Package)

| Distribution | Version | Directory | CLI Entry Point |
| :--- | :--- | :--- | :--- |
| `evophys-wmdata-standard` | `1.4.0` | [Repository root](../pyproject.toml) | `wmdata-validate` |

 Packaged contents:
- `wmdata_standard`: structural and `--deep` payload validator, atomic dataset version writer (`write_dataset_version`), Depth (`wmdata_depth_u16_mm_v1`) and Caption Arrow schema helpers.
- `wmdata_standard/contracts/`: machine-readable JSON schemas for `dataset.json`, metadata tables, Storage Profiles, and Dataset-local extensions.
- `share/wmdata_standard/registry/`: Central Schema Registry index and all 21 immutable schema contracts.
- System dependency: `ffprobe` on `PATH` (required for `--deep` video extent checks).

---

## 2. Public Source Converters (5 Packages)

| Distribution | Version | Directory | CLI Entry Point & Scope |
| :--- | :--- | :--- | :--- |
| `wmdata-egodex` | `0.1.0` | [`converters/egodex`](../converters/egodex/README.md) | `wmdata-egodex` — EgoDex RGB + HDF5 ARKit pose & 21-joint hand conversion |
| `wmdata-egoverse` | `0.1.0` | [`converters/egoverse`](../converters/egoverse/README.md) | `wmdata-egoverse` — EgoVerse RGB + raw Zarr trajectory conversion |
| `wmdata-h2o` | `0.4.0` | [`converters/h2o`](../converters/h2o/README.md) | `wmdata-h2o` — ETHZ H2O 5-camera RGB-D, calibration, pose & MANO/landmarks conversion (supports `uint16-mm` Depth) |
| `wmdata-holoassist` | `0.1.0` | [`converters/holoassist`](../converters/holoassist/README.md) | `wmdata-holoassist` — HoloAssist HoloLens 2 metric pose, calibration & bimanual hand conversion |
| `wmdata-realcam-vid` | `0.1.0` | [`converters/realcam_vid`](../converters/realcam_vid/README.md) | `wmdata-realcam-vid` — RealCam-Vid / RealEstate10K calibrated camera trajectory conversion |

---

## 3. Operators (4 Packages · 17 Runnable Operators)

| Distribution | Version | Directory | CLI Entry Points & Scope |
| :--- | :--- | :--- | :--- |
| `wmdata-operator-support` | `0.1.0` | [`operators/_shared`](../operators/_shared/README.md) | Shared dataset publication, metadata reading & geometry helpers (library only) |
| `wmdata-checks` | `0.3.0` | [`operators/checks`](../operators/checks/README.md) | `wmdata-checks list/run/validate` — 15 atomic visual, pose & hand quality checks (CPU & optional `[gpu]` CUDA backend) |
| `wmdata-motion-blur` | `0.1.0` | [`operators/motion_blur`](../operators/motion_blur/README.md) | `wmdata-motion-blur` — Gate-aware motion-blur detector publishing `quality/motion_blur@v2` |
| `wmdata-global-pinhole-video` | `0.1.0` | [`operators/global_pinhole_video`](../operators/global_pinhole_video/README.md) | `wmdata-global-pinhole-video` — Self-contained Double-Sphere / fisheye to calibrated pinhole video rectifier (CPU & optional CUDA) |

---

## 4. Integrations (7 Packages)

| Distribution | Version | Directory | CLI / API Entry Points |
| :--- | :--- | :--- | :--- |
| `wmdata-reader` | `0.2.0` | [`integrations/readers/python`](../integrations/readers/python/README.md) | Python `DatasetReader` API supporting Base and `uint16-mm` Depth profiles |
| `wmdata-selection` | `0.1.0` | [`integrations/selection`](../integrations/selection/README.md) | `wmdata-select` — Explicit stream binding, tri-state predicate composition & window selection index |
| `wmdata-decontamination` | `0.1.0` | [`integrations/decontamination`](../integrations/decontamination/README.md) | `wmdata-decontaminate` — Four-layer session-window, alias-closure & DINOv2 perceptual benchmark decontamination |
| `wmdata-phystory` | `0.1.0` | [`integrations/adapters/phystory`](../integrations/adapters/phystory/README.md) | `wmtrain` — PhyStory 30 fps / 2 fps plan preparation, indexed BF16 VAE encoding & policy views |
| `wmdata-review-assets` | `0.1.0` | [`integrations/reviewers/assets`](../integrations/reviewers/assets/README.md) | Shared report stylesheet and open-source CJK-capable font assets |
| `evophys-wmdata-qc` | `0.1.0` | [`integrations/reviewers/qc`](../integrations/reviewers/qc/README.md) | `wmdata-qc-scan`, `wmdata-qc-visualize` — Post-conversion read-only QC scanner & 2D/3D projection visualizer |
| `wmdata-hand-review` | `0.4.2` | [`integrations/reviewers/hand_comparison`](../integrations/reviewers/hand_comparison/README.md) | `wmdata-hand-review` — Read-only quantitative & visual overlay comparison across asynchronous hand streams |

---

## First-Party Dependency Graph

Arrows denote runtime package dependencies (`A ──> B` means `A` depends on `B`):

```text
wmdata-checks ───────────────────> wmdata-operator-support + Core + evophys-wmdata-qc
wmdata-operator-support ─────────> Core + evophys-wmdata-qc
evophys-wmdata-qc ───────────────> Core + wmdata-review-assets
wmdata-hand-review ──────────────> wmdata-review-assets
wmdata-reader (>=0.2) ───────────> Core (>=1.4.0)
wmdata-decontamination ──────────> Core (>=1.4.0)
wmdata-phystory ────────> Core (>=1.4.0)
wmdata-h2o (>=0.4) ──────────────> Core (>=1.4.0)
```

To install the atomic quality checks stack from a local checkout:

```bash
python -m pip install -e . \
  -e integrations/reviewers/assets -e integrations/reviewers/qc \
  -e operators/_shared -e operators/checks
wmdata-checks list
```

## Wheel vs. Source Checkout Boundary

- Each wheel packages its Python modules, declared console entry points, and in-package JSON/CUDA/font resources. Top-level helper scripts such as [`pipelines/annotate.py`](../pipelines/README.md) and `scripts/*.py` operate on a source checkout and are not installed into `site-packages`.
- Specification documents, raw source datasets, neural network checkpoints, and published WMData Dataset directories always remain external to Python wheels.
