# Package Anatomy

This is a non-normative structural map; [`standard/STANDARD.md`](../standard/STANDARD.md) is authoritative.
This page describes an immutable **WMData Dataset release**, not an installable Python wheel distribution (see [Python packages](python-packages.md)).

```text
wmdata/
├── dataset.json
├── meta/
│   ├── trajectories.parquet
│   ├── streams.parquet
│   ├── provenance.parquet
│   ├── files.parquet
│   └── extents.parquet
├── data/
│   ├── rgb/
│   ├── depth/                 # optional; depth/z_image@v1 Parquet
│   ├── camera_pose/
│   ├── camera_calibration/
│   ├── hand/                  # optional
│   │   ├── source/
│   │   └── derived/
│   ├── quality/               # optional
│   │   ├── <check_id>/        # atomic checks: timestamp_ns + one tri-state field
│   │   ├── motion_blur/
│   │   └── rgb_exception/
│   └── caption/               # optional; Central Registry schemas
│       └── <producer>/        # illustrative grouping
│           ├── segments-00000.parquet
│           ├── context-00000.parquet
│           └── key_events-00000.parquet
└── extensions/                # optional; Dataset-local Experimental Extensions
    ├── registry.json
    └── schemas/<namespace>/
```

These are the only permitted top-level entries. Raw source archives, execution receipts, scratch caches, and model-ready latent shards remain outside the published Dataset. Consumers resolve `files.relative_path` and Extent locators rather than assuming fixed subdirectory names under `data/`. See [Storage Profiles](storage.md) for RGB and Depth encoding details.

Every Trajectory requires RGB, corresponding camera pose, and valid registered camera calibration coverage. Hand, Depth, Quality, and Caption streams are optional at the Dataset Core level.

## Identity and Metadata Tables

`dataset.json` declares `dataset_id`, `dataset_version`, `wmdata_version="1.0"`, and an explicitly registered `storage_profile` (`wmdata_base_storage_v1` or `wmdata_depth_u16_mm_v1`).

| Table | Responsibility |
| :--- | :--- |
| `trajectories.parquet` | Recording/trajectory identities and readiness status within the Dataset. |
| `streams.parquet` | Each Stream's trajectory index, `schema_id`, sample count, timestamp origin, camera/pixel/side bindings, and `provenance_id`. |
| `provenance.parquet` | Origin (`native`, `exact_conversion`, `derived`, or historical `fitted`), input stream/object references, `method_id`, `code_version`, and `config_digest`. |
| `files.parquet` | Relative paths, storage/content types, byte sizes, SHA-256 checksums, and video stream headers. |
| `extents.parquet` | Logical sample ranges mapped to physical files, Parquet row groups, or per-frame video PTS + `video_timestamp_ns` arrays. |

Adding a new modality appends Streams, payload files, and catalog rows to these five tables without introducing new metadata tables.

## Source and Derived Streams

Source and derived results coexist as distinct Streams in the same catalog:
- Derived hand estimators emit `hand/landmarks21@v1` (and optionally `hand/wrist_pose@v1` or `hand/mano_wilor@v1`) for left and right hands with `origin="derived"` while preserving native source hand Streams alongside them.
- Motion blur uses `quality/motion_blur@v2` (`"true" / "false" / "unknown"`); historical `v1` Streams retain their original candidate-only semantics.
- Caption uses the central schemas `caption/segment@v1`, `caption/context@v1`, and `caption/key_event@v1` with independent nanosecond intervals/timestamps and explicit RGB Stream bindings (see [Caption tables](caption.md)).
- Atomic quality checks ([`wmdata-checks`](../operators/checks/README.md)) publish independent Dataset-local `evophys/quality/<check_id>@v1` Streams (`timestamp_ns` + one tri-state label), recording batch manifests and configurations under `extensions/checks/`. Downstream window filtering lives outside WMData in [`wmdata-select`](../integrations/selection/README.md).

| Layer | Objects | Invariant Meaning |
| :--- | :--- | :--- |
| **Core** | Dataset, Trajectory, Stream | Identity, independent timeline, schema, binding, provenance |
| **Central Schema Registry** | Immutable payload contracts | Representation, coordinate frame, unit, kinematic topology |
| **Registered Storage Profile** | File, Extent | Logical-to-physical mapping (Base or `uint16-mm` Depth) |
| **Experimental Extension** | Namespaced contract in `extensions/registry.json` | Dataset-local schema without central interoperability guarantee |

Key consequences:
- A physical File is not a Trajectory, and MP4 PTS is a physical frame locator rather than capture truth.
- RGB, Depth, camera pose, Hand, Quality, and Caption preserve independent asynchronous timestamps.
- Same-schema Streams must be selected explicitly by `stream_id` or `provenance`—never by taking the first directory or table match.
- Adding derived annotations publishes a new `dataset_version` while keeping existing releases immutable.

## Metadata Joins

```text
dataset.json
    │
    ▼
trajectories.trajectory_index
    │
    ▼
streams.trajectory_index
    ├── provenance_id ──> provenance.provenance_id
    └── stream_id ───────> extents.stream_id
                                │ file_id
                                ▼
                            files.file_id
```

Camera consumers match `camera_frame_id`; RGB, Depth, and calibration consumers match `camera_frame_id + pixel_domain_id` (`pinhole@v2` additionally permits depth-only pixel domains). Every Trajectory defines exactly one spatial reference frame `R`.

## Physical Content Summary

- **`rgb/frames@v1`**: Stored solely as `content_type = rgb_video`. Every video Extent starts on a random-access keyframe and carries equal-length `video_frame_pts` and `video_timestamp_ns` arrays.
- **`depth/z_image@v1`**: Logical `float32` optical-axis `Z` (meters) + `uint8` validity mask, stored either in Base `parquet_aligned_v1` or lossless millimetre `parquet_depth_u16_mm_v1`.
- **`camera_pose/pose9@v1`**, **registered calibrations**, **Hand schemas**, and **Caption tables**: Stored in `parquet_aligned_v1`, where each Extent owns exactly one complete Parquet row group.

Historical multi-column quality contracts remain readable without rewriting published Datasets, while new runs use [`wmdata-checks`](../operators/README.md) atomic check contracts.
