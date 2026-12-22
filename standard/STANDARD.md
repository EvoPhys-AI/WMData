# EvoPhys WMData Specification 1.3.0

## Core 1.0

A unified Canonical Preprocessed Dataset Protocol for **required RGB + `camera_pose` + `camera_calibration`, and optional `hand` / `depth`**.

| Field | Value |
|---|---|
| Status | Specification 1.3.0 / Core 1.0 Frozen |
| Specification date | 2026-10-22 |
| Core frozen date | 2026-08-31 |
| Core version | `wmdata_version = "1.0"` |
| Primary goal | Preserve source and derived Streams within a single Dataset, distinguished explicitly by schema, binding, and provenance; extend the central Registry additively with peer-level quality schemas |

This document is the normative definition of EvoPhys WMData Specification 1.3.0. In published Datasets, `wmdata_version` remains `"1.0"` and Core 1.0 remains Frozen. This revision does not alter existing Core fields or registered schema semantics. Revision 1.1.0 corrected the classification of `camera_calibration` from Optional to Required; 1.2.0 added optional optical-Z depth, its corresponding storage mapping, and `pinhole@v2` image binding; 1.3.0 registers an optional `uint16` millimeter Depth Storage Profile while leaving the Base contract and historical schema semantics unchanged. Machine-readable contracts reside in `../registry/` and `../src/wmdata_standard/contracts/` and MUST NOT alter the semantics defined in this document.

## 0. Executive Summary

The stable core of WMData is:

```text
Dataset
└── Trajectory
    └── Stream
        ├── modality
        ├── immutable schema_id
        ├── independent canonical timestamps
        ├── cross-stream binding
        └── coherent provenance_id
```

- Every Stream retains its own asynchronous timeline; the Canonical layer never permanently resamples or synchronizes RGB, camera pose, or hand streams onto a shared grid.
- Canonical Conversion is strictly responsible for identity, time, coordinate frames, representation, binding, and provenance.
- Alignment, sampling, cropping, relative pose computation, rasterization, latent encoding, and training-sample construction belong to downstream Model Adapters.
- The V1 Base Modality Profile requires RGB, camera pose, and camera calibration; hand is optional at the Dataset structural level, whether an absent hand stream is acceptable for a specific task MUST be determined by an explicit Task Acceptance Policy.
- Each trajectory has exactly one common reference frame `R`. Frame `R` MUST be right-handed, metric, and stable within the trajectory, without mandating a global forward/left/up convention or gravity alignment.
- The camera optical frame `C` is fixed as `+X` image-right, `+Y` image-down, and `+Z` optical-forward; `camera_pose/pose9@v1 = T_R_from_C`.
- Hand representations use a closed central Registry; Datasets MUST NOT define dataset-specific hand schemas.
- Camera calibration uses a model-specific closed Registry; free-form `camera_model` strings do not constitute a standard contract.
- Every formal conversion MUST complete a Source Capability Audit, Task Acceptance Policy, and Conversion Plan before execution; "Dataset optional" does not permit an Agent to omit a capability silently.
- Core 1.0 is a formal standard; the central Schema Registry MAY grow by adding new immutable `schema_id` entries without automatically bumping `wmdata_version=1.0`.
- Schema resolution spans two domains—Central and Dataset-local Experimental—and permits only deterministic lookup by `schema_id`, never directory scanning or payload-shape inference.
- Older Readers encountering a central schema added in a later Registry revision MUST distinguish `unsupported_by_reader` from `invalid_reference`.
- File and Extent mappings belong to the Base Storage Profile, not the Core Semantic Model.

## 1. Scope and Design Principles

### 1.1 Goals

WMData defines a long-lived, reusable canonical preprocessed Dataset layer situated between raw/source dataset processing and model-specific training-ready inputs:

- Once a source dataset undergoes dataset-specific Source Preparation and Canonical Conversion, downstream consumers do not need to revisit the raw dataset to interpret facts standardized in V1.
- The protocol prioritizes unambiguous implementation over universal modality coverage.
- Logical semantics are decoupled from physical storage: changes to resharding, video codecs, Parquet row-group sizing, or GOP structure MUST NOT alter trajectory or Stream semantics.
- Published Dataset versions are immutable; adding optional Streams or new modalities requires publishing a new `dataset_version` while reusing unchanged, conformant canonical Streams.

### 1.2 V1 Base Modality Profile

| Modality | Requirement | V1 semantic guarantee |
|---|---|---|
| `rgb` | Required | `rgb/frames@v1` |
| `depth` | Optional | `depth/z_image@v1`, optical-axis Z in meters |
| `camera_pose` | Required | `camera_pose/pose9@v1` |
| `hand` | Optional | Restricted to the Hand V1 Closed Registry |
| `camera_calibration` | Required | Restricted to the Camera Calibration Model Registry |

"Required / Optional / Experimental" describes Dataset structural conformance only, not data sufficiency for a specific downstream training task. Even though a Dataset without hand streams can be structurally conformant, an Agent MUST NOT infer from structural conformance alone that a task accepts missing hand data.

IMU, audio, gaze, body/object pose, robot action/state, and language are not standardized in V1. They MAY be carried via Experimental Extensions, without receiving WMData cross-dataset semantic interoperability guarantees.

### 1.3 Non-Goals

This specification does not define:

- raw Quality Gates, quality thresholds, filtering/rejection policies, or dataset-specific repair algorithms;
- source parsers, timestamp-repair heuristics, re-extraction pipelines, or conversion orchestration;
- model-specific temporal alignment, target/context windowing, cropping, relative pose encoding, rasterization, or VAE/latent extraction;
- a general-purpose robotics, SLAM, or raw sensor data standard;
- storage formats for conversion receipts, run logs, worker state, or failed execution attempts.

Normative keywords:

- **MUST / MUST NOT**: mandatory requirement or prohibition;
- **SHOULD / SHOULD NOT**: strong recommendation where exceptions require explicit justification;
- **MAY**: truly optional behavior.

## 2. Upstream/Downstream Responsibility Boundaries and Mandatory Preflight

```text
Raw / Source Dataset
        │
        ▼
① Raw Quality Gate                         [outside WMData]
        │
        ▼
② Dataset-specific Source Preparation      [outside WMData]
        │
        ▼
②A Mandatory Preflight                      [conversion protocol; outside Dataset]
   Source Capability Audit
        → Task Acceptance Policy
        → Conversion Plan
   requires_user_decision / blocked → STOP
        │
        ▼
③ Canonical Conversion                     [WMData]
   identity / time / coordinate / representation / binding / provenance
        │
        ▼
Published WMData Dataset
        │
        ▼
④ Model Adapter                            [outside WMData]
   alignment / sampling / crop / relative pose / raster / latent
```

Source Preparation MAY parse, select, or repair objective source errors that are backed by verifiable evidence; if samples are removed or replaced, the operation MUST remain traceable outside the Dataset. Genuine temporal gaps MUST NOT be compressed merely to fabricate apparent continuity.

Canonical Conversion MUST NOT delete or alter canonical truth based on subjective training-quality judgments. Model Adapters MUST NOT mutate published WMData packages in place.

### 2.1 Mandatory Source Capability Audit

Before creating any publishable candidate, every formal Canonical Conversion MUST produce a Source Capability Audit. The Audit exposes to the user or task what the source contains, what is missing, which semantics are resolved, and which capabilities would require derivation; it is not a quality score.

Every Audit MUST list at least `rgb`, `camera_pose`, `hand`, and `camera_calibration`, recording `absent` explicitly even when a modality does not exist anywhere in the source. It MUST also cover all capabilities explicitly requested by the task as well as any additional modalities or auxiliary streams discovered during Source Preparation.

Each audited capability MUST record the following fields:

| Field | Allowed content | Rule |
|---|---|---|
| `capability_id` | One of the four base tokens, a registered token, or a namespaced source capability | MUST |
| `source_availability` | `complete | partial | absent | unknown` | MUST; `absent` MUST NOT be conflated with `unresolved` |
| `coverage_summary` | Structured summary of trajectory/sample coverage | MUST when `complete` or `partial` |
| `semantic_status` | `resolved | partial | unresolved | not_applicable` | MUST |
| `source_representation` | Traceable source field, object, schema, or frame | MUST when present |
| `derivation_candidates` | Candidate estimators, fitting, or reconstruction methods and expected provenance; nullable | MUST report when known; reporting does not authorize execution |
| `planned_action` | `publish_registered | preserve_extension | derive | omit | undecided` | MUST |
| `target_contract` | Registered `schema_id` or namespaced extension contract; nullable | Conditional MUST |
| `decision_status` | `approved | requires_user_decision | blocked` | MUST |

### 2.2 Task Acceptance Policy

Once the Audit is complete, every conversion run MUST establish an explicit Task Acceptance Policy. The Policy MAY be supplied upfront by the user or requested from the user by the Agent based on the Audit, but the Agent MUST NOT infer task requirements from Dataset structural conformance.

| Requirement | Meaning | Completion rule |
|---|---|---|
| `required` | The current task requires this capability | MUST be published under an approved registered, extension, or derived contract; otherwise Task Acceptance FAILS |
| `preferred` | Desired, but conversion may proceed if absent | May proceed once confirmed by the user or task policy; absence MUST remain explicitly visible |
| `allowed_absent` | Explicitly permitted to be absent for the current task | Capability may be omitted; the Audit still retains the `absent` or `partial` facts |

A Task Acceptance Policy MUST NOT downgrade any Required modality of the Base Profile to optional or allowed-absent.

### 2.3 Conversion Plan and Preflight Gate

The Conversion Plan MUST reference every entry in the Audit and specify the planned action, target contract, provenance class, and task decision:

- When the source contains semantically resolved data that maps unambiguously to a registered Hand schema, the default action SHOULD be `publish_registered`; choosing `omit` MUST be explicitly justified and approved.
- When source calibration is semantically resolved and maps unambiguously to a registered model, the plan MUST choose `publish_registered`; missing or unsupported calibration models MUST be reported and MUST block publication of the affected scope. A namespaced Extension MAY preserve extra source metadata, but CANNOT substitute for Required registered calibration; new camera models SHOULD be proposed to the Standard layer.
- When a `required` capability is `absent`, `partial`, or `unresolved` and candidate fitting, estimation, or reconstruction methods exist, the Agent MAY only report those candidates and MUST NOT execute them without explicit authorization.
- Whenever any entry has `decision_status=requires_user_decision` or `blocked`, execution MUST STOP and MUST NOT create or promote a formal Dataset candidate.
- `Optional` or `Experimental` status never implies `planned_action=omit`; silent omission MUST NOT occur.

Recommended filenames for external run artifacts outside the Dataset are `source_capability_audit.json`, `acceptance_policy.json`, and `conversion_plan.json`. This specification freezes their required semantic fields without embedding them inside the Published Dataset.

## 3. Core Semantic Model

| Entity | Definition | Stability |
|---|---|---|
| Dataset | An immutable published collection of trajectories and streams | Uniquely identified by `dataset_id + dataset_version` |
| Trajectory | Stable logical identity of a complete recording or demonstration | Stable across resharding; SHOULD preserve ID across Dataset versions for the same source trajectory |
| Stream | Homogeneous asynchronous sequence of a single modality + schema under a trajectory | Stable within a `dataset_version`; coherent in schema, binding, and provenance |

Source segments, physical shards, and overlapping training slices do not automatically constitute separate Trajectories.

A Stream MUST be homogeneous with respect to modality, schema, binding, and provenance contract. Genuine temporal gaps do not violate homogeneity. If intervals originating from different sources or methods must be combined, they MUST either be published as separate Streams or merged into an explicit derived Stream referencing multiple source Streams.

## 4. Dataset Package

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
│   ├── depth/                 # optional; depth_image Parquet
│   ├── camera_pose/
│   ├── camera_calibration/
│   ├── hand/                  # optional
│   │   ├── source/
│   │   └── derived/
│   ├── caption/               # optional; interval/event caption Parquet
│   └── quality/               # optional
│       ├── motion_blur/
│       └── rgb_exception/
└── extensions/               # optional; experimental/auxiliary only
    ├── registry.json         # sole lookup entry point for dataset-local schemas
    └── schemas/<namespace>/  # local contract files
```

Standard registered schemas are defined centrally by the WMData Standard rather than duplicating `schemas/` inside every Dataset package. The top level of a published package MUST contain only `dataset.json`, `meta/`, `data/`, and an optional `extensions/` directory; `native/`, `lineage/`, `cache/`, `conversion_receipt.json`, and any other top-level objects belong outside the Dataset.

Subdirectories under `data/` serve exclusively for human-readable organization and storage pooling. Consumers MUST NOT infer schemas from `relative_path`, directory names, or filenames; protocol semantics are determined strictly by `streams.parquet.modality + schema_id` via deterministic Registry lookup.

New production releases use the layout above: source hand streams retain their actual registered schema and provenance under `data/hand/source/`, derived hand streams reside under `data/hand/derived/` (or estimator-specific subdirectories), and motion blur and RGB exception streams reside under `data/quality/motion_blur/` and `data/quality/rgb_exception/`, respectively. Each directory MAY contain multiple physical shards, with no fixed file-count requirement per Stream or Trajectory. Existing published Datasets are not migrated solely for directory reorganization.

## 5. Dataset Metadata

### 5.1 `dataset.json`

```json
{
  "wmdata_version": "1.0",
  "dataset_id": "synthetic-dataset",
  "dataset_version": "2026-08-v1",
  "storage_profile": "wmdata_base_storage_v1"
}
```

- `storage_profile` MUST select a registered Dataset-level profile—`wmdata_base_storage_v1` or `wmdata_depth_u16_mm_v1`—whose machine-readable entry point is `contracts/storage-profiles.json`. Consumers MUST select physical decoding behavior strictly from this explicit declaration and MUST NOT guess the profile from column dtypes or file paths.
- `wmdata_version` versions only the Core protocol, not the contents of the Schema Registry.
- `dataset_id + dataset_version` uniquely identifies one immutable release.
- `dataset_version` expresses release identity/version only; it MUST NOT encode trajectory identity, execution attempts, run status, storage profiles, or descriptive flags.
- `canonical_clock` and `default_units` MUST NOT appear: the canonical clock contract is locked globally by Core, and spatial units are locked individually by each registered schema.
- `schema_registry_version` MUST NOT appear: each immutable `schema_id` is the sole Registry source of truth.

### 5.2 `trajectories.parquet`

| Field | Requirement | Meaning |
|---|---|---|
| `trajectory_index` | MUST | Dataset-internal integer join key |
| `trajectory_id` | MUST | Stable external trajectory identity |
| `status` | MUST | `ready | partial | quarantine` |
| `source_recording_id` | MAY | Source recording identity |
| `parent_recording_id` | MAY | Higher-level parent session/recording identity |
| `participant_group_id` | MAY | Subject/scene grouping key for split isolation |

`trajectories.dataset_id` MUST NOT appear; package identity is specified uniquely by `dataset.json`.

### 5.3 `streams.parquet`

| Field | Requirement | Meaning |
|---|---|---|
| `stream_id` | MUST | Unique Stream identity within the `dataset_version` |
| `trajectory_index` | MUST | Owning Trajectory join key |
| `modality` | MUST | Modality token of the selected registered schema—current central tokens include `rgb`, `depth`, `camera_pose`, `hand`, `camera_calibration`, `quality`, and `caption`—or a namespaced extension token; the authoritative set is governed by the Registry |
| `schema_id` | MUST | Immutable semantic contract identifier |
| `sample_count` | MUST | Nonnegative logical sample count; when an optional modality is absent, the corresponding Stream SHOULD be omitted |
| `timestamp_origin` | MUST | Timestamp provenance class; see Section 6.2 |
| `provenance_id` | MUST | Foreign key into `provenance.parquet` |
| `camera_frame_id` | Conditional MUST | Camera object identity for RGB, depth, camera pose, and calibration |
| `pixel_domain_id` | RGB/depth/calibration MUST | Exact pixel-domain identity; the identifier itself carries no camera-model semantics |
| `side` | Hand MUST | `left | right` |

`streams.parquet` does not duplicate `representation_type`, `coordinate_schema_id`, `camera_frame_kind`, `world_anchor_camera_frame_id`, `reference_frame_id`, `origin`, `method_id`, or `source_refs`.

### 5.4 Opaque Identity Rule

All identity and reference fields MUST be treated as opaque identifiers. Consumers MUST NOT parse identifier strings to infer protocol semantics; resolution, cropping, camera model, coordinate conventions, or handedness/side MUST come from structured schema contracts and payload columns.

## 6. Identity, Time, and Additive Evolution

### 6.1 Canonical Clock

All canonical timestamps MUST be expressed in trajectory-relative nanoseconds with `trajectory_start = 0 ns`. An absolute wall-clock epoch MAY be recorded as an auxiliary anchor where supported, but MUST NOT be assumed across Datasets.

When source timestamps cannot be represented exactly as integer nanoseconds, the Conversion Plan MUST explicitly document the deterministic quantization rule and its precision bounds; Core 1.0 does not mandate a single rounding algorithm. Conversion MUST NOT fabricate temporal precision absent from the source and MUST NOT alter the logical ordering of samples.

### 6.2 `timestamp_origin`

| Value | Semantics |
|---|---|
| `sensor_capture` | Hardware capture clock directly mappable to the canonical clock |
| `synchronized_capture` | Capture timestamps mapped via a proven cross-device clock transformation |
| `container_pts` | Media container presentation timestamps; makes no claim of true sensor exposure time |
| `derived_cfr` | Uniformly spaced timestamps derived from ordered frames and nominal FPS |
| `trajectory_anchor` | Static or interval-scoped parameters taking effect from a canonical timestamp |

RGB, depth, and camera pose Streams MUST NOT use `trajectory_anchor`.

### 6.3 Independent Asynchronous Streams

```text
RGB:          t0  t1  t2  t3 ...
camera_pose:  c0  c1  c2  c3 c4 ...
hand:         h0      h1      h2 ...
```

The Canonical layer MUST NOT permanently resample streams onto the RGB timeline. Interpolation, nearest-neighbor matching, relative-pose construction, and alignment-failure handling belong strictly to downstream Views and Model Adapters.

### 6.4 Additive Evolution

Adding or modifying any canonical Stream—including annotations, model inference outputs, and post-processing streams—requires publishing a new immutable `dataset_version`. Unchanged Streams that remain conformant SHOULD be reused as-is, ideally via byte-for-byte payload reuse. A Stream requires reconstruction only when its own semantics change or when it is proven non-conformant.

Source and derived Streams MUST be registered independently across the five metadata tables within the same Dataset package without overwriting or silently mixing distinct provenances. Multiple Streams sharing the same schema, camera binding, or hand side are permitted when produced by distinct sources or methods; Consumers MUST select explicitly by `stream_id` or provenance and MUST NOT default to picking the first matching row when multiple Streams match. This specification does not use standalone Annotation Sets; existing historical releases are not retroactively migrated, and frozen in-flight jobs remain unaffected.

### 6.5 Core Version and Schema Registry

The central Schema Registry is an append-only, immutable-ID registry. Newly matured optional schemas receive fresh `schema_id` values; the payload fields, coordinate frames, units, transforms, and topology/frame semantics of every previously registered `schema_id` remain permanently immutable.

As long as Core contracts—Dataset/Trajectory/Stream structure, canonical time, binding, provenance, and conformance rules—do not undergo incompatible changes, adding entries to the central Registry MUST NOT bump `wmdata_version` and does not require reprocessing existing Datasets.

### 6.6 Specification Revision and `wmdata_version`

The Specification revision number is decoupled from a Dataset's `wmdata_version`. Specification revisions MAY version compatibility clarifications, packaging/lookup contracts, and tooling interfaces without changing the Core version; `dataset.json` in Datasets conforming to this revision continues to declare `wmdata_version="1.0"`.

Adding central Registry schemas, packaging Dataset-local Registries, and defining Reader forward-compatibility behavior MUST NOT trigger a `wmdata_version` bump provided existing Core contracts and registered schema semantics remain unchanged. `wmdata_version` is incremented only upon an incompatible change to the Core contract.

## 7. Provenance Contract

Provenance answers strictly one question: from what source inputs and by what method was this canonical Stream produced? It is neither a workflow DAG, a logging system, nor an execution replay trace.

| Field | Requirement | Meaning |
|---|---|---|
| `provenance_id` | MUST | Unique provenance identity within the Dataset |
| `origin` | MUST | `native | exact_conversion | fitted | derived` |
| `method_id` | MUST when `origin != native` | `<namespace>/<method>@<version>` |
| `source_refs[]` | MUST | List of fixed-schema reference structs |
| `code_version` | MUST when `fitted` or `derived` | Implementation version identifier |
| `config_digest` | Conditional MUST | Required whenever configuration affects `fitted` or `derived` outputs |

Starting with this specification revision, all newly generated fitting, inference, detection, reconstruction, and fusion outputs MUST set `origin=derived`. The value `fitted` is retained solely as a valid historical token without migrating or rewriting existing published Datasets. Specific algorithmic distinctions are expressed via `method_id`, `code_version`, `config_digest`, and `source_refs` rather than finer-grained `origin` enums.

Each `source_ref` struct has the fixed fields:

- `kind`;
- `namespace`;
- `object_id`;
- `checksum` (`MAY`).

The interpretation of `kind + namespace + object_id` MUST be clearly defined by the source system or Conversion Plan and sufficient to locate the referenced object stably; Core 1.0 does not freeze a closed `kind` enumeration, local Stream namespace conventions, dependency-graph semantics, or string grammars for `checksum` and `config_digest`.

`method_id` is an opaque identity; Consumers MUST NOT infer mathematical contracts solely from its string structure. V1 does not establish a central Method Registry.

In derived temporal WiLoR hand estimation pipelines, both left and right hands produce two separate representations by default: `hand/landmarks21@v1` (for example, `method_id=hand/wilor_landmarks@v1`) and `hand/wrist_pose@v1` (for example, `method_id=hand/wilor_temporal_wrist_pose@v1`). Both streams MUST truthfully record the actual WiLoR model/weights and inputs used, and their provenance `source_refs` MUST explicitly reference the actual RGB, camera pose, and calibration Streams rather than relying on directory names to imply camera dependencies.

V1 prohibits per-sample provenance. Every Stream references exactly one coherent `provenance_id`. Workflow definitions, shell commands, worker identifiers, retry counts, log paths, and intermediate scratch files are execution artifacts external to the Dataset.

## 8. V1 Base Modality Profile

| Modality | Requirement | Key semantics |
|---|---|---|
| RGB | Required | Bound to `camera_frame_id + pixel_domain_id` |
| depth | Optional | `depth/z_image@v1`, camera optical-axis Z, independent timeline and exact pixel domain |
| camera pose | Required | `camera_pose/pose9@v1`, sharing `camera_frame_id` with its target RGB stream |
| hand | Optional | Absence is structurally valid; zero-padding is prohibited; multiple approved representation/source Streams may coexist |
| camera calibration | Required | Uses a registered camera-model schema providing valid temporal coverage for every RGB camera/pixel domain |

Every RGB `camera_frame_id` MUST have a corresponding camera pose Stream; the target of any Base camera pose Stream MUST be a registered RGB or depth camera. Depth itself does not require a dedicated camera pose Stream unless lifted into `R`, which requires an evidence-backed `T_R_from_C`. Within every Trajectory, each RGB or non-empty depth `camera_frame_id + pixel_domain_id` pair MUST have a matching non-empty registered calibration Stream satisfying the effective-from temporal coverage rules of Section 9.3.1. Zero-sample Streams, empty directories, or calibration Streams containing only `fail` records do not satisfy Required Base Modality obligations.

## 9. Registered Schemas

Every `schema_id` in the central Registry MUST follow `<modality>/<representation>@vN`, where `modality` names the broad information category, `representation` names the canonical mathematical representation, and `@vN` versions that representation. Datasets MUST use the full hierarchical identifier; flat-ID aliases or implicit migration maps MUST NOT be introduced.

The slash separator serves strictly for naming categorization: all full `schema_id` entries in the Registry are flat peers with no parent-child schema hierarchy or inheritance. Tokens such as `hand` and `quality` are modality categories, not schemas in themselves.

### 9.0 Observation Validity and Null Payload

For every registered observation schema that defines `status = valid | fail`:

- When `status = valid`, all primary payload fields MUST be non-null, finite (for numeric types), and compliant with all shape, unit, and coordinate-frame invariants.
- When `status = fail`, all primary payload fields MUST be null; zero-filled arrays, `NaN` values, carry-forward values from previous frames, or arbitrary placeholder tensors MUST NOT be used.
- `fail_reason` SHOULD be a non-empty, concise, machine-aggregatable reason token when `status = fail`.
- Omitting an entire optional Stream and recording individual `fail` observations within a present Stream represent distinct facts and MUST NOT be conflated.

### 9.1 `rgb/frames@v1`

```text
frame_index
timestamp_ns

logical_frame:
  dtype         uint8
  shape         [H, W, 3]
  channel_order R, G, B
  value_range   [0, 255]
```

Physical RGB bytes are bound via File and Extent entries under the Base Storage Profile. The authoritative semantic timestamp is `rgb/frames@v1.timestamp_ns` (recorded via `extents.parquet.video_timestamp_ns`); MP4 container PTS values serve solely as physical seek/frame locators and MUST NOT be treated as true sensor capture timestamps.

### 9.1.1 `depth/z_image@v1`

An optional registered image modality with `spatial=false`, indicating a camera-local raster rather than 3D points already transformed into trajectory reference frame `R`. Its logical payload semantics are fixed as follows:

| Field | Arrow type | Contract |
|---|---|---|
| `timestamp_ns` | `int64` | Nonnegative and nondecreasing in logical sample order; duplicate timestamps are permitted |
| `depth_m` | nested list `float32` `[H, W]` | Optical-axis Z depth in meters; NOT Euclidean radial range, disparity, or raw uncalibrated device codes |
| `valid_mask` | nested list `uint8` `[H, W]` | Strictly `0` or `1`, matching the exact `[H, W]` shape of `depth_m` |
| `status` | `string` | `valid` or `fail` |
| `fail_reason` | nullable `string` | Null when `valid`; non-null and non-whitespace when `fail` |

For `status=valid`, both rasters MUST be non-null, rectangular, and free of internal nulls, with constant `H` and `W` across the Stream equal to the dimensions of the active bound calibration. Variable-size, fixed-size, and large Arrow list containers are permitted provided leaf types match strictly. Wherever `valid_mask == 1`, `depth_m` MUST be finite and strictly `> 0`; wherever `valid_mask == 0`, `depth_m` MUST be `0`. An all-zero `valid_mask` remains a validly decoded `status=valid` frame; when `status=fail`, both rasters MUST be null while `timestamp_ns` is preserved.

Every depth Stream MUST bind `camera_frame_id + pixel_domain_id`, and every sample timestamp MUST be covered by a valid effective-from calibration; depth Streams MUST NOT use `trajectory_anchor` and MUST NOT be implicitly resampled onto the RGB timeline. Given a valid unprojected camera ray `r` (`r.z > 0`) from the bound calibration, the camera-frame 3D point is `p_C = depth_m * r / r.z`; rays outside the valid domain of the calibration model MUST NOT be unprojected. Transforming `p_C` into `R`-space requires an independent, evidence-backed camera pose; fabricating poses or calibrations is strictly prohibited.

Under the Base Storage Profile, depth uses `content_type=depth_image` and `format_version=parquet_aligned_v1`; under the optional `wmdata_depth_u16_mm_v1` profile, physical columns decode to the identical logical payload above according to Section 12.3. Under both profiles, each Extent owns one complete Parquet row group. Streaming reads and writes in bounded row groups are recommended; row-group size is not part of the semantic contract. The reference Reader helper `wmdata_standard.depth.iter_depth_frames` yields Arrow-backed frames, and `--deep` validation additionally verifies cross-Extent timestamp ordering, raster dimensions, binding consistency, and calibration coverage.

Canonical normalization does not imply lossless preservation of every raw sensor artifact. Source physical quantity, unit/scale factor, invalid-pixel codes, timestamp origin, and pixel registration MUST be backed by verifiable source evidence; auxiliary confidence maps, raw sensor dtypes, vendor annotations, or raw byte payloads MAY be preserved via Dataset-local schemas and verified independently for native round-trip fidelity. Derived RGB-aligned depth, filtered depth, or reconstructed dense depth MUST be published as separate derived Streams with explicit provenance.

### 9.2 `camera_pose/pose9@v1`

```text
timestamp_ns
pose9       float32[9] = [tx, ty, tz, Q[:,0], Q[:,1]]
status      valid | fail
fail_reason optional

pose        T_R_from_C
p_R         Q_R_from_C · p_C + t_R_from_C
unit        meter
```

`C` is the fixed camera optical frame:

- `+X` = image right;
- `+Y` = image down;
- `+Z` = optical forward.

Each trajectory MUST have one and only one common reference frame `R`:

- right-handed;
- metric (meters);
- stable across the entire trajectory;
- agnostic to global forward/left/up conventions, requiring neither gravity alignment nor cross-trajectory coordinate alignment.

When the source already provides a right-handed, metric, trajectory-stable reference frame, the Converter SHOULD preserve that gauge directly. When the source frame is left-handed, non-metric, or split across distinct spatial reference frames for different streams, the Converter MUST define an explicit, evidence-backed `source → R` basis/scale/rigid transform and prove its correctness in the Conversion Semantic Audit.

Rotation6D orthonormal recovery:

```text
b1 = normalize(a1)
b2 = normalize(a2 - dot(b1, a2) b1)
b3 = cross(b1, b2)
Q  = [b1 b2 b3]
```

Degenerate (zero-norm or collinear) inputs are invalid. Small floating-point drift MAY be projected onto proper `SO(3)` only after source coordinate semantics have been proven; reflections (`det < 0`), incorrect basis permutations, or unknown W2C/C2W transform directions MUST NOT be masked by Gram-Schmidt normalization.

When `status=fail`, `pose9` MUST be null; when `status=valid`, `pose9` MUST be finite and recover a valid proper rotation.

### 9.3 Camera Calibration — Registered Model Registry

Camera calibration is a required registered modality. Each mature camera projection model uses its own immutable `schema_id`; calibration semantics MUST NOT rely on secondary interpretation of free-form `camera_model` strings.

| Schema ID | Semantic class |
|---|---|
| `camera_calibration/pinhole@v1` | Pinhole / zero-distortion perspective projection |
| `camera_calibration/pinhole@v2` | Identical pinhole mathematical model; permits binding to a registered RGB or depth image domain |
| `camera_calibration/opencv_radtan5@v1` | OpenCV 5-coefficient radial + tangential distortion |
| `camera_calibration/opencv_fisheye4@v1` | OpenCV equidistant fisheye with 4 distortion coefficients + `alpha`/skew |
| `camera_calibration/fisheye624@v1` | FisheyeRadTanThinPrism / Fisheye624 (6 radial, 2 tangential, 4 thin-prism coefficients) |
| `camera_calibration/double_sphere@v1` | Double-Sphere omnidirectional/wide-FOV projection (`fx`, `fy`, `cx`, `cy`, `xi`, `alpha` with `0 <= alpha <= 1`) |

#### 9.3.1 Common Contract

All registered camera calibration payloads share the following base fields:

```text
timestamp_ns  effective-from trajectory-relative nanoseconds
image_width   int32 > 0
image_height  int32 > 0
status        valid | fail
fail_reason   optional
```

Stream metadata MUST specify `modality=camera_calibration`, a registered `schema_id`, `camera_frame_id`, `pixel_domain_id`, `timestamp_origin`, and `provenance_id`. Static calibration MUST use `sample_count=1` and `timestamp_ns=0`, and SHOULD set `timestamp_origin=trajectory_anchor`; dynamic/online calibration uses independent asynchronous effective-from samples. Whether a calibration stream is static or dynamic MUST be proven from source evidence in the Conversion Semantic Audit.

Every canonical timestamp of every RGB or depth sample MUST have a valid active calibration within the same Trajectory sharing the exact `camera_frame_id + pixel_domain_id`. For static calibration, a single `timestamp_ns=0`, `status=valid` record covers the entire trajectory timeline; for dynamic calibration, the active calibration at an image timestamp `t` is the most recent effective-from record with `timestamp_ns <= t`, and its `status` MUST be `valid`. Consumers and validators MUST NOT skip over a `status=fail` record to fall back to an earlier valid record; neither timestamps preceding the first calibration record nor intervals governed by a `fail` record constitute valid calibration coverage.

Common pixel-coordinate convention: `u` increases image-right, `v` increases image-down, the center of the top-left pixel is `(0, 0)`, and `fx`, `fy`, `cx`, `cy` are expressed in pixels. Projection maps a 3D point `P_C = (X, Y, Z)` in the fixed camera optical frame `C` (`+X` right, `+Y` down, `+Z` forward) to pixel coordinates `(u, v)` in the bound `pixel_domain_id`; unprojection MUST return the inverse camera ray defined by that schema. In every calibration sample, `image_width` and `image_height` MUST equal the exact logical width and height of the bound image pixel domain; matching `pixel_domain_id` strings with mismatched dimensions do not constitute a valid binding.

The RGB-binding contract of historical `@v1` calibration schemas remains unchanged; a depth stream MAY share a `@v1` calibration binding only when it shares the exact `camera_frame_id + pixel_domain_id` of an actual RGB stream and source evidence proves co-registered pixel geometry. Depth-only pinhole pixel domains MUST use `camera_calibration/pinhole@v2`; unsupported distortion models MUST NOT be misrepresented as pinhole.

Resizing, cropping, rotation, mirroring, stereo rectification, or undistortion alters pixel geometry. An original calibration Stream MUST NOT remain bound to a transformed pixel domain; the transformed images require a distinct `pixel_domain_id`, a corresponding derived calibration Stream, and explicit provenance.

When `status=valid`, all model parameters MUST be non-null and finite with `fx > 0` and `fy > 0`; when `status=fail`, all model parameters MUST be null while `timestamp_ns`, `image_width`, `image_height`, and Stream pixel binding are retained.

#### 9.3.2 `camera_calibration/pinhole@v1`

Fields: `fx, fy, cx, cy` (all `float64`, in pixels).

```text
x = X / Z
y = Y / Z
u = fx * x + cx
v = fy * y + cy
```

Unprojection: `ray ∝ [(u - cx) / fx, (v - cy) / fy, 1]`. This schema asserts that the bound pixel domain is genuinely zero-distortion/rectified pinhole; a converter MUST NOT assume zero distortion merely because a source file exposes only an intrinsic matrix `K` while omitting distortion parameters.

`camera_calibration/pinhole@v2` uses the exact same fields and projection/unprojection equations, while allowing its binding target to be either a registered RGB or depth image domain as specified in Section 9.3.1.

#### 9.3.3 `camera_calibration/opencv_radtan5@v1`

Fields: `fx, fy, cx, cy` (pixels) and `k1, k2, k3, p1, p2` (dimensionless), all `float64`.

```text
x = X/Z; y = Y/Z; r2 = x*x + y*y
radial = 1 + k1*r2 + k2*r2^2 + k3*r2^3
xd = x*radial + 2*p1*x*y + p2*(r2 + 2*x*x)
yd = y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y
u = fx*xd + cx; v = fy*yd + cy
```

Unprojection is the mathematical inverse of the projection above and MAY be solved numerically. A source explicitly documented as 4-coefficient OpenCV radial-tangential distortion MAY be exact-converted by setting `k3 = 0`; rational (`k4..k6`), thin-prism, or tilted-sensor models MUST NOT be coerced into this schema.

#### 9.3.4 `camera_calibration/opencv_fisheye4@v1`

Fields: `fx, fy, cx, cy` (pixels) and `k1, k2, k3, k4, alpha` (dimensionless), all `float64`; `alpha` MUST NOT be omitted even when identically `0`.

```text
a = X/Z; b = Y/Z; r = sqrt(a*a + b*b); theta = atan(r)
theta_d = theta * (1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8)
if r > 0: x' = (theta_d/r)*a; y' = (theta_d/r)*b
else:     x' = 0;             y' = 0
u = fx*(x' + alpha*y') + cx
v = fy*y' + cy
```

Unprojection is the inverse of this OpenCV fisheye projection and MAY be solved numerically. The `4` in `fisheye4` denotes the four radial distortion coefficients `k1..k4` and does not permit omitting the skew parameter `alpha`.

#### 9.3.5 `camera_calibration/fisheye624@v1`

Fields: `fx, fy, cx, cy` (pixels) and `k0..k5, p0, p1, s0..s3` (dimensionless), all `float64`.

```text
theta = atan2(sqrt(X*X + Y*Y), Z); phi = atan2(Y, X)
r = theta + k0*theta^3 + k1*theta^5 + k2*theta^7
          + k3*theta^9 + k4*theta^11 + k5*theta^13
ur = r*cos(phi); vr = r*sin(phi); r2 = r*r
tx = p0*(2*ur*ur + r2) + 2*p1*ur*vr
ty = p1*(2*vr*vr + r2) + 2*p0*ur*vr
tpx = s0*r2 + s1*r2^2; tpy = s2*r2 + s3*r2^2
u = fx*(ur + tx + tpx) + cx
v = fy*(vr + ty + tpy) + cy
```

Unprojection is the inverse of the projection above and MAY use Newton-Raphson or an equivalent root-finding solver. When a source stores a single scalar focal length `f` under an explicit `fx = fy = f` contract, Canonical Conversion MUST expand `fx` and `fy` explicitly.

### 9.4 Hand V1 — Closed Representation Registry

Whenever `modality=hand`, `schema_id` MUST be selected from the closed Hand V1 Registry:

| Schema | Semantic class |
|---|---|
| `hand/landmarks21@v1` | Fixed 21-point 3D hand landmarks |
| `hand/joint_poses25@v1` | Fixed 25-joint complete 6DoF poses with local-frame semantics |
| `hand/wrist_pose@v1` | Standalone wrist 6DoF pose |
| `hand/mano@v1` | Full MANO parametric hand state (`flat_hand_mean=false`) |
| `hand/mano_flat_mean@v1` | Full MANO parametric hand state preserving the `flat_hand_mean=true` pose origin |
| `hand/mano_wilor@v1` | Reference-camera RGB-anchored WiLoR right-MANO fused surface and optional pre-gate per-camera observations (derived image-estimator stream; native asynchronous sensor streams continue to retain native capture timestamps under §6.3) |

For structured temporal text annotations (`modality=caption`), registered schemas in `registry/index.json` comprise `caption/segment@v1`, `caption/context@v1`, and `caption/key_event@v1` (see `docs/caption.md` and `registry/schemas/caption/`).

`hand/kinematic16@v1` is not a V1 registered schema; it remains a downstream Adapter representation or future Registry candidate.

Dataset converters MUST NOT invent dataset-specific hand schemas, and Experimental Extensions MUST NOT be used to bypass this closed Registry. Introducing a new canonical Hand representation requires allocating a new immutable `schema_id` in the central Registry.

All registered Hand schemas share the following conventions:

- `timestamp_ns`;
- `status = valid | fail`;
- `fail_reason` (optional);
- `side = left | right` recorded in `streams.parquet` metadata;
- numeric payload columns MUST be null whenever `status = fail`;
- absent hand streams or failed hand observations are valid and MUST NOT be replaced with all-zero `status=valid` payloads.

#### 9.4.1 `hand/landmarks21@v1`

```text
timestamp_ns
positions_ref float32[21,3]
status        valid | fail
fail_reason   optional
```

`positions_ref` is expressed in the trajectory reference frame `R` in meters, using the fixed landmark index order:

```text
0 wrist             1 thumb_cmc         2 thumb_mcp
3 thumb_ip          4 thumb_tip         5 index_mcp
6 index_pip         7 index_dip         8 index_tip
9 middle_mcp       10 middle_pip       11 middle_dip
12 middle_tip      13 ring_mcp         14 ring_pip
15 ring_dip        16 ring_tip         17 little_mcp
18 little_pip      19 little_dip       20 little_tip
```

Matching array shape `[21, 3]` alone does not justify direct mapping; landmark anatomical correspondence and index ordering MUST be verifiable from source documentation or code.

#### 9.4.2 `hand/joint_poses25@v1`

```text
timestamp_ns
joint_pose_ref float32[25,9]
status         valid | fail
fail_reason    optional
```

Each entry encodes `T_R_from_J` using the same `pose9` (`[tx, ty, tz, Q[:,0], Q[:,1]]`) convention as `camera_pose/pose9@v1`, with translations in meters and the fixed 25-joint ordering:

```text
0  wrist
1  thumb-metacarpal
2  thumb-phalanx-proximal
3  thumb-phalanx-distal
4  thumb-tip
5  index-finger-metacarpal
6  index-finger-phalanx-proximal
7  index-finger-phalanx-intermediate
8  index-finger-phalanx-distal
9  index-finger-tip
10 middle-finger-metacarpal
11 middle-finger-phalanx-proximal
12 middle-finger-phalanx-intermediate
13 middle-finger-phalanx-distal
14 middle-finger-tip
15 ring-finger-metacarpal
16 ring-finger-phalanx-proximal
17 ring-finger-phalanx-intermediate
18 ring-finger-phalanx-distal
19 ring-finger-tip
20 pinky-finger-metacarpal
21 pinky-finger-phalanx-proximal
22 pinky-finger-phalanx-intermediate
23 pinky-finger-phalanx-distal
24 pinky-finger-tip
```

Joint local-frame (`J`) contract:

- `-Y` points outward toward the palmar/skin exterior;
- `-Z` points distally along the corresponding bone away from the wrist;
- `+X` is uniquely determined by right-handedness;
- fingertip frames inherit the orientation of their distal phalanx;
- wrist `-Z` points distally from the wrist toward the center of the palm.

Sources providing only 3D joint positions or orientations with undocumented local joint axes MUST NOT be published under this schema.

#### 9.4.3 `hand/wrist_pose@v1`

```text
timestamp_ns
wrist_pose9 float32[9]
status      valid | fail
fail_reason optional

wrist_pose9 = T_R_from_H
H origin    = wrist joint center
H -Y        = palm/skin exterior
H -Z        = wrist → palm center
H +X        = right-handed completion
```

When a source explicitly defines its wrist coordinate axes, deterministic basis conversion MAY be applied; when the wrist frame is reconstructed from reliable palm/wrist landmark geometry, provenance MUST record `origin=derived`. When a source provides a wrist quaternion whose local `XYZ` axis conventions are undefined, converters MUST NOT guess the basis.

`hand/wrist_pose@v1` is an independent representation that MAY coexist alongside `hand/landmarks21@v1` or other hand Streams; combined wrist-plus-landmarks schemas MUST NOT be created.

#### 9.4.4 `hand/mano@v1`

```text
timestamp_ns
transl_ref           float32[3]
global_orient_ref    float32[3]      # axis-angle
hand_pose_axis_angle float32[15,3]   # full 45D; NOT PCA
betas                float32[10]
status               valid | fail
fail_reason          optional
```

`hand/mano@v1` represents the complete canonical MANO model-space state:

- Model-file semantics are fixed to the MANO v1.1 shape-space model; MANO v1.2 software implementations are compatible because the underlying model-file semantics are identical.
- `Stream.side=left` binds the MANO left-hand model and `side=right` binds the MANO right-hand model; mirroring the opposite-side model at consumption time is not mathematically equivalent.
- Canonical evaluation fixes `use_pca=false` and `flat_hand_mean=false`.
- `hand_pose_axis_angle` stores the full `15 × 3` non-PCA hand-pose parameters prior to adding the model-internal `pose_mean`; the mean MUST NOT be pre-added into this field. Its 15 rows correspond sequentially to non-root joint indices `1..15` in the selected model file's `kintree_table`.
- All axis-angle vectors are right-handed rotation vectors in radians; each row of `hand_pose_axis_angle` is the local relative joint rotation consumed by the selected MANO model, and `global_orient_ref` rotates the MANO root/model frame into `R`.
- Source PCA pose coefficients MUST be expanded deterministically into 45D using the fixed MANO PCA basis without pre-adding `hands_mean`.
- `betas` is fixed to the first 10 MANO shape coefficients.
- `global_orient_ref` orients the MANO root/model frame in `R`, and `transl_ref` is the metric translation (in meters) of that MANO model in `R`.
- Non-MANO sources MAY produce this schema only via explicit fitting/derivation (`origin=derived`) and MUST NOT spoof it using non-MANO tensors of matching shape.

#### 9.4.5 `hand/mano_flat_mean@v1`

```text
timestamp_ns
transl_ref           float32[3]
global_orient_ref    float32[3]      # axis-angle
hand_pose_axis_angle float32[15,3]   # full 45D; NOT PCA
betas                float32[10]
status               valid | fail
fail_reason          optional
```

`hand/mano_flat_mean@v1` shares the exact same payload field names, units, coordinate frames, left/right model bindings, MANO v1.1/v1.2 model-file semantics, joint ordering, and validity rules as `hand/mano@v1`, but uses a different zero-pose parameter origin. The two `schema_id` values MUST NOT be interchanged merely because their field layouts match:

- Canonical evaluation fixes `use_pca=false` and `flat_hand_mean=true`.
- `hand_pose_axis_angle` stores the full `15 × 3` non-PCA hand-pose parameters consumed directly by the selected MANO model when no internal `pose_mean` is added (i.e., zero pose corresponds to the flat-hand mean).
- Source PCA coefficients MAY be deterministically expanded to 45D under this schema only when the MANO model version, hand side, PCA basis components, coefficient ordering, and `flat_hand_mean=true` convention are all verifiably established; `hands_mean` MUST NOT be added.
- For the same side-matched MANO model, given a 45D hand pose `p_flat` under `hand/mano_flat_mean@v1`, exact conversion to `hand/mano@v1` follows `p_mano = p_flat - hands_mean`. Performing that conversion requires verifiable access to the exact side-specific `hands_mean` vector and MUST record `origin=exact_conversion`; when that asset is unavailable, converters SHOULD preserve `hand/mano_flat_mean@v1` rather than guessing or fitting the mean offset.
- Non-MANO sources MAY produce this schema only via explicit fitting/derivation (`origin=derived`) and MUST NOT spoof it using tensors of matching shape.

## 10. Camera Frame / Pixel Domain Binding

- The scope of `camera_frame_id` is per-trajectory: identical `(trajectory_index, camera_frame_id)` pairs denote the exact same logical camera optical frame.
- A `camera_pose` Stream MUST represent the pose of its bound optical `camera_frame_id`; rig, head, IMU, or device-body poses MUST NOT be published directly as RGB camera optical poses.
- When a source pose describes a frame distinct from the target RGB optical frame, the target camera pose MAY be produced as `origin=derived` only when the inter-frame extrinsic transform is verifiably known.
- `pixel_domain_id` serves strictly as an opaque binding key; pixel geometry MUST NOT be guessed from stream names, nominal resolutions, or file paths.
- Every registered calibration Stream MUST share `camera_frame_id + pixel_domain_id` with an image Stream permitted by its schema (`@v1`: RGB; `pinhole@v2`: RGB or depth), and its schema defines the exact pixel-to-camera-ray mathematics of that pixel domain.
- All standardized spatial Streams within the same trajectory MUST be expressed in the single shared reference frame `R`.

## 11. Alignment, Views, and Model Adapters

Canonical Dataset truth comprises solely each Stream's native canonical timestamps and payloads. RGB-aligned poses, nearest-neighbor or interpolated hand trajectories, window-relative poses, spatial crops, 2D hand projections/rasters, VAE latents, and packed model training samples are reconstructible downstream View/Adapter outputs and do not enter Dataset Core. Downstream temporal-alignment failures MUST NOT retroactively alter canonical Stream or observation validity status.

## 12. V1 Base Storage Profile

File and Extent tables define the logical-to-physical storage mapping and are separate from the Core Semantic Model.

### 12.1 `files.parquet`

| Field | Requirement | Meaning |
|---|---|---|
| `file_id` | MUST | Unique physical file identity within the `dataset_version` |
| `relative_path` | MUST | Dataset-root-relative path to the physical object |
| `storage_type` | MUST | `parquet | video | ...` |
| `content_type` | MUST | Compatible physical content type for the Stream's schema under the active registered Storage Profile—such as `rgb_video`, `depth_image`, `camera_pose`, `camera_calibration`, `wrist_pose`, `hand_*`, `quality/*`, `caption/*`, or a registered Extension content type; not an arbitrary free-form string |
| `format_version` | MUST | Registered physical container/layout version |
| `byte_size` | MUST | Exact byte length of the finalized physical object |
| `checksum` | MUST | Digest string formatted as `algorithm:value` |
| `video_codec` | Video MUST | Codec identifier |
| `video_width` / `video_height` | Video MUST | Coded frame dimensions |
| `video_pixel_format` | Video MUST | Decoded/stored video pixel format |
| `video_time_base_num` / `video_time_base_den` | Video MUST | Container stream time base rational (`num / den`) |
| `video_gop_size` | Video Conditional MUST when applicable | Maximum random-access keyframe interval of the finalized video object |

`video_spec_id` MUST NOT appear; compatibility across Streams sharing a physical video object is verified mechanically from the conditional video columns in `files.parquet`.

`rgb/frames@v1` is the sole RGB semantic Stream schema, and its pixel payload MUST be stored exclusively in physical files with `files.parquet.content_type = rgb_video`; publishing RGB pixel arrays inside Parquet tables is prohibited. Core 1.0 does not lock a single video `format_version` or single-vs-pooled file ownership policy.

When applicable, `video_gop_size` MUST be a positive integer expressing the GOP random-access bound under the selected video format/publication contract; Core 1.0 does not mandate a single global GOP constant across all profiles.

Logical RGB frame semantics are fixed by `rgb/frames@v1` as `uint8 RGB [H, W, 3]`, while physical codec, pixel format, container time base, and any applicable GOP bound MUST be declared truthfully in `files.parquet`. Core 1.0 does not mandate transcoding vs. stream-copying, multi-trajectory video concatenation, full-stream decode checks beyond profile requirements, or colorimetric transfer metadata; those choices belong to the Conversion Plan or specialized storage profiles.

### 12.2 `extents.parquet`

| Field | Requirement | Meaning |
|---|---|---|
| `stream_id` | MUST | Target logical Stream |
| `logical_sample_start` | MUST | Zero-based starting logical sample index of this Extent |
| `logical_sample_count` | MUST | Number of contiguous logical samples covered by this Extent |
| `file_id` | MUST | Backing physical File in `files.parquet` |
| `row_group_id` | Parquet MUST | Zero-based Parquet row-group locator |
| `row_offset_in_group` | Packed profile only | MUST be null under the Base aligned profile (`parquet_aligned_v1`) |
| `video_pts_start` | Video MUST | Random-access seek PTS locator in container `time_base` units |
| `video_frame_pts` | Video MUST | Per-frame container PTS array ordered by logical sample index; length MUST equal `logical_sample_count` |
| `video_timestamp_ns` | Video MUST | Co-indexed canonical `timestamp_ns` array; length MUST equal `logical_sample_count` |

Under the default `parquet_aligned_v1` layout:

- Physical Parquet files are pooled by compatible `content_type` and schema;
- Multiple trajectories MAY share a physical Parquet file;
- Each Extent exclusively owns one complete Parquet row group;
- Logical sample coverage across Extents of a Stream MUST partition `[0, Stream.sample_count)` contiguously with zero gaps and zero overlaps.

A Stream with `sample_count=0` declares neither File nor Extent rows.

Every Video Extent MUST begin at a random-access keyframe, and `video_pts_start` MUST equal `video_frame_pts[0]`. Entry `video_frame_pts[i]` locates the `i`-th decoded frame of the Extent, while `video_timestamp_ns[i]` provides its authoritative canonical `rgb/frames@v1.timestamp_ns`. Logical `frame_index` equals `logical_sample_start + i`. Container PTS values serve strictly for physical frame addressing and MUST NOT substitute for the co-indexed canonical `timestamp_ns`. Video file-pooling and frame-mapping strategies MUST be specified explicitly in the Conversion Plan while preserving gap-free, overlap-free logical sample coverage.

### 12.3 Optional `uint16` Millimeter Depth Storage Profile

`wmdata_depth_u16_mm_v1` is a separately registered Dataset-level Storage Profile. The Base Profile machine-readable contract `storage-profile.json` remains unchanged; the new contract is defined in `storage-profile-depth-u16-mm.json` and registered in `storage-profiles.json`. This profile alters only the physical Parquet column encoding of Depth while leaving Core 1.0 and the logical semantics of `depth/z_image@v1` completely unchanged:

- The Dataset MUST declare `"storage_profile": "wmdata_depth_u16_mm_v1"` in `dataset.json`.
- Every Depth File MUST declare `storage_type=parquet`, `content_type=depth_image`, and `format_version=parquet_depth_u16_mm_v1`; mixing Base `float32` Depth Parquet files within a `wmdata_depth_u16_mm_v1` Dataset is prohibited.
- Physical Parquet columns are `timestamp_ns: int64`, `depth_mm: list<list<uint16>>`, `valid_mask: list<list<uint8>>`, `status: string`, and `fail_reason: nullable string`. Rasters MUST be rectangular, free of internal nulls, identically shaped, and constant in `[H, W]` across the Stream.
- `valid_mask` MUST be stored explicitly using only `0` and `1`. Wherever `valid_mask == 1`, the integer `depth_mm` code MUST be strictly `> 0`; wherever `valid_mask == 0`, the code MUST be `0`. An all-zero `valid_mask` is permitted as a `status=valid` frame. On `status=fail` frames, both rasters MUST be null and `fail_reason` MUST be non-empty.
- Readers MUST cast `depth_mm` codes to `float32` prior to `float32` division: `depth_m = float32(code) / float32(1000)`. Substituting alternative scale factors or intermediate dtypes is prohibited.
- Producers MUST possess verifiable source evidence that raw depth originates as exact `uint16` millimeter codes; quantizing arbitrary `float32` depth sources into `uint16` millimeters to claim conformance with this profile is prohibited. Once decoded, the logical payload MUST satisfy all `depth/z_image@v1` invariants.
- Canonical timestamps, observation status semantics, camera/pixel-domain bindings, calibration coverage requirements, and full-row-group Extent ownership rules remain identical to the Base Profile. All non-depth `content_type` files continue using their standard Base physical format versions.
- Migrating an existing Dataset to `wmdata_depth_u16_mm_v1` MUST publish a new immutable `dataset_version` while leaving prior Dataset releases intact. Dataset conversions (for example, `H2O`) MUST also target a fresh `output-root` and MUST NOT skip or reuse existing output shards across different storage profiles.

Minimum reference implementation versions for this profile are Core package `1.4.0` and Reader `0.2.0` (Reader `0.1` does not support `wmdata_depth_u16_mm_v1`). Parquet compression level, byte-stream-split encoding, and row-group sizing remain implementation parameters outside Core semantics.

## 13. Experimental Extension Mechanism

The Experimental Extension mechanism addresses cases where a Dataset package needs to carry a modality or auxiliary representation not yet standardized in V1:

- Modalities and representations already covered by the central Registry MUST use their approved central `schema_id` and MUST NOT be bypassed via namespaced extensions.
- Unstandardized new modalities, auxiliary metadata, or explicitly approved preservation of unsupported source representations MAY be carried as Dataset-local Experimental Extensions.
- When data belongs conceptually to a centrally standardized modality family but uses an unregistered representation (where permitted outside closed registries), the Extension MUST use a namespaced modality token and MUST NOT claim WMData central interoperability.
- Generic Readers MAY ignore unrecognized Experimental Extensions without failing Core conformance; deep payload validation of an Extension is the responsibility of its namespaced contract and toolchain.

### 13.1 Registry Resolution Domains

| Resolution domain | `schema_id` grammar | Lookup source | Interoperability |
|---|---|---|---|
| Central Registry | `<modality>/<representation>@vN` | Standard repository `registry/index.json` | Full WMData cross-dataset interoperability |
| Dataset-local Experimental | `<namespace>/<modality>/<representation>@vN` | Dataset `extensions/registry.json` | Scoped to that local contract only; no cross-dataset guarantee |

Both domains permit strictly deterministic lookup by exact `schema_id`. Readers MUST NOT scan directories, parse filenames, or inspect payload shapes to guess a schema. Dataset-local `modality` values in `streams.parquet` MUST use a namespaced token (for example, `custom_source.quality`), and the `wmdata` namespace is reserved exclusively for the central Standard. Dataset-local contracts MUST NOT reuse, shadow, or redefine any central `schema_id`.

### 13.2 Central Registry Repository Packaging

The central Registry resides in the WMData Standard repository and is not copied into individual Datasets. Its sole machine-readable entry point is:

```text
registry/
├── index.json
└── schemas/
    ├── rgb/
    ├── camera_pose/
    ├── camera_calibration/
    ├── hand/
    ├── quality/
    └── ...
```

Every `schema_id` in `registry/index.json` MUST be unique and map to an immutable JSON contract file. Existing `schema_id` contract paths and semantics MUST remain immutable; new schemas are added strictly by appending fresh IDs. Under `wmdata_base_storage_v1`, a new central schema completes registration only after a compatible `content_type` mapping has also been added to the Storage Profile contract; a Schema Registry entry alone cannot substitute for logical-to-physical storage mapping.

### 13.3 Dataset-Local Registry Packaging Contract

Whenever at least one Stream in a Dataset uses a Dataset-local schema, the Dataset Root MUST include `extensions/registry.json` as the sole lookup entry point for local schema definitions:

```text
extensions/
├── registry.json
└── schemas/<namespace>/<contract-file>.json
```

Experimental Stream payloads are still located via `files.parquet` and `extents.parquet` and MAY reside under `extensions/` or another path permitted by the Storage Profile; file paths carry no schema semantics.

| `registry.json` field | Requirement | Meaning |
|---|---|---|
| `registry_format` | MUST | `"wmdata_dataset_local_registry@v1"` |
| `schemas[].schema_id` | MUST | Full namespaced local `schema_id`; unique across `registry.json` |
| `schemas[].modality` | MUST | Exact match with the corresponding Stream's namespaced `modality` |
| `schemas[].contract_path` | MUST | JSON path relative to `extensions/`; MUST NOT be absolute or contain `..` |

```json
{
  "registry_format": "wmdata_dataset_local_registry@v1",
  "schemas": [{
    "schema_id": "custom_source/body/joints@v1",
    "modality": "custom_source.body",
    "contract_path": "schemas/custom_source/body/joints@v1.json"
  }]
}
```

Each local contract file MUST be valid JSON that self-declares the exact `schema_id` and `modality` matching its `registry.json` entry and specifies sample/payload layout, timestamp/binding/validity semantics, and extension-specific validation rules. Core 1.0 does not mandate a single meta-schema DSL across all local contracts. A missing `extensions/registry.json`, missing entry, `modality` mismatch, broken `contract_path`, or mismatched contract self-declaration MUST be reported as `invalid_reference`.

### 13.4 Lookup and Reader Forward Compatibility

Readers and Validators MUST resolve each Stream's `schema_id` in the following exact order:

1. Look up `schema_id` in the active Central Registry (`registry/index.json`).
2. If not found and the Stream uses a namespaced local `modality` and `schema_id`, look up `schema_id` in the Dataset's `extensions/registry.json`.
3. Upon a local match, read exclusively the target `contract_path` declared by that entry without scanning any other directories.
4. If still unresolved, classify the outcome strictly between `unsupported_by_reader` and `invalid_reference`.

When an older Reader encounters a syntactically valid central `schema_id` added in a newer Central Registry revision, it MAY continue reading Dataset Core metadata and all supported Streams while marking the unrecognized Stream as `unsupported_by_reader / conformance_unvalidated`, rather than rejecting the entire Dataset outright. Syntactic conformance to central ID grammar alone does not prove that the ID is actually registered in a newer Central Registry; therefore, `conformance_unvalidated` does not constitute a full conformance PASS. Producers and Consumers MUST validate against the latest Central Registry before claiming full conformance. A schema reference is classified as `invalid_reference` only when the latest authoritative Central Registry still lacks that central ID or when self-contained Dataset-local lookup fails.

Readers MUST NOT assume that every `wmdata_version=1.0` Dataset contains every schema currently present in the Central Registry; they MUST enumerate actual capabilities from `streams.parquet` and evaluate task sufficiency against the Task Acceptance Policy.

### 13.5 Dataset-Local to Central Promotion

When a Dataset-local schema matures and is promoted into the Central Registry, it MUST be assigned a new central `schema_id`. Tools MUST NOT introduce aliases that silently reinterpret legacy local IDs as central IDs, nor modify already-published Datasets in place. Existing Datasets retain their original `dataset_version`, local `schema_id`, and `extensions/registry.json`.

Adopting the newly promoted central `schema_id` requires publishing a new immutable `dataset_version`. Physical payload files MAY be reused byte-for-byte only when a Conversion Semantic Audit proves exact equivalence between the local and central contracts across payload layout, units, coordinate frames, timestamps, bindings, and validity rules; otherwise, payloads MUST be explicitly converted with truthful provenance.

## 14. Conformance Validation

### 14.1 Package Validator MUST Check

- Dataset, Trajectory, and Stream identity uniqueness, foreign-key integrity, and opaque-ID rules;
- Resolution of central schemas via `registry/index.json` and Dataset-local schemas via `extensions/registry.json` to self-consistent JSON contracts, ensuring local registries never shadow central schemas;
- Compatibility between registered `schema_id` and `streams.parquet.modality`;
- Forward-compatible reporting of `unsupported_by_reader / conformance_unvalidated` (rather than immediate whole-package failure) when an older Reader encounters a valid central `schema_id` grammar not present in its bundled Registry snapshot;
- Canonical timestamp monotonicity/nonnegativity, plus `status` and payload shape/nullability invariants for all supported registered schemas (while delegating deep validation of Dataset-local payloads to extension-specific toolchains);
- RGB and `camera_pose` `camera_frame_id` bindings;
- Finite `pose9` values and Rotation6D proper-rotation (`SO(3)`) numerical invariants for `camera_pose/pose9@v1`;
- Registered `camera_calibration` schema compliance, `float64` parameter types, positive image dimensions matching the exact dimensions of the bound image pixel domain, `fx > 0` and `fy > 0`, `valid`/`fail` parameter nullability, non-empty calibration streams for every bound camera/pixel domain, and complete effective-from temporal coverage;
- Registered Hand schema fields, logical dtypes/shapes, and strict payload nullability on `status=fail` (flagging all-zero `status=valid` observations as suspicious warnings for Conversion Semantic Audit adjudication);
- Stream-level coherent `provenance_id` integrity and absence of per-sample provenance;
- File/Extent logical sample coverage and `content_type` / `schema_id` / `storage_profile` compatibility;
- Full-row-group Parquet Extent ownership under aligned profiles;
- Physical file `byte_size` and `checksum` integrity;
- Video codec, dimensions, pixel format, container time base, any declared `video_gop_size` bound, PTS frame locators, and random-access keyframe Extent starts.

A Package Validator can verify only the self-contained structure, declarations, bindings, and numerical invariants of a published package. While a `schema_id` declares the intended units, coordinate frame, topology, and transform direction of a payload, no post-hoc package checker can prove from canonical numbers alone that the converter faithfully transformed the raw source according to those semantics. Source handedness, metric scale, basis orientation, W2C vs. C2W transform direction, optical camera vs. rig extrinsics, and Hand landmark/joint local-frame correspondence MUST be proven by the Conversion Semantic Audit.

### 14.2 Conversion Semantic Audit MUST Check

Prior to publication, an independent Conversion Semantic Audit MUST verify—against authoritative source evidence, conversion code/receipts, and recorded provenance—all of the following:

- source coordinate-system handedness;
- world-to-camera (W2C) vs. camera-to-world (C2W) transform convention;
- reference-frame temporal stability and metric scale (meters);
- optical-camera vs. rig/head/body frame binding;
- explicit `source → R` basis, scale, and rigid-body transform;
- unification of multi-space source streams into the single trajectory reference frame `R`;
- source camera distortion model, pixel-center convention, image resize/crop/rectification history, and exact mapping to the target registered calibration schema;
- Hand landmark topology, joint ordering, and local-frame axis compatibility;
- accurate `native | exact_conversion | fitted | derived` provenance origin classification;
- presence and determinism of `config_digest` whenever configuration parameters affect `fitted` or `derived` outputs.

Whenever any semantic property above cannot be established reliably from objective evidence, the converter MUST NOT guess and MUST halt publication of the affected Stream. Audit records remain external artifacts outside the published Dataset, whereas the published Dataset retains compact `provenance.parquet` and `source_refs`.

### 14.3 Conversion Completion / Task Acceptance Gate

Before declaring a conversion run completed or task-accepted, verification MUST confirm that:

- the Source Capability Audit covers at least the four base capabilities (`rgb`, `camera_pose`, `hand`, `camera_calibration`) plus all task-relevant and source-discovered capabilities;
- every audited capability is assigned an explicit `required | preferred | allowed_absent` disposition in the Task Acceptance Policy;
- the Conversion Plan closes one-to-one against the Audit and Policy, and the actually published Streams match the approved `planned_action` entries;
- every `omit` action on a source-present capability has explicit approval, and every `derive` action has explicit authorization;
- every `required` capability satisfies its approved target contract with zero remaining `requires_user_decision` or `blocked` items;
- Package Core Conformance and Task Acceptance are reported separately, never using "WMData conformant" to mask missing task-required capabilities.

### 14.4 Validation Exit Contract

- exit `0`: zero conformance errors at the requested validation tier;
- exit `1`: one or more conformance errors detected;
- warnings do not alter the exit code;
- `--deep` MUST actually execute all requested physical object, Parquet payload, and video stream checks applicable to the package contents; if required runtime decoding dependencies (such as Parquet or video decoders) are unavailable, `--deep` MUST fail rather than returning an unverified PASS.

## 15. Conversion Execution Rules

Normative precedence in case of conflict:

1. Core Standard;
2. Registered schema contracts;
3. Base / registered Storage Profile contracts;
4. Dataset-specific approved Conversion Plan;
5. Implementation choices.

Before executing a formal conversion, an Agent MUST present a concise summary of the Source Capability Audit, Task Acceptance Policy, and Conversion Plan covering at least RGB, camera pose, Hand, and camera calibration—explicitly stating `source_availability`, `semantic_status`, `planned_action`, `target_contract`, and `decision_status`. `absent`, `unresolved`, and `omit` represent three distinct states and MUST be reported distinctly.

Any item with `decision_status=requires_user_decision` MUST trigger an immediate STOP for the affected scope. An Agent MUST NOT automatically run WiLoR, MANO fitting, calibration re-estimation, SLAM/SfM reconstruction, or any other estimator that fabricates derived canonical facts unless explicitly authorized by the Task Acceptance Policy and the user.

Default execution rules:

- Stop whenever coordinate frames, transform directions, timestamps, or local-frame axes lack verifiable source evidence.
- Unify all spatial camera and hand Streams of a trajectory into its single common reference frame `R`.
- Never guess source handedness, W2C vs. C2W direction, metric scale, camera extrinsics, `source → R` basis transforms, or Hand local axes from field names, visual plausibility alone, value distributions, or tensor shapes.
- Never publish `hand/wrist_pose@v1` or `hand/joint_poses25@v1` when a source supplies quaternions without documented local joint axes.
- Never label `fitted` or `derived` outputs as `native`.
- Never silently merge observations from distinct provenances into a single Stream.
- Never silently omit source-present hand data merely because `hand` is structurally Optional in the Base Modality Profile.
- Never publish affected image scopes when calibration is missing or lacks complete valid temporal coverage; never substitute heuristic default focal lengths, misrepresent distorted images as `pinhole`, or run unapproved auto-calibration. Authorized estimated calibrations MUST record `origin=derived`.
- When a source hand representation cannot be faithfully expressed by any schema in the Hand V1 Closed Registry, halt Dataset-side hand publication and escalate a schema proposal to the Standard layer.
- Resolve Dataset-local schemas exclusively via `extensions/registry.json`, never by inferring contracts from directory trees, filenames, identifier strings, or tensor shapes.
- Report `unsupported_by_reader` when encountering a valid central schema newer than the active Reader/Validator, clearly distinguishing "tooling upgrade required" from "invalid Dataset schema reference".
- When adopting a newly promoted central schema in place of a historical Dataset-local schema, publish a new immutable `dataset_version` and reuse payload bytes only when full semantic equivalence is proven.

## 16. Derived Streams and Out-of-Dataset Artifacts

| Object | Why kept outside the Dataset |
|---|---|
| Conversion receipt | Describes a single execution attempt; one immutable release candidate may undergo multiple retries before publication |
| Run logs, shell commands, worker state | Operational and debugging telemetry that does not alter Dataset semantics |
| Raw / native source dataset | Managed by the upstream source archive; WMData links back via compact `source_refs` |
| Source Capability Audit / Task Acceptance Policy / Conversion Plan | Run-level preflight and governance evidence rather than canonical Dataset truth |
| Threshold configs, run-level aggregate metrics, task filtering decisions | Method configuration or downstream Consumer/Task policy rather than canonical Stream observations |
| Alignment caches and Model Adapter outputs | Deterministically reconstructible from canonical Streams plus downstream Adapter policy |

### 16.1 Single Unified Dataset

Authorized annotations, model-inference outputs, and post-processed signals are first-class Streams residing within the same single Dataset package—sharing `dataset.json`, the five `meta/*.parquet` catalog tables, and standard File/Extent storage mappings. Source and derived Streams coexist side by side with unique `stream_id` values across the Dataset; separate `base/`, `annotations/`, or `annotation-set.json` production layouts are retired.

Newly added derived Streams MUST obey all timestamp, coordinate-frame, binding, and validity invariants of their target `schema_id` and receive no exemption from conformance validation by virtue of being `derived`. Intermediate model activations, execution logs, and downstream training shards remain outside the Dataset.

### 16.2 Hand and Quality

Derived hand estimation pipelines produce left- and right-hand `hand/landmarks21@v1` and `hand/wrist_pose@v1` Streams by default, using distinct `method_id` identifiers for each representation and expressing all coordinates in the trajectory reference frame `R` in meters. Source hand Streams retain their native/converted registered schema and provenance. Estimator method names do not define additional hand schemas.

Motion-blur detection uses the central `quality/motion_blur@v2` schema (with historical `@v1` remaining valid for existing releases), recording `true | false | unknown` at the exact per-frame canonical timestamps of its target RGB Stream while binding the exact same `camera_frame_id` and `pixel_domain_id`. `unknown` is semantically distinct from `false`: `@v2` records `false` within valid gating-input coverage intervals where no candidate blur window is triggered, whereas `@v1` retains its original evaluation semantics. Neither version stores a continuous scalar blur score. Future quality signals are added to the central Registry as independent peer schemas only when needed, without pre-registering empty placeholder schemas.

RGB visual anomaly detection uses the central `quality/rgb_exception@v1` schema, likewise bound frame-by-frame to a target RGB Stream's timestamps, `camera_frame_id`, and `pixel_domain_id`. It records three payload columns: `near_black_exception`, `near_white_exception`, and `color_stripe_exception`. Each column takes values in `true | false | unknown`, where `unknown` indicates that automated heuristic screening alone cannot reach a definitive verdict and flags the frame for downstream semantic-model review.

### 16.3 Versioning and Stream Selection

Adding or updating any derived Stream requires publishing a new immutable `dataset_version`; prior versions remain immutable, and unchanged conformant payloads SHOULD be reused. Every derived Stream MUST record its upstream `source_refs`, `method_id`, `code_version`, and (when applicable) `config_digest`. Downstream Consumers and Model Adapters MUST select target Streams or provenances explicitly, reporting ambiguity when multiple Streams match an underspecified query rather than implicitly picking the "latest", taking the first row, or shadowing source Streams. Whenever a task-required Stream is absent, uses an unresolvable schema, or has broken bindings/references, Task Acceptance MUST fail closed.

## 17. Governance

- WMData Core 1.0 is a frozen formal standard.
- The current specification text is Specification 1.3.0, while conforming Datasets continue to declare `wmdata_version="1.0"`.
- The semantics of every already-registered `schema_id` are permanently immutable.
- Internal contradictions in Core prose, if discovered, are resolved via narrow errata; adding new modalities MUST NOT be used as a pretext to reopen frozen Core contracts.
- New modalities and candidate representations are incubated first via Dataset-local Experimental Extensions and MAY be promoted into the central Registry once mature.
- `wmdata_version` is incremented only when Core entity structure, mandatory metadata fields, canonical time, cross-stream binding, provenance, or conformance contracts undergo a backward-incompatible change.

## Appendix A. One-Page Architecture Overview

```text
Raw Quality Gate                         [outside]
        ↓
Dataset-specific Source Preparation      [outside]
        ↓
Mandatory Preflight                      [conversion protocol; outside Dataset]
Source Capability Audit → Task Acceptance Policy → Conversion Plan
requires_user_decision / blocked → STOP
        ↓ approved
WMData Canonical Conversion              [CORE]
Dataset → Trajectory → Stream
time / binding / provenance / trajectory reference R
        │
        ├── Base Storage Profile: File / Extent / Parquet / Video
        ├── Central Schema Registry: immutable schema_id, append-only growth
        └── Experimental Extension: pass-through / incubation
        ↓
Published WMData Dataset
        │   source + derived Streams / one metadata catalog
        ↓
Model Adapter                            [outside]
alignment / relative pose / sampling / crop / latent
```

## Appendix B. External Semantic Anchors (Non-Runtime)

The following external ecosystems serve solely as conceptual design anchors; because this specification restates all runtime mathematical contracts directly, Consumers MUST NOT depend on external documentation at runtime to interpret WMData payloads:

- **21-point hand landmark topology**: MediaPipe `HandLandmark` ecosystem;
- **25-joint hand topology and local joint frames**: WebXR Hand Input ecosystem;
- **Parametric hand mesh/pose model**: MANO ecosystem;
- **Camera calibration projection models**: OpenCV pinhole / radial-tangential / fisheye and Project Aria `Fisheye624` (`FisheyeRadTanThinPrism`) ecosystems, with all runtime projection laws frozen directly in the registered schemas.
