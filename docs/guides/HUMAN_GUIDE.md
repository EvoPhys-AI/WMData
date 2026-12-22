# WMData Human Guide

WMData is a unified Canonical Dataset Standard for large-scale World Model data processing. The current specification revision is **Specification 1.3.0**, while the Core protocol identifier inside published Datasets remains `wmdata_version="1.0"`: specification revisions may introduce backward-compatible clarifications and optional additions, whereas `wmdata_version` is incremented only when the Core contract changes incompatibly.

Its goal is not to unify the raw capture formats of every Source Dataset, but to establish a stable data contract:

> **Parse each Source Dataset once; downstream training and evaluation systems only consume WMData.**

This guide helps human readers quickly build an accurate mental model and understand key architectural decisions. It is non-normative: exact `MUST` requirements and schema contracts are governed by [`STANDARD.md`](../../standard/STANDARD.md) and the central machine-readable contracts. Implementation agents follow [`PROCESSING_PROTOCOL.md`](../../protocol/PROCESSING_PROTOCOL.md) for the end-to-end production workflow, permission boundaries, and human decision gates.

## 1. Mental Model

WMData sits between raw source recordings and model-specific training inputs:

```text
Raw / Source Dataset
        ↓
Source Preparation
        ↓
WMData Dataset (source + derived Streams)
        ↓
Model Adapter
        ↓
training-ready samples
```

| Layer | Primary Responsibility |
|---|---|
| Source Dataset | Preserves raw files, native annotations, and source-specific semantics |
| Source Preparation | Parses source data, audits capabilities, proves coordinate and timing semantics, and converts into WMData |
| WMData Dataset | Stores source and derived Streams, bindings, provenance, and physical storage mappings in a unified metadata catalog |
| Model Adapter | Performs model-specific alignment, interpolation, relative pose computation, cropping, window sampling, and latent encoding |

WMData is therefore not a training-batch format, but a stable data interface between Source Preparation and Model Adapters.

Four core design principles govern the standard:

1. **Keep Core stable.** Onboarding a new dataset primarily adds source-side mappings; adding a new modality primarily registers a new Schema and Stream.
2. **Standardize only semantics that truly require unification.** Source parsers, quality filtering thresholds, and model input sampling policies stay outside Core.
3. **Never drop source information silently.** Presence, absence, partial coverage, unresolved semantics, and planned omissions must all be explicitly reported.
4. **Separate canonical data from model inputs.** Relative poses, cross-stream temporal alignment, cropping, and context windowing belong in the Model Adapter.

## 2. Core Data Model

The entire protocol centers on a three-level logical hierarchy:

```text
Dataset
└── Trajectory
    └── Stream
```

### Dataset

An immutable data release uniquely identified by:

```text
dataset_id + dataset_version
```

A published version is never modified in place. Adding new canonical Streams or changing storage objects requires publishing a new `dataset_version`.

### Trajectory

A continuous recording or demonstration within which a single temporal origin and a single spatial reference frame remain stable. It is the primary logical unit of WMData.

Physical shards, Parquet row groups, and overlapping training clips are not Trajectories.

### Stream

An independent channel of observations within a Trajectory, for example:

```text
Trajectory
├── RGB Stream
├── Depth Stream                 # optional
├── Camera Pose Stream
├── Left Hand Stream
├── Right Hand Stream
└── Camera Calibration Stream
```

Every Stream is defined by five properties:

```text
modality      Broad data category, e.g. rgb / depth / camera_pose / hand / quality
schema_id     Exact, immutable semantic contract governing the payload
timestamp     The Stream's own canonical timeline
binding       Which camera frame, pixel domain, or hand side it belongs to
provenance    Where the data came from and which method produced it
```

Understanding Streams is the key to understanding WMData: physical files are merely storage containers, and file paths carry no semantic meaning.

## 3. Schemas: Defining Exact Payload Semantics

`modality` indicates only the broad data category; `schema_id` defines the exact payload shape, dtype, physical units, coordinate frame, joint topology, and transform direction.

All Central Registry IDs follow the pattern:

```text
<modality>/<representation>@vN
```

Once registered, a schema's semantics are immutable. When different semantics are needed, a new `schema_id` must be registered rather than allowing individual Datasets to reinterpret an existing ID.

All full schema IDs are flat, independent peer entries; `hand` and `quality` are modality categories rather than parent-child schema hierarchies. Detection or tracking pipeline names identify provenance methods (`provenance.method_id`), whereas their 21-keypoint landmark and wrist-pose outputs use central schemas (`hand/landmarks21@v1` and `hand/wrist_pose@v1`).

The sole machine-readable entry point for the Central Registry is [`registry/index.json`](../../registry/index.json), which maps every registered ID to an immutable contract. Unstandardized semantics belong to a second resolution domain:

```text
Central: <modality>/<representation>@vN
Local:   <namespace>/<modality>/<representation>@vN
```

Local Streams use a namespaced modality (for example, `custom_source.quality`) and resolve strictly through the containing Dataset's `extensions/registry.json` to a self-declared contract. Readers must resolve schemas exclusively through these registry entry points—never by scanning directories, parsing filenames, or inferring semantics from tensor shapes.

Core 1.0 currently registers:

```text
RGB
  rgb/frames@v1

Depth
  depth/z_image@v1

Camera Pose
  camera_pose/pose9@v1

Hand
  hand/landmarks21@v1
  hand/joint_poses25@v1
  hand/wrist_pose@v1
  hand/mano@v1
  hand/mano_flat_mean@v1
  hand/mano_wilor@v1

Camera Calibration
  camera_calibration/pinhole@v1
  camera_calibration/pinhole@v2
  camera_calibration/double_sphere@v1
  camera_calibration/opencv_radtan5@v1
  camera_calibration/opencv_fisheye4@v1
  camera_calibration/fisheye624@v1

Caption
  caption/segment@v1
  caption/context@v1
  caption/key_event@v1

Quality
  quality/motion_blur@v1
  quality/motion_blur@v2
  quality/rgb_exception@v1
```

Every publishable Trajectory must contain RGB, matching camera pose, and valid camera calibration covering every RGB camera/pixel domain. Hand and Depth streams are structurally optional at the Dataset package level, but whether a source provides that capability—and whether the target task accepts its absence—must be audited explicitly before conversion. Any non-empty Depth Stream must also have valid calibration covering its timeline; storing camera-local depth alone does not require a pose stream for that depth camera.

Multiple Hand representations may coexist within a Trajectory, provided every representation comes from the Central Registry; ad-hoc dataset-specific hand schemas are not allowed.

## 4. Temporal and Spatial Conventions

Temporal and spatial conventions are the most error-prone aspect of cross-dataset integration and are therefore strictly standardized.

### Time

All canonical timestamps use:

```text
trajectory-relative integer nanoseconds
```

All Streams within a Trajectory share one temporal origin while preserving their own asynchronous timelines:

```text
RGB:          t0  t1  t2  t3 ...
depth:        d0     d1     d2 ...
camera_pose:  c0  c1  c2  c3  c4 ...
hand:         h0      h1  h2 ...
```

WMData does not permanently resample or force-align asynchronous Streams. When downstream training requires per-RGB-frame poses or hand states, the Model Adapter performs interpolation or nearest-neighbor lookup according to task policy. Video PTS is strictly an encoded frame locator and must never be treated automatically as capture-time truth.

### 3D Reference Frame `R`

Every Trajectory defines exactly one shared 3D reference frame `R`:

```text
right-handed
meter
stable within the Trajectory
```

`R` does not require gravity to point along a specific axis, does not prescribe global forward/left/up directions, and does not require distinct Trajectories to share an origin or orientation. It guarantees only that spatial observations (cameras, hands, etc.) within the same Trajectory compose coherently in an evidence-backed common frame.

### Camera Optical Frame `C`

The camera optical frame is fixed as:

```text
+X = image right
+Y = image down
+Z = optical forward
```

The transform direction of camera pose is always camera-to-reference (`C` to `R`):

```text
camera_pose/pose9@v1 = T_R_from_C
p_R = Q_R_from_C p_C + t_R_from_C
```

`pose9` stores:

```text
[tx, ty, tz, Q[:,0], Q[:,1]]
```

Translation is in meters, and the trailing six values are the first two columns of a proper rotation matrix stored in column-major order (not Euler angles and not row vectors).

### Wrist Frame `H`

For `hand/wrist_pose@v1`, the wrist frame `H` is defined as:

```text
origin = wrist joint center
-Y = palm / skin exterior
-Z = wrist -> palm center
+X = right-handed completion
```

The stored transform is:

```text
T_R_from_H
```

When camera-relative hand pose is required, the Model Adapter computes:

```text
T_C_from_H = inverse(T_R_from_C) @ T_R_from_H
```

This relative transform is a downstream view and is never written back as duplicate canonical truth.

## 5. Cameras, Pixels, and Calibration

A 3D camera frame in space and a 2D pixel grid in an image are two distinct concepts:

```text
camera_frame_id
    Identifies a logical 3D camera optical frame

pixel_domain_id
    Identifies a specific 2D pixel geometry
```

Camera calibration connects the two:

```text
3D ray in Camera Frame C
        ↕
registered camera model + intrinsics + distortion
        ↕
pixel (u,v)
```

All registered calibration schemas follow the same pixel coordinate convention: `u` increases image-right, `v` increases image-down, and the top-left pixel center is `(0, 0)`. A Calibration Stream must share `camera_frame_id + pixel_domain_id` with its target image Stream, and every sample's `image_width` and `image_height` must equal the logical dimensions of that image domain. Existing `v1` calibration schemas bind to RGB; a Depth Stream may reuse an RGB calibration Stream only when source evidence proves that depth and RGB share the exact same camera frame and pixel domain. Independent depth pixel domains use `camera_calibration/pinhole@v2`.

Every RGB and depth sample timestamp must be covered by a valid calibration record: static calibration requires a single valid record at `timestamp_ns=0`; dynamic calibration resolves to the most recent effective-from record at or before the sample timestamp, and that record must itself be valid (an older record cannot carry forward across an intervening failed record). An empty calibration Stream or an all-fail Stream does not satisfy calibration coverage.

Conversion preflight must explicitly classify source calibration status:

```text
complete / partial / absent / unknown
resolved / partial / unresolved / not_applicable
```

Whenever source calibration exists, its semantics are resolved, and it maps faithfully to a registered schema, registered calibration must be published. Converters must never guess a camera model merely from a `3x3` intrinsics matrix `K`, a parameter count, or unverified field names.

If valid calibration is absent or the source camera model lacks a registered schema, the affected scope cannot be published. A namespaced Experimental Extension may preserve raw source parameters, but it cannot substitute for mandatory registered calibration; new camera models require registering a central schema. Fabricating default focal lengths, masquerading distorted optics as pinhole, or running unapproved auto-calibration is prohibited; when calibration estimation is explicitly authorized, its output must record `origin=derived`.

### 5.1 Depth Payload and Reading

In `depth/z_image@v1`, `depth_m` represents optical-axis depth `Z` in meters with shape `[H, W]`—distinct from Euclidean ray length, disparity, or raw uncalibrated device codes. `valid_mask` is a `[H, W]` `uint8` array taking values in `{0, 1}`: where `valid_mask == 1`, `Z` must be finite and strictly greater than zero; where `valid_mask == 0`, `Z` must be `0`. Frames that fail decoding set both rasters to `null` while retaining the timestamp and failure reason; frames that decode cleanly with zero valid pixels may still have status `valid`.

Depth retains its own timeline, camera/pixel binding, and provenance. Camera-local depth rasters can be consumed directly; lifting pixels into the shared reference frame `R` additionally uses an evidence-backed camera pose. `spatial=false` in the schema contract indicates that the payload is a camera-local raster rather than 3D points already expressed in `R`.

At the storage layer, payloads use `depth_image` Parquet files where each Extent corresponds to one complete row group. `wmdata_standard.depth.iter_depth_frames` yields Arrow-backed depth frames sequentially, and dataset-level `wmdata-validate --deep` verifies cross-Extent ordering, raster dimensions, and calibration coverage at every depth timestamp. For concrete reading examples, see the [Python Reader](../../integrations/readers/python/README.md) guide.

Mapping source depth requires explicit source evidence for the measured physical quantity, unit/scale factor, invalid-value code, timestamps, and pixel registration. For example, the verified H2O mapping converts `uint16` millimeter optical-Z PNGs into `float32` meters while mapping zero codes to `valid_mask = 0`; every other dataset must establish and verify its own source depth semantics independently.

## 6. Onboarding a Source Dataset into WMData

Before writing a formal Dataset candidate, a production conversion must complete three external preflight artifacts.

### 6.1 Source Capability Audit

At minimum, audit each core capability individually:

```text
rgb
camera_pose
hand
camera_calibration
```

Include any additional capabilities required by the target task or discovered during source inspection. Each audited capability must specify:

- `source_availability`: `complete | partial | absent | unknown`;
- coverage statistics;
- `semantic_status`: `resolved | partial | unresolved | not_applicable`;
- source representation details;
- known derivation candidates;
- `planned_action`: `publish_registered | preserve_extension | derive | omit | undecided`;
- target contract;
- `decision_status`: `approved | requires_user_decision | blocked`.

The audit must distinguish clearly among three different states:

```text
Absent from the source dataset
Present in the source dataset, but semantics are unresolved
Present in the source dataset, but omitted by the conversion plan
```

These three cases must never be collapsed into a generic `missing` label. Listing a derivation candidate in the audit does not authorize executing it.

### 6.2 Task Acceptance Policy

Whether a WMData package is structurally conformant and whether it is suitable for a downstream task are two separate questions. Every capability must be classified under the active Task Acceptance Policy as:

```text
required
preferred
allowed_absent
```

For example, a pure camera-navigation task may mark Hand as `allowed_absent`, whereas a dexterous-manipulation task marks Hand as `required`. An agent must never assume that because Hand is structurally optional in the Base Profile, its absence is acceptable for the current task. Conversely, a Task Acceptance Policy cannot waive Core requirements for RGB, camera pose, and camera calibration.

When either the Standard or the task requires a capability missing from the raw source, an agent may propose candidate estimators (such as WiLoR, MANO fitting, calibration estimation, or SLAM), but must not execute them without explicit authorization.

### 6.3 Conversion Plan

The Conversion Plan closes every Source Capability Audit item against the Task Acceptance Policy and specifies:

- Dataset and Trajectory identity rules;
- shared temporal origin and source clock mapping;
- reference frame `R`, source-to-`R` transform, and metric scale proof;
- camera identity, W2C/C2W convention, optical axes, and extrinsics;
- registered schema mappings for RGB, Depth, Hand, and calibration;
- provenance classification for each Stream;
- physical file layout and Extent construction;
- planned action, target contract, and closed decision status for every capability.

If any item remains `requires_user_decision` or `blocked`, preflight must halt without creating or promoting a formal Dataset candidate.

### 6.4 Canonical Conversion

Only after all preflight decisions are closed does the converter map source observations into canonical Streams with recorded Provenance.

If critical source semantics—coordinate handedness, timestamps, hand joint topology, or camera distortion model—cannot be established with solid evidence, publication of the affected Stream or Trajectory must halt rather than guessing. Even human approval cannot render an unsubstantiated coordinate transform, unit assumption, or topology guess conformant.

## 7. Provenance and Observation Validity

Provenance answers:

> **Where did this Stream come from, and what method produced it?**

Origin categories are:

```text
native
exact_conversion
derived
```

For example, fitting MANO hand parameters from RGB frames via an authorized estimator records:

```text
origin = derived
method_id = ...
source_refs = RGB source
```

All newly generated fitting, inference, or detection outputs use `origin=derived` (legacy `fitted` records remain readable without migrating historical releases). Derived outputs must never masquerade as `native` annotations. Every Stream must carry a single coherent provenance record; if different sample ranges originate from different methods, split them into separate Streams or explicitly construct a derived Stream referencing all upstream sources.

For observations carrying a per-sample `status`:

```text
valid -> primary numeric payload is present, finite, and satisfies schema invariants
fail  -> primary numeric payload must be null
```

`fail` samples must never be encoded using all-zeros, `NaN`, carried-forward previous frames, or sentinel values. Omitting an entire optional Stream and recording per-sample `fail` statuses inside a present Stream represent distinct facts.

## 8. Storage: Physical Layout Comes Last

Sections 1–7 define what the data means; the Storage Profile defines solely how bytes are laid out on disk:

```text
Semantic Layer
Dataset -> Trajectory -> Stream

Storage Layer
Stream -> Extent -> File
```

Where:

```text
File      Physical Parquet, video, or media object
Extent    Locates a contiguous slice of a Stream inside a File / row group / video seek range
checksum  Verifies that published objects have not been mutated after release
```

The Core 1.0 Base Storage Profile uses five Parquet metadata tables:

```text
trajectories.parquet
streams.parquet
provenance.parquet
files.parquet
extents.parquet
```

Video codecs, GOP settings, PTS values, Parquet row-group sizes, and shard boundaries belong strictly to the storage layer and do not alter Stream semantics. Canonical RGB timestamps come from `rgb/frames@v1`; Video PTS serves only to locate physical video frames.

## 9. Extensions and Versioning

WMData is architected around one evolutionary rule: **keep Core stable, and grow the Registry on demand.**

Adding a mature new modality follows a non-breaking path:

```text
New modality / representation
        ↓
Register a new immutable schema_id
        ↓
Publish new Streams using that schema_id
        ↓
Existing Core 1.0 Datasets remain fully valid and readable
```

Modalities or representations that are not yet standardized can be carried via a self-contained, namespaced Experimental Extension without claiming registered WMData interoperability. Extensions cannot bypass existing Central Registry requirements for RGB, camera pose, Hand, or camera calibration. Their minimal directory layout inside a Dataset is:

```text
extensions/
├── registry.json
└── schemas/<namespace>/<contract>.json
```

Physical payloads are still located via `files.parquet + extents.parquet`; directory paths themselves carry no semantics. If an older reader encounters a valid schema added to a newer Central Registry, it marks that Stream as `unsupported_by_reader / conformance_unvalidated` and continues reading the remaining Streams; only a missing local `extensions/registry.json` or broken contract reference is flagged as `invalid_reference`.

Published Dataset versions are never modified in place. Adding or updating canonical Streams publishes a new `dataset_version` while reusing unchanged physical files. Native source hand annotations and derived hand estimates coexist as separate Streams within the same five metadata tables—published side by side and selected independently without overwriting each other. For example, a derived hand pipeline can publish both `hand/landmarks21@v1` and `hand/wrist_pose@v1` for left and right hands using `origin=derived` and distinct `method_id` identifiers (such as a 21-keypoint landmark estimator and a temporal wrist-pose estimator), recording its upstream RGB, camera pose, and calibration dependencies in `provenance` references.

For visual quality annotations, newly produced motion-blur streams use `quality/motion_blur@v2`, which emits strictly tri-state labels (`true / false / unknown`): frames inside valid pose coverage that do not enter candidate motion intervals are labeled `false`, frames lacking valid pose coverage or spanning pose-failure gaps are labeled `unknown`, and frames inside candidate intervals are adjudicated from visual evidence. Historical `v1` streams retain their original semantics, and consumers must select the target schema and Stream explicitly. `quality/rgb_exception@v1` is a parallel Stream providing three per-frame visual anomaly flags. Neither quality schema embeds raw detector scores or dataset-filtering thresholds into the payload.

`wmdata_version` is incremented only when Core protocol primitives—Dataset/Trajectory/Stream hierarchy, timing, bindings, provenance, or conformance rules—undergo incompatible changes. Appending compatible optional schemas to the Central Registry does not increment Core 1.0.

When a dataset-local extension schema matures and graduates into the Central Registry, it receives a new central `schema_id`; historical Datasets are neither mutated nor aliased. Datasets adopting the central schema publish a new `dataset_version`, reusing existing payload bytes only when the local and central contracts are proven byte-for-byte and semantically identical.

## 10. End-to-End Example: Trajectory Composition

Suppose a raw source recording provides:

```text
RGB
camera pose
left / right hand landmarks
pinhole camera calibration
```

Once the Source Capability Audit verifies all four semantics and both the Task Acceptance Policy and Conversion Plan are closed, the published Trajectory takes the form:

```text
Trajectory
├── RGB Stream
│   └── rgb/frames@v1
│
├── Camera Pose Stream
│   └── camera_pose/pose9@v1 = T_R_from_C
│
├── Left Hand Stream
│   └── hand/landmarks21@v1
│
├── Right Hand Stream
│   └── hand/landmarks21@v1
│
└── Calibration Stream
    └── camera_calibration/pinhole@v1
        bound to the same camera_frame_id + pixel_domain_id as RGB
```

During World Model training, the Model Adapter constructs model inputs from these Streams. Whenever multiple Streams share the same `schema_id` (for instance, native vs. derived hand landmarks), the Adapter must explicitly disambiguate by Stream ID or provenance and raise an ambiguity error if multiple matches remain—never silently picking the first match, choosing the "latest" Stream, or overwriting native Streams:

```text
RGB frame
+ interpolated camera pose
+ relative camera motion
+ nearest hand observation
+ crop / latent / context window
```

These model-specific training views are never written back into WMData.

## 11. Walkthrough: Resolving a Single RGB Frame from Metadata

Suppose a reader wants to load:

```text
Dataset: egodex / v1
Trajectory: traj_00042
RGB logical frame 731
```

The metadata lookup proceeds through five steps:

```text
dataset.json
    ↓
trajectories.parquet
    ↓
streams.parquet
    ↓
extents.parquet
    ↓
files.parquet
    ↓
physical MP4
```

### Step 1: Dataset

Read `dataset.json`:

```text
dataset_id      = egodex
dataset_version = v1
```

Confirms which immutable Dataset release is being read.

### Step 2: Trajectory

Query `trajectories.parquet`:

```text
trajectory_index = 42
trajectory_id    = traj_00042
```

Resolves the Dataset-internal integer index `42` for `traj_00042`.

### Step 3: Stream

Query `streams.parquet` for:

```text
trajectory_index = 42
modality         = rgb
```

Returns:

```text
stream_id       = s_rgb_0042
schema_id       = rgb/frames@v1
camera_frame_id = cam0
pixel_domain_id = pix0
sample_count    = 1200
```

We now know that the RGB observations for `traj_00042` are represented by Stream `s_rgb_0042`.

### Step 4: Extent

Query `extents.parquet` for:

```text
stream_id = s_rgb_0042
```

Returns:

```text
logical_sample_start = 0
logical_sample_count = 1200
file_id              = f_video_07
video_pts_start      = ...
```

Because frame `731` satisfies `0 <= 731 < 1200`, it resides within this Extent.

### Step 5: File

Query `files.parquet` using `file_id = f_video_07`:

```text
file_id       = f_video_07
relative_path = data/rgb/video_007.mp4
storage_type  = video
```

Putting the chain together:

```text
traj_00042
    ↓
s_rgb_0042
    ↓
logical sample 731
    ↓
matching Extent
    ↓
f_video_07
    ↓
data/rgb/video_007.mp4
    ↓
decode physical RGB frame
```

Indexing in WMData is thus cleanly split into two layers:

```text
Semantic Layer:
Dataset -> Trajectory -> Stream -> logical sample

Storage Layer:
Stream -> Extent -> File -> bytes
```

To obtain the Camera Pose corresponding to that RGB frame, query `streams.parquet` under the same `trajectory_index = 42` for `modality = camera_pose`, then look up or interpolate along the pose Stream's own asynchronous timeline at the RGB frame's `timestamp_ns`—rather than blindly indexing pose sample `731`.

## 12. Keep Three Verdicts Separate

Every production conversion must evaluate and report three distinct verdicts independently:

1. **Package Core Conformance**: Whether directory layout, metadata tables, schema contracts, payloads, bindings, File/Extent mappings, and checksums pass the automated validator.
2. **EvoPhys Processing Protocol Compliance**: Whether the Source Capability Audit, Task Acceptance Policy, Conversion Plan, and Conversion Semantic Audit are closed with concrete evidence backing source handedness, W2C/C2W direction, metric scale, source-to-`R` transforms, camera extrinsics, calibration models, and hand topologies.
3. **Task Acceptance**: Whether the capabilities required by the downstream task are satisfied and all omissions or derivations have explicit authorization.

Passing the automated package validator never substitutes for source semantic evidence, nor does it mask missing task-required capabilities.

## Summary

```text
Source Dataset
    ↓  Dataset-specific translation
WMData = Dataset -> Trajectory -> Stream
    ├── source + derived Streams in one metadata catalog
    ↓  Model-specific translation
training-ready data
```

> **WMData establishes a stable common language—structure, time, Schemas, spatial conventions, Bindings, Provenance, and Storage mappings—while Source Preparation and Model Adapters handle the dataset-specific and model-specific differences on either side.**
