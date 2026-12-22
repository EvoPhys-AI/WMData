# Atomic Operators, Pipeline Orchestration, and Selection Policies

Each independently configurable, runnable, and verifiable quality check or stream transformation is registered as one logical operator. An execution request specifies **Operator ID + Input Dataset + Target Stream/Binding + Parameters**.

This repository ships **17 built-in runnable operators**: 15 atomic quality checks packaged in [`wmdata-checks`](../operators/checks/README.md), plus standalone [`motion_blur`](../operators/motion_blur/README.md) and [`global_pinhole_video`](../operators/global_pinhole_video/README.md). Multiple checks can share video decoding, metadata reads, and intermediate geometric features within a single run without splitting into 15 separate Python distributions.

| Layer | Responsibility | Output |
| :--- | :--- | :--- |
| **Operator** | Evaluate one observable phenomenon or derive one canonical stream | Single-label quality Stream or calibrated video Stream |
| **Pipeline** | Select operators, resolve bindings, share decoding/compute, and publish once | New immutable `dataset_version` |
| **Policy** | Combine tri-state labels, handle `unknown` values, and aggregate windows | Retained, excluded, and withheld training window indices |

```text
Published WMData
   ├─ RGB + camera_pose ─────────> Atomic visual & pose checks ────┐
   ├─ Hand landmarks / wrists ───> Atomic hand checks ─────────────┤
   └─ Hand + pose + calibration ─> Out-of-frame projection check ──┤
                                                                   ↓
                                     Single-version WMData publication
                                     (appends single-label quality Streams)
                                                                   ↓
                                     Policy: predicate composition & windowing
                                                                   ↓
                                     Training window selection index
```

## Operator Boundaries

See [`operators/checks/README.md`](../operators/checks/README.md) for the full catalog of check IDs, output fields, and thresholds:

- **13 base checks**: `rgb_near_black`, `rgb_near_white`, `rgb_stripe`, `overexposure`, `pose_static`, `pose_jump`, `image_static`, `capture_gap`, `hand_unavailable`, `hand_motion`, `hand_bone`, `hand_out_of_frame`, and optional `wrist_consistency`.
- **2 composite checks**: `joint_static` (image static + pose static) and `image_pose_conflict` (image static while camera pose moves).

Every check is individually selectable via `wmdata-checks run --operator <ID>`; the `checks` package is their shared CLI/distribution entry point rather than an extra logical operator.

Internal speeds, displacements, bone lengths, and intermediate scores remain diagnostic evidence in the working directory rather than new canonical schemas. Camera frame, hand side, provenance, input version, and configuration identify each concrete operator instance (for example, `hand_out_of_frame` evaluated on source left-hand landmarks versus derived left-hand landmarks produces distinct Streams that are never merged implicitly).

`global_pinhole_video` is a geometric stream-transformation operator that rectifies `camera_calibration/double_sphere@v1` (or fisheye) RGB streams into calibrated virtual pinhole video and matching `camera_calibration/pinhole@v1` streams. External 21-joint hand-pose estimators (such as WiLoR) can likewise publish derived `hand/landmarks21@v1` streams into new Dataset versions via `wmdata_standard.dataset_output.write_dataset_version`.

## Dependencies and Shared Computation

```text
Adjacent poses ──> low-motion edge evidence ──┬─ duration gate ──> pose_static
                                              ├─ combine w/ image ──> duration gate ──> joint_static
Adjacent RGB   ──> low-change edge evidence ──┤
                                              ├─ combine w/ pose motion ──> duration gate ──> image_pose_conflict
                                              └─ duration gate ──> image_static
```

"Edge evidence" refers to a predicate evaluated between two adjacent observations. Composite combination occurs *before* minimum-duration gating, and `unknown` edges never bridge contiguous intervals. Composite checks consume shared base edge evidence in memory without requiring the base checks to be published unless requested.

Within a single `wmdata-checks` evaluation pass, multiple pixel checks share one video decode pass, while `pose_static`, `pose_jump`, and `capture_gap` operate purely on Parquet pose/timestamp tables without decoding video. Deep package conformance (`wmdata-validate --deep`) and semantic readback verification remain independent verification steps.

Motion blur is produced by the standalone [`motion_blur`](../operators/motion_blur/README.md) operator (`quality/motion_blur@v2`), which manages its own perceptual backbone dependencies outside `wmdata-checks`. Existing `quality/motion_blur@v2` streams are preserved across Dataset versions and bound directly by downstream selection policies.

## Publication and Compatibility

Atomic checks publish Dataset-local `evophys/quality/<ID>@v1` contracts whose Parquet payload contains only `timestamp_ns` and one tri-state label (`"true"`, `"false"`, or `"unknown"`). Target stream bindings, supporting streams, method IDs, and configuration digests are recorded in `meta/provenance.parquet` and `extensions/checks/`. All selected checks in one `wmdata-checks` run are committed together in a single new `dataset_version`.

Legacy multi-column quality packages (`rgb_exception`, `vision_quality`, `hand_quality`, `hand_visibility`, `hand_gpu`) have been consolidated into `wmdata-checks >= 0.3.0`; historical published Datasets using legacy contracts remain readable without migration.

```text
operators/checks/src/wmdata_checks/
  vision/                        Visual checks (CPU & CUDA implementations)
  hand/                          Hand kinematic & projection checks (CPU & CUDA)
  pose/                          Pose-timeline checks (CPU)
  execution.py                   Operator selection, shared decoding & scheduling
  publication.py                 Single-version atomic publication & semantic verification
integrations/selection/          Tri-state label composition & training window policies
```

## Policy Evaluation

Downstream window selection runs via [`wmdata-select`](../integrations/selection/README.md) over published quality Streams. Every policy binding must declare the exact quality Stream, label field, target Stream, and timeline alignment rule (including camera, hand side, and provenance). Comparing curation policies holds the published WMData version and operator outputs fixed while varying only predicate composition and window aggregation rules.
