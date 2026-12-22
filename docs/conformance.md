# Conformance

Keep three evaluation conclusions strictly separate:

1. **WMData Package Core Conformance** — the published package satisfies Specification 1.3.0 / Core 1.0, the registered Schema Contracts, and the declared Storage Profile.
2. **EvoPhys Processing Protocol Compliance** — the conversion run completed the required preflight audits and external evidence lifecycle in [`PROCESSING_PROTOCOL.md`](../protocol/PROCESSING_PROTOCOL.md).
3. **Task Acceptance** — the Dataset's present capabilities and approved omissions satisfy a downstream task's explicit acceptance policy.

Mechanical package validation never scores model training utility, guesses unrecorded source coordinate conventions, or substitutes for the latter two conclusions.

## Package Validation (`wmdata-validate`)

`wmdata-validate ROOT` checks structural and catalog invariants:
- Top-level package layout and `dataset.json` Core 1.0 identity;
- Metadata required columns, uniqueness, foreign-key closure, and enums;
- Deterministic schema resolution through `registry/index.json` or Dataset-local `extensions/registry.json`;
- Closed Hand Registry enforcement and modality-to-schema compatibility;
- Forward-compatible handling of unknown newer central schemas (`unsupported_by_reader / conformance_unvalidated`) vs. hard failure on broken local extension references;
- RGB + camera-pose presence and per-camera binding closure;
- Non-empty registered calibration for every RGB and non-empty Depth `camera_frame_id + pixel_domain_id` pair;
- Provenance origins, method IDs, and structured `source_refs`;
- File/Extent content-type compatibility, complete logical sample coverage, and single-owner Parquet row groups.

`wmdata-validate --deep ROOT` additionally verifies physical payloads:
- Exact file byte sizes and SHA-256 checksums;
- Parquet row-group row counts, required columns, leaf Arrow types, and array shapes;
- Strict `status="valid"` (finite payload) vs. `status="fail"` (`null` primary payload) closure;
- Non-negative, strictly monotonic trajectory-relative `timestamp_ns`;
- `camera_pose/pose9@v1` Rotation6D proper-orthonormal rotation invariants;
- `depth/z_image@v1` float32 / `uint16-mm` rasters, uint8 masks, finite positive masked depths, and per-timestamp calibration dimension/time coverage;
- Effective-from calibration coverage across all RGB timestamps;
- Registered Hand landmark/MANO tensor shapes and warnings on suspicious all-zero valid rows;
- Video codec headers, dimensions, pixel formats, time bases, per-frame PTS-to-`timestamp_ns` arrays, and keyframe random-access Extent boundaries via `ffprobe`.

## Derived Stream Validation

Source and derived Streams share the five metadata tables and undergo identical conformance validation:
- Derived hand Streams use central Hand schemas (`hand/landmarks21@v1`, `hand/wrist_pose@v1`, `hand/mano_wilor@v1`) with `origin="derived"` and explicit `wmdata_stream` input references.
- `quality/motion_blur@v1`, `quality/motion_blur@v2`, `quality/rgb_exception@v1`, and atomic `evophys/quality/<check_id>@v1` Streams validate RGB/pose/hand bindings, tri-state labels (`"true" / "false" / "unknown"`), and target timestamps.

Consumers must select among multiple same-schema Streams explicitly by `stream_id` or `provenance` and fail closed on ambiguous matches.

## Processing Protocol Compliance

Because numerical validity cannot prove coordinate handedness or sensor extrinsics from numbers alone, an independent Conversion Semantic Audit must verify before publication:
- Right-handedness and `T_R_from_C` (`camera-to-reference`) transform direction;
- Metric scale in meters and intra-trajectory reference-frame stability;
- Optical-frame camera identity vs. head/rig/IMU frames and calibrated extrinsics;
- Source distortion model and pixel-center/crop history matching the registered calibration schema;
- Hand joint ordering (21-joint MediaPipe topology), chirality, and local wrist/joint axes;
- Honest provenance origin classification and configuration digests.

## Exit Codes and JSON Output

- Exit `0`: No conformance errors (`PASS` or `PASS_WITH_UNVALIDATED_STREAMS` when forward-compatible or Dataset-local Experimental Streams are present).
- Exit `1`: One or more conformance errors (`FAIL`).

For automated pipelines:

```bash
wmdata-validate --deep --json /path/to/wmdata
```
