# Changelog

## 1.4.0 (Specification 1.3.0 / Core 1.0)

- **Open-Source Toolkit Consolidation**:
  - Package 17 first-party Python distributions across Core validation (`evophys-wmdata-standard`), 5 public dataset converters (`egodex`, `egoverse`, `h2o`, `holoassist`, `realcam_vid`), 17 runnable quality and camera-rectification operators (`wmdata-checks`, `wmdata-motion-blur`, self-contained `wmdata-global-pinhole-video`), and 7 downstream integrations (`wmdata-reader`, `wmdata-selection`, `wmdata-decontamination`, `wmdata-phystory`, `evophys-wmdata-qc`, `wmdata-hand-review`, and `wmdata-review-assets`).
  - Add `wmdata-decontamination`: fail-closed four-layer benchmark decontamination across exact identifiers/splits, capture-time session windows, transitive alias closure, and DINOv2 perceptual near-duplicate screening.
  - Decouple `wmdata-global-pinhole-video` with built-in Double-Sphere / fisheye projection and pinhole rectification (`wmdata_global_pinhole_video.geometry`).
- **Atomic Quality Checks & Pose Jump (`wmdata-checks 0.3.0`)**:
  - Consolidate 15 independent visual, kinematic, and hand checks under `wmdata-checks` with CPU and optional CUDA execution, shared frame decoding, and single-version Dataset publication.
  - Add `pose_jump` for single-step $SE(3)$ camera-pose discontinuity detection on the pose timeline.
- **PhyStory Training Adapter (`wmdata-phystory 0.1.0`)**:
  - Add read-only 30 fps target / 2 fps chronological memory plan preparation, aspect-preserving resolution bucketing (`352x640`, `480x640`, `640x640`), persistent BF16 VAE latent encoding, and immutable A/B/C quality policy views (`wmtrain`).
- **Lossless Millimetre Depth Storage Profile (`Specification 1.3.0`)**:
  - Register `wmdata_depth_u16_mm_v1` (`parquet_depth_u16_mm_v1` with `BYTE_STREAM_SPLIT` + Zstd compression and deterministic `float32(code) / 1000.0` decoding) alongside `wmdata-reader 0.2.0` and `wmdata-h2o 0.4.0`, reducing 32-frame 5-camera H2O Depth Parquet size by 39.14% relative to Base `float32` Parquet (`pyarrow>=16.1`).
- **Caption & MANO Registry Additions**:
  - Register `caption/segment@v1`, `caption/context@v1`, `caption/key_event@v1`, and `hand/mano_wilor@v1` in the append-only Central Schema Registry while keeping `wmdata_version="1.0"` unchanged.

## 1.2.0 — 2026-09-20 (`Specification 1.2.0`)

- Register `depth/z_image@v1` (camera-local optical-axis `Z` in meters with `uint8` validity masks and bounded Arrow readback) and `camera_calibration/pinhole@v2` (supporting depth-only or RGB pixel domains).
- Upgrade `wmdata-h2o` to export all five RGB-D cameras with 8-frame row groups and `--deep` validation gates.

## 1.1.0 — 2026-08-31 (`Specification 1.1.0`)

- Unify source and derived Streams inside a single Dataset's five metadata tables; publish derived annotations as new immutable `dataset_version` snapshots reusing unchanged media files.
- Enforce mandatory registered camera calibration coverage across all RGB timestamps for every RGB `camera_frame_id + pixel_domain_id` pair.
- Register `camera_calibration/double_sphere@v1`, `quality/motion_blur@v1`, `quality/motion_blur@v2`, and `quality/rgb_exception@v1`.
- Require explicit `stream_id` or `provenance` selection whenever multiple same-schema Streams exist in a Trajectory.

## 1.0.1 — 2026-08-18

- Package the append-only Central Schema Registry under `registry/index.json` and freeze Dataset-local Experimental Extension resolution at `extensions/registry.json`.
- Add forward-compatible `PASS_WITH_UNVALIDATED_STREAMS` reporting and post-conversion read-only 2D/3D QC tooling (`evophys-wmdata-qc`).

## 1.0.0 — 2026-08-17

- Initial formal specification and reference validator for **EvoPhys WMData Core 1.0**:
  - `Dataset -> Trajectory -> Stream` semantic model with asynchronous nanosecond timelines;
  - Single right-handed metric reference frame `R` per Trajectory and OpenCV optical camera poses (`T_R_from_C`);
  - Closed Hand Registry, model-specific camera calibration contracts, coherent provenance tracking, and Base Video/Parquet Storage Profile.
