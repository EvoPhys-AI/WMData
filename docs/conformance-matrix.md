# Specification 1.3.0 / Core 1.0 Conformance Matrix

This matrix is non-normative; [`standard/STANDARD.md`](../standard/STANDARD.md) is authoritative.

| Core 1.0 Requirement | Machine Contract | Reference Check | Regression Coverage |
| :--- | :--- | :--- | :--- |
| Official Dataset identity | `dataset.schema.json` | `_check_dataset_json` | Valid fixture passes; duplicate clock/unit/Registry fields rejected |
| Source and derived Streams share one Dataset | Stream & provenance contracts | Unified 5-table catalog with distinct IDs and `wmdata_stream` refs | Source hand preserved beside derived hand; broken refs rejected |
| Motion-blur quality labels | `quality/motion_blur@v1`, `quality/motion_blur@v2` | RGB binding, timestamps & tri-state payload checks | Invalid labels and mismatched bindings rejected |
| RGB exception manifestations | `quality/rgb_exception@v1` | RGB binding, exact timestamps & tri-state manifestation checks | Invalid labels, altered timestamps, and wrong bindings rejected |
| Required non-null metadata | `metadata-contracts.json` | Required/unique column checks | Empty required File or Stream fields rejected |
| No trajectory-level Dataset ID duplication | Metadata contract | Forbidden-column check | `trajectories.dataset_id` rejected |
| RGB, camera pose, and calibration required | Registered schemas | `_validate_streams` | Missing pose/calibration and empty required Streams rejected |
| Per-camera RGB/pose closure | Stream bindings | `_validate_streams` | Unmatched `camera_frame_id` rejected |
| Pose9 numeric encoding | `camera_pose/pose9@v1` | Finite-value and Rotation6D proper-rotation checks | Non-orthonormal / improper rotation rejected |
| Source-to-`R`/`C` semantic accuracy | Core spatial contract | External Conversion Semantic Audit | Source coordinate & extrinsic evidence required |
| Registered calibration model | `camera_calibration/*` schemas | Registry lookup and `float64` parameter checks | Valid pinhole/fisheye/DS pass; unknown model rejected |
| Calibration image binding | Stream binding contract (`v1` RGB; `pinhole@v2` RGB/Depth) | Exact `camera_frame_id + pixel_domain_id` & dimension closure | Mismatched pixel domain or dimensions rejected |
| Depth image semantic values | `depth/z_image@v1` & Storage Profiles | Base `float32` and `uint16-mm` rasters, masks, finite positive `Z` | Malformed rasters, nulls, and cross-Extent shape drift rejected |
| Effective calibration time coverage | Effective-from timestamps & `status` | Deep coverage check across every RGB and Depth timestamp | Late-starting or failed effective calibration records rejected |
| Closed Hand Registry | `registry/index.json` + Hand contracts | Registry lookup and tensor-shape checks | Unregistered or Dataset-local hand schemas rejected |
| Failed observations carry `null` payload | Registered fail-null contract | Deep payload checks | `status="fail"` with non-null primary payload rejected |
| Optional hand is never zero-filled | Hand numeric contracts + audit | Deep all-zero warning + Conversion Semantic Audit | All-zero valid landmarks emit warning; failed rows must be `null` |
| Provenance & `source_refs` structure | Metadata contract | Origin/method and struct-field validation | Missing required provenance fields rejected |
| No per-sample provenance columns | Forbidden payload fields | Deep Arrow-schema check | Embedded payload provenance columns rejected |
| File/Extent logical coverage | Storage Profile contract | `_validate_files`, `_validate_extents` | Gaps, overlaps, or out-of-range Extents rejected |
| Single-owner Parquet row groups | Storage Profile contract | Metadata and deep row-group checks | Duplicate row-group ownership rejected |
| RGB video-only physical storage | Storage Profile contract | `rgb_video` content type + PTS/`video_timestamp_ns` mapping | Parquet RGB rejected; shared video files with valid Extents allowed |
| Video random-access Extent boundaries | Extent contract | `ffprobe` PTS and keyframe verification | Missing PTS target or non-keyframe Extent start rejected |
| Append-only Central Registry | `registry/index.json` + contracts | Deterministic lookup & `check_registry_append_only.py` | Every entry is unique, immutable, and self-identifying |
| Explicit Dataset-local Extensions | `local-registry-contract.json` | `_load_extension_schemas` | Valid non-reserved local extensions pass with unvalidated notice |
| Reader forward compatibility | Central ID grammar | `PASS_WITH_UNVALIDATED_STREAMS` warning | Newer central schema tolerated without silent full-PASS claim |
