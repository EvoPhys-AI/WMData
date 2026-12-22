# Central Schema Registry Changelog

This changelog records append-only Central Schema Registry growth. Software and specification changes are recorded in the root [`CHANGELOG.md`](../CHANGELOG.md).

## 2026-11-19 — WiLoR MANO (`hand/mano_wilor@v1`)

- Append `hand/mano_wilor@v1` for derived MANO hand geometry with optional per-camera WiLoR observations, mapped to the `hand_mano` Parquet content type across registered Storage Profiles.

## 2026-10-21 — Caption Schemas (`caption/*@v1`)

- Append `caption/segment@v1`, `caption/context@v1`, and `caption/key_event@v1`: flat action-interval and context columns plus timestamped key events linked via `context_stream_id + context_id`.
- Schemas are method-independent and RGB-bound; lists preserve typed Arrow structs, hand participation (`arm`) is distinct from visual appearance (`hands_visible`), and `key_events_status` distinguishes `provided`, `empty`, and `not_provided`. See [`docs/caption.md`](../docs/caption.md).

## 2026-09-20 — Optical-Z Depth & Pinhole v2 (`Specification 1.2.0`)

- Append `depth/z_image@v1` (camera-local optical-axis `Z` in meters + `uint8` validity mask) and `camera_calibration/pinhole@v2` (permitting RGB or depth-only pixel-domain bindings while keeping `pinhole@v1` RGB-bound).

## 2026-09-05 — Gate-Aware Motion Blur (`quality/motion_blur@v2`)

- Append `quality/motion_blur@v2`: frames within valid pose gate coverage outside blur candidate intervals evaluate to `"false"`, while frames lacking usable gate coverage remain `"unknown"`. Historical `v1` contracts and Streams retain their original candidate-only semantics.

## 2026-09-04 — RGB Exception Labels (`quality/rgb_exception@v1`)

- Append `quality/rgb_exception@v1`: three RGB-bound tri-state (`"true" / "false" / "unknown"`) manifestation labels for near-black, near-white, and chromatic-stripe frames.

## 2026-09-03 — Double Sphere Camera Calibration (`camera_calibration/double_sphere@v1`)

- Append `camera_calibration/double_sphere@v1` (`fx, fy, cx, cy, xi, alpha`) following the Usenko et al. Double Sphere projection and valid-hemisphere domain constraints.

## 2026-08-31 — Motion Blur (`quality/motion_blur@v1`)

- Append `quality/motion_blur@v1`: single RGB-bound tri-state motion-blur label per timestamp in `quality/motion_blur` Parquet storage.

## 2026-08-22 — Flat-Hand-Mean MANO (`hand/mano_flat_mean@v1`)

- Append `hand/mano_flat_mean@v1` preserving source-native `use_pca=false, flat_hand_mean=true` MANO parameters (used by datasets such as H2O, HOI4D, HO3D, and H2O3D) without conflating zero-pose conventions with `hand/mano@v1`.

## 2026-08-18 — Initial Core 1.0 Central Registry

Registered initial 10 central schemas:
- `rgb/frames@v1`
- `camera_pose/pose9@v1`
- `camera_calibration/pinhole@v1`
- `camera_calibration/opencv_radtan5@v1`
- `camera_calibration/opencv_fisheye4@v1`
- `camera_calibration/fisheye624@v1`
- `hand/landmarks21@v1`
- `hand/joint_poses25@v1`
- `hand/wrist_pose@v1`
- `hand/mano@v1`
