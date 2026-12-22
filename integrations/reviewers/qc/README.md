# WMData Post-Conversion QC

This directory contains an independently installable, non-normative, replaceable integration subproject. It is outside WMData Core and does not participate in Package Core Conformance; whether to run it and which policy thresholds to apply are decided per downstream workflow.

Two read-only tools are provided:

- `scan_wmdata.py` (`wmdata-qc-scan`): runs the canonical Package Validator first, then applies an explicit QC policy to flag events in a standard WMData Dataset for human review;
- `visualize_wmdata.py` (`wmdata-qc-visualize`): renders a three-panel QC inspection video (fixed world 3D view on the left, fixed rear-follow 3D view on the top right, and RGB + 2D projection overlay on the bottom right, with Simplified Chinese HUD labels).

The yellow camera frustums in both 3D panels are constructed by unprojecting the four image corners through the active registered camera calibration—never drawn from a hardcoded decorative FOV. When calibration is missing, the camera frustum is omitted and only the yellow optical axis is drawn.

Both tools read strictly `dataset.json`, `meta/*.parquet`, and `data/` objects registered in the File/Extent catalogs. Any path escaping the Dataset Root fails closed, and writing outputs inside the Dataset Root is forbidden.

## Standard Coverage

| Standard Capability | Scanner | Visualizer |
|---|---|---|
| Multiple trajectories | Scans all trajectories (or a selected subset) | Selects by trajectory index or ID |
| Multiple RGB cameras / pixel domains | Evaluates every RGB Stream and all valid binding combinations | Selects one View via `--rgb-stream-id` |
| `rgb/frames@v1` | Frame intervals, timestamp gaps, optional full video decode and freeze detection | Plays back along canonical timestamps |
| `camera_pose/pose9@v1` | Per-Stream motion checks and temporal sync against each bound RGB Stream | Renders bound camera trajectory and orientation |
| Five calibration models across six registered schemas | Used across all projection checks | Projects `pinhole` v1/v2, `radtan5`, `fisheye4` (including `alpha`), `fisheye624`, and `double_sphere` |
| Missing calibration | Canonical Validator reports Core error while scanner records unavailable projection | Renders diagnostic 3D + RGB view and marks the 2D panel as uncalibrated |
| `hand/landmarks21@v1` | Wrist/non-wrist speeds, valid coverage, and 2D projection | 21-joint skeleton in 3D and 2D |
| `hand/joint_poses25@v1` | Wrist-root and joint speeds, plus 2D projection | 25-joint skeleton and wrist `-Z` orientation arrow |
| `hand/wrist_pose@v1` | Root speed; optional policy cross-check against landmarks | Reconstructed 6D-rotation wrist `-Z` orientation arrow |
| `hand/mano@v1` | `transl_ref` root speed and projection | Root position/orientation axes (never fabricates a mesh) |
| `hand/mano_flat_mean@v1` | `transl_ref` root speed and projection | Root position/orientation axes (never fabricates a mesh) |
| `hand/mano_wilor@v1` | `wrist_ref` wrist speed and projection | Fused wrist position and MANO rotation axes |
| Optional absent hand Streams | Recorded cleanly without flagging false anomalies | Displays no-hand-data indicator |
| Experimental Extensions | Listed for inventory without guessing semantics | Ignored without interpreting unknown schemas |
| Multi-File / multi-Extent Streams | Reads sequentially in logical sample order | Decodes selected RGB across video Files and Extents |

QC renders coordinate axes directly from the positions and rotations encoded in MANO Streams; full surface mesh reconstruction requires the external licensed MANO model files.

`camera_calibration/pinhole@v2` (Specification 1.2.0) uses the same geometric projection equations as `pinhole@v1` while permitting either RGB or depth pixel domains. RGB visualization continues to select calibration strictly via exact camera/pixel-domain bindings. Depth payload values, masks, dimensions, and valid calibration coverage are verified via `wmdata-validate --deep`; the current visualizer renders RGB and hand views.

Double Sphere projection and closed-form unprojection use the registered `fx, fy, cx, cy, xi, alpha` parameters following [Usenko et al.](https://arxiv.org/abs/1807.08957). Pixels or rays outside the valid model domain return invalid markers. Hand landmarks with `Z <= 0` that remain inside the valid Double Sphere field of view are rendered normally and do not trigger a false whole-hand-behind-camera error solely for lying behind the `Z = 0` plane.

## Installation

Install WMData Core, shared review assets, and this subproject from the repository root:

```bash
python -m pip install -e .
python -m pip install -e ./integrations/reviewers/assets
python -m pip install -e "./integrations/reviewers/qc[test]"
```

## Automated Scanning

```bash
wmdata-qc-scan \
  --dataset-root /path/to/published-wmdata \
  --report /path/outside-dataset/qc-report.json
```

For publication sign-off or first-pass audits, enable deep conformance, full video decode, and freeze detection:

```bash
wmdata-qc-scan \
  --dataset-root /path/to/published-wmdata \
  --deep-conformance \
  --decode-video \
  --detect-freezes \
  --report /path/outside-dataset/qc-report-deep.json
```

Default thresholds live in `policy.default.json`. Every report records the active policy ID, full resolved parameters, and policy SHA-256 digest; `conformance` and `qc_review_outcome` are reported as two independent conclusions.

## Visualization

```bash
wmdata-qc-visualize \
  --dataset-root /path/to/published-wmdata \
  --trajectory-index 0 \
  --qc-report /path/outside-dataset/qc-report.json \
  --event-id t00000-e0000 \
  --output /path/outside-dataset/review.mp4
```

When a trajectory contains multiple RGB Streams, multiple pose Streams, or multiple calibration Streams sharing the same pixel domain, disambiguate explicitly:

```text
--rgb-stream-id ... --pose-stream-id ... --calibration-stream-id ...
```

`--display-up -y` is purely a 3D viewport presentation choice: the WMData Core trajectory reference frame `R` guarantees a metric, right-handed, intra-trajectory stationary frame, without mandating a canonical up, forward, or gravity axis.

## Severity and Triage Boundaries

- Errors emitted by `wmdata-validate` represent canonical Standard conformance violations;
- `error` and `warning` severities emitted by `wmdata-qc-scan` represent human-review triage priorities under the chosen QC policy;
- exact timestamp synchronization between independent `wrist_pose` and `landmarks21` Streams is a default QC policy check rather than a Core requirement;
- absent hand Streams, out-of-frame hand landmarks, and low-motion intervals shorter than `500 ms` are logged for coverage or ignored without raising review flags;
- the all-non-positive-depth error flag applies only to full multi-joint hand geometries (`landmarks21` / `joint_poses25`)—a single `wrist_pose` or MANO root crossing the camera plane is counted diagnostically without claiming the entire hand lies behind the camera, and Double Sphere points remaining within the valid projection cone do not raise this error;
- neither tool ever mutates the Dataset or writes QC triage outcomes back into `trajectory` status fields.
