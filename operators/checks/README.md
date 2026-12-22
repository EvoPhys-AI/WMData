# Atomic Quality Checks

`wmdata-checks` packages 15 independently selectable quality-check operators. Each execution unit is identified by an operator ID such as `rgb_near_black` or `hand_unavailable`; pass `--operator ID` once or repeat it to combine multiple checks in a single run. Every check produces a single tri-state label Stream. The execution engine shares input decoding and intermediate feature computation across selected checks and atomically publishes a single new WMData Dataset version. Downstream window filtering policies are evaluated separately by [`wmdata-select`](../../integrations/selection/README.md). Across the repository, the [complete operator catalog](../README.md#complete-operator-catalog) comprises 17 built-in runnable operators.

`wmdata-checks` 0.3.0 consolidated five legacy quality packages into this unified package and removed their standalone CLIs. Legacy data contracts remain readable, while new runs use `wmdata-checks run` as documented below. Both CPU and CUDA backends share the same entry point, operator IDs, and output contracts. Passing `--backend cuda` enables NVDEC/CUDA pixel processing together with CUDA hand geometry, pose geometry, and integer capture-gap checks.

```text
WMData -> Atomic Checks -> WMData + Label Streams -> Selection Policy -> Training Window Index
               ^
     Pipeline Selection & Scheduling
```

## Check Catalog

| Operator ID | Label Field | Inputs and Semantics | Implementation |
|---|---|---|---|
| `rgb_near_black` | `near_black_exception` | RGB: near-black frames lacking usable visual structure | [Module](src/wmdata_checks/vision/rgb_near_black/) |
| `rgb_near_white` | `near_white_exception` | RGB: near-white frames lacking usable visual structure | [Module](src/wmdata_checks/vision/rgb_near_white/) |
| `rgb_stripe` | `color_stripe_candidate` | RGB: color-bar and multi-scale scanline artifact candidates | [Module](src/wmdata_checks/vision/rgb_stripe/) |
| `overexposure` | `overexposure_candidate` | RGB: full-resolution overexposed area candidates | [Module](src/wmdata_checks/vision/overexposure/) |
| `pose_static` | `pose_static_candidate` | Same-camera pose: sustained low camera motion | [Module](src/wmdata_checks/vision/pose_static.py) |
| `image_static` | `image_static_candidate` | Adjacent RGB frames: sustained low visual change | [Module](src/wmdata_checks/vision/image_static/) |
| `capture_gap` | `capture_gap_candidate` | Trusted capture timestamps: abnormal inter-frame timestamp gaps | [Module](src/wmdata_checks/vision/capture_gap.py) |
| `pose_jump` | `pose_jump_candidate` | `camera_pose`: single-step pose jump candidates (pose-only) | [Module](src/wmdata_checks/pose/pose_jump.py) |
| `hand_unavailable` | `hand_unavailable` | Hand tracking status, landmark completeness, and numerical validity | [Module](src/wmdata_checks/hand/hand_unavailable/) |
| `hand_motion` | `motion_outlier` | Hand trajectory: local hand-motion spike candidates | [Module](src/wmdata_checks/hand/hand_motion/) |
| `hand_bone` | `bone_length_jump` | Hand skeleton: adjacent-frame bone-length jump candidates | [Module](src/wmdata_checks/hand/hand_bone/) |
| `hand_out_of_frame` | `hand_out_of_frame` | Hand landmarks projected outside the camera frame (ignores occlusion) | [Module](src/wmdata_checks/hand/hand_out_of_frame/) |
| `wrist_consistency` | `wrist_landmark_inconsistent` | Mismatch between independent wrist pose and hand-skeleton wrist (explicit opt-in only) | [Module](src/wmdata_checks/hand/wrist_consistency/) |

Composite checks are registered separately:

| Operator ID | Label Field | Dependencies | Implementation |
|---|---|---|---|
| `joint_static` | `joint_static_candidate` | Low pose-motion interval evidence AND low image-change interval evidence | [Module](src/wmdata_checks/vision/joint_static.py) |
| `image_pose_conflict` | `image_static_pose_moving_candidate` | Low image-change interval evidence AND active pose-motion interval evidence | [Module](src/wmdata_checks/vision/image_pose_conflict.py) |

Composite checks join evidence over identical adjacent frame intervals before projecting contiguous duration thresholds; they cannot be formed by taking a logical AND over two already duration-filtered label Streams. The scheduler computes required interval evidence automatically without publishing unselected base check Streams.

Left/right hands, cameras, and annotation sources instantiate distinct operator bindings. For example, `hand_out_of_frame` instantiates separate bindings per hand side and camera while always emitting the `hand_out_of_frame` field. Source hand annotations and derived hand annotations must use explicit, separate bindings.

## Installation and Execution

From an isolated Python environment at the repository root:

```sh
python -m pip install -e . \
  -e integrations/reviewers/assets -e integrations/reviewers/qc \
  -e operators/_shared -e operators/checks
wmdata-checks list
wmdata-checks run \
  --input /data/base --output /data/checked-v1 \
  --dataset-version checked-v1 --work-dir /runs/checked-v1 \
  --config pipelines/configs/vision_checks.json
```

The `operators` list in a JSON config explicitly selects which checks run. Checks can also be selected on the command line via repeated `--operator ID` flags; if both CLI flags and a config `operators` list are supplied, they must match identically or the CLI fails with a conflict error. Parameters are grouped under `vision`, `hand`, and `pose`. `backend` accepts `cpu` (default) or `cuda`; `--backend` on the command line overrides the config file so the same preset works across both backends.

Selecting one or more checks directly from the CLI:

```sh
wmdata-checks run \
  --input /data/base --output /data/checked-v1 \
  --dataset-version checked-v1 --work-dir /runs/checked-v1 \
  --operator rgb_near_black --operator hand_unavailable --backend cpu
```

Keep a single `--operator` flag for single-check execution. When a Dataset has multiple cameras or multiple hand-annotation sources, specify target bindings in the JSON parameter file; each resolved target binding produces its own output Stream.

The CUDA backend requires Python 3.12+. Install the matching repository GPU extra inside the isolated environment:

```sh
python -m pip install -e . -e integrations/reviewers/assets -e integrations/reviewers/qc \
  -e operators/_shared -e 'operators/checks[gpu]'
CUDA_VISIBLE_DEVICES=0 wmdata-checks run \
  --input /data/base --output /data/checked-cuda-v1 \
  --dataset-version checked-cuda-v1 --work-dir /runs/checked-cuda-v1 \
  --config pipelines/configs/vision_checks.json --backend cuda
```

| Check(s) | Planned Execution under `--backend cuda` | Shared Intermediates |
|---|---|---|
| `rgb_near_black`, `rgb_near_white`, `rgb_stripe` | NVDEC + CUDA image kernels | Raw/downsampled RGB and extrema evidence (stripe features computed only when selected) |
| `overexposure` | NVDEC + CUDA pixel statistics | Native-resolution RGB |
| `image_static` | NVDEC + CUDA adjacent frame differences | Downsampled thumbnails and adjacent diffs |
| `pose_static` | CUDA FP64 geometry, speed, and interval reduction; CPU numerical boundary arbitration | No pixel decode |
| `capture_gap` | CUDA integer nanosecond deltas and threshold comparisons | No pixel decode |
| `pose_jump` | CPU only (no CUDA kernel; records `pose_series: cpu` in execution metadata) | No pixel decode; CuPy not required |
| `joint_static`, `image_pose_conflict` | CUDA frame differences and pose; CPU duration projection and boundary arbitration | Shares interval evidence with base checks |
| `hand_unavailable`, `hand_motion`, `hand_bone` | CUDA numerical and geometric checks | Parsed arrays and skeleton geometry per hand Stream |
| `wrist_consistency` | CUDA wrist Euclidean distance | Explicit or uniquely resolved synchronous wrist/hand pair |
| `hand_out_of_frame` | CUDA timestamp matching and camera projection | Camera intrinsics, pose, and per-side hand bindings |

CUDA pixel execution computes only the features required by the active operator subset; when the full pixel feature set is active, it reuses a `batch=8` CUDA graph. Each invocation owns isolated decoder and CUDA graph state without sharing temporal state across RGB Streams. Temporal continuity rules, composite check projection, and Dataset publication logic are shared across CPU and CUDA.

The NVDEC pixel backend requires 8-bit `yuv420p` video with even dimensions, BT.601 or unspecified color matrix, limited or unspecified color range, and codec/resolution within the active GPU's NVDEC capabilities, along with `analysis_max_side=192`. Preflight check failures raise an explicit error without silently falling back to CPU. Selecting only pose or capture-gap checks under `--backend cuda` requires CuPy and a CUDA device, does not load NVDEC, and decodes zero video frames during operator evaluation. GPU driver version, CuPy version, device model, and resolved execution paths are recorded under `execution` in both batch metadata and `operator_receipt.json` (plus `PyNvVideoCodec` when pixel checks run). Missing input evidence still yields `unknown`; a recorded CUDA execution plan does not imply numerical kernels ran on empty inputs.

The CUDA pose path runs in FP64 and delegates ill-conditioned Rotation6D inputs or threshold-boundary values within the floating-point error envelope to the reference CPU formula, recording `cuda_fp64_with_cpu_boundary`. Thresholds are never relaxed, and missing CUDA dependencies never silently fall back to CPU. Published labels match CPU identically, while diagnostic speed traces may differ in the last floating-point bit; the boundary envelope is an engineering safeguard rather than a formal proof over arbitrary IEEE-754 inputs.

```json
{
  "operators": ["overexposure", "image_static"],
  "backend": "cpu",
  "vision": {
    "stream_ids": ["rgb-left"],
    "clip_global_fraction": 0.1,
    "static_min_ms": 500
  },
  "ffprobe_timeout_seconds": 600
}
```

`vision.stream_ids` selects target RGB Streams, and `vision.pose_streams` optionally maps each RGB Stream ID to an explicit pose Stream ID. When omitted, only a unique pose Stream sharing the same trajectory and camera frame is accepted; missing pose evidence yields `unknown`, while ambiguous pose bindings fail closed. Supplied parameters must belong to the selected checks; unknown or inapplicable parameters raise an error.

The [Vision preset](../../pipelines/configs/vision_checks.json), [Hand preset](../../pipelines/configs/hand_checks.json), and [Pose preset](../../pipelines/configs/pose_checks.json) configure standalone `wmdata-checks` runs. Multi-step pipeline configurations for [`annotate.py`](../../pipelines/annotate.py) use a separate outer step schema and must not be mixed directly with check configs.

## Published Package Layout

```text
checked-v1/
├── dataset.json
├── meta/                            # Five catalog tables covering inherited and newly appended Streams
├── data/
│   ├── ...                          # Inherited source payloads
│   └── quality/<operator_id>/
│       └── <instance_digest>.parquet  # timestamp_ns + single tri-state label column
└── extensions/
    ├── registry.json                # Dataset-local contract registry
    ├── schemas/evophys/
    │   └── <operator_id>@v1.json
    └── checks/
        ├── configs/<digest>.json    # Per-instance parameters and resolved bindings
        └── batches/<digest>.json    # Execution plan, output Streams, and supporting references

/runs/checked-v1/                    # Outside the immutable Dataset Root
├── diagnostics.json                 # Scores, trigger reasons, and contiguous intervals
└── operator_receipt.json            # Publication and conformance validation receipt
```

Physical payload paths are always resolved via `meta/streams -> extents -> files.relative_path`. Inherited data and annotations retain their original Stream IDs. Output assembly uses an `.incomplete` staging directory and atomically materializes the final Dataset directory only after validation succeeds.

Re-run semantic and publication validation at any time with:

```sh
wmdata-checks validate /data/base /data/checked-v1
```

## Results and Limitations

- Every newly appended label Stream contains only `timestamp_ns` and one label column, governed by a Dataset-local `evophys/quality/<operator_id>@v1` contract registered under `extensions/`.
- Provenance records exact input bindings, operator ID, implementation identity, configuration digest, and supporting Streams. Distinct inputs or parameter sets produce distinct Stream instances while preserving immutable contracts.
- Vision checks and `hand_out_of_frame` emit labels on the target RGB timeline; hand quality checks emit labels on the hand observation timeline; `pose_jump` emits labels on the pose timeline. Downstream policies spanning timelines must declare explicit alignment rules.
- `true / false / unknown` mean positive detection, evaluated negative, and insufficient evidence, respectively. `unknown` must never be coerced silently to `false`, and `true` does not universally denote unusable data (for instance, static intervals may reflect normal task pauses).
- Diagnostic scores, contiguous intervals, and trigger reasons are written only to `work-dir` so single-label Stream contracts remain minimal.
- Within one check evaluation pass, multiple RGB checks share one video decode, `pose_static` and `capture_gap` decode no video, and selecting only `overexposure` skips stripe computation. Full CLI invocations still perform Core deep conformance checks and semantic recomputation, so video files may be probed or decoded more than once across the full publish-and-verify lifecycle.
- `validate` recomputes checks using the recorded backend and current source tree to verify publication consistency. CPU/CUDA parity is covered separately by [CUDA parity tests](tests/test_cuda_atomic.py); end-to-end throughput must be measured over complete CLI invocations rather than inferred from kernel microbenchmarks.

`pose_jump` event diagnostics are recorded in `diagnostics.json` inside `work-dir`. For architectural boundaries and migration details, see [Top-Level Design](../../docs/atomic-operators.md). Behavioral test coverage lives in [Vision tests](tests/test_vision_atomic.py) and [Hand tests](tests/). Passing structural schema validation does not by itself prove detector precision or downstream training gains.
