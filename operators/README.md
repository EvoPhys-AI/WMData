# WMData Operators

WMData provides **17 built-in runnable operators**: 15 atomic quality checks packaged in `wmdata-checks` plus two standalone operators (`motion_blur` and `global_pinhole_video`). Each execution unit takes an **operator ID + input Dataset + target Stream/binding + parameters**—for example, running `rgb_near_black` and `hand_unavailable` on a Dataset and publishing a new Dataset version. When a Dataset contains multiple cameras, left/right hands, or multiple hand-annotation sources, bindings should be specified explicitly (or resolved unambiguously from Dataset metadata when unique).

Operators produce quality labels or derived Streams; pipelines select operators and share input reads/computation; downstream policies decide whether a training window is kept. `checks` is the package and unified CLI entry point for the 15 atomic quality checks, and `_shared` is the shared support library—neither counts as a separate operator. For architectural boundaries, see [Top-Level Design](../docs/atomic-operators.md).

```text
WMData -> Operator produces derived Streams -> New WMData version -> Policy -> Training window index
           ^ Pipeline selects operators, shares reads, and publishes atomically
```

## Complete Operator Catalog

The first 15 operators in the table below run via `wmdata-checks run --operator ID`; the last two run via their own standalone CLIs.

| Operator ID | Inputs | Judgment or Output |
|---|---|---|
| `rgb_near_black` | RGB | Near-black frames lacking usable visual structure |
| `rgb_near_white` | RGB | Near-white frames lacking usable visual structure |
| `rgb_stripe` | RGB | Color-bar and scanline artifact candidates |
| `overexposure` | RGB | Large-area overexposure candidates |
| `image_static` | Adjacent RGB frames | Sustained low visual change across frames |
| `pose_static` | Same-camera pose | Sustained low camera-pose motion |
| `capture_gap` | Trusted capture timestamps | Abnormal inter-frame timestamp intervals |
| `pose_jump` | `camera_pose` | Single-step camera-pose jump candidates (pose-only; no video decode) |
| `joint_static` | RGB + same-camera pose | Simultaneous sustained low visual change and low camera motion |
| `image_pose_conflict` | RGB + same-camera pose | Static image while camera pose reports motion |
| `hand_unavailable` | Hand status and landmarks | Failed hand observation, incomplete landmarks, or non-finite values |
| `hand_motion` | Hand trajectory | Local hand-motion spike candidates |
| `hand_bone` | Hand skeleton | Adjacent frame bone-length jump candidates |
| `hand_out_of_frame` | Hand landmarks + camera calibration/pose | Per-hand, per-camera projected out-of-frame status (does not evaluate occlusion) |
| `wrist_consistency` | Independent wrist pose + hand skeleton | Same-timestamp wrist position mismatch (runs only when explicitly selected) |
| [`motion_blur`](motion_blur/README.md) | RGB + same-camera pose | Motion-guided visual blur detection producing `quality/motion_blur@v2` |
| [`global_pinhole_video`](global_pinhole_video/README.md) | Double Sphere RGB + calibration | Rectified global pinhole RGB video and matching pinhole calibration |

`motion_blur` is produced exclusively by its standalone operator (`wmdata-motion-blur`) and is not registered inside `checks`. Downstream selection policies read its `quality/motion_blur@v2` Stream directly alongside labels from `wmdata-checks`.

External 21-joint hand-pose estimators (such as WiLoR) are not bundled as built-in operators; they can publish `hand/landmarks21@v1` Streams directly via `wmdata_standard.dataset_output.write_dataset_version`, after which `hand_unavailable` and the other hand checks can evaluate those Streams.

## Running Selected Operators

Both single-operator requests (e.g., running only `rgb_near_black`) and multi-operator requests (e.g., running `rgb_near_black` and `hand_unavailable` together) use the same CLI:

```sh
wmdata-checks run \
  --input /data/base --output /data/checked-v1 \
  --dataset-version checked-v1 --work-dir /runs/checked-v1 \
  --operator rgb_near_black --operator hand_unavailable \
  --backend cpu
```

Pass a single `--operator` flag to run one check. Add `--config` when restricting cameras, hand-annotation sources, or thresholds; see [Atomic Quality Checks](checks/README.md) for binding rules. Each check owns an independent rule, output label Stream, and validation contract; when multiple checks are selected in one invocation, they share input decoding and intermediate features and publish a single new Dataset version atomically.

The two standalone operator commands are `wmdata-motion-blur` and `wmdata-global-pinhole-video`; see their respective READMEs linked above for environment setup, configuration, and input requirements.

## Installing and Running Quality Checks

[`wmdata-checks`](checks/README.md) supports `--backend cpu|cuda` (defaulting to `cpu`). Fourteen of the 15 checks provide CUDA execution paths, and composite checks share underlying image and pose evidence. `pose_jump` is CPU-only: under `--backend cuda` it still executes on CPU and records that execution path explicitly in the batch receipt. `pose_static` computes FP64 geometry and interval speeds on CUDA while delegating numerical threshold-boundary cases to the CPU reference formula so label decisions match identically. `capture_gap` evaluates integer nanosecond timestamp differences on GPU.

Composite checks join per-interval base evidence before projecting contiguous durations. Each label is produced in one canonical place without maintaining duplicate summary copies. Within a single evaluation pass, multiple RGB checks share a single video decode, whereas pose-only and capture-gap checks do not decode video. Full CLI runs still execute Core deep conformance checks (which may probe/decode video) and recompute check semantics during validation.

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

The [Vision preset](../pipelines/configs/vision_checks.json) selects visual checks; the [Hand preset](../pipelines/configs/hand_checks.json) selects hand checks without enabling `wrist_consistency`; the [Pose preset](../pipelines/configs/pose_checks.json) selects `pose_jump`. When a Dataset contains multiple cameras or multiple hand-annotation sources, configure explicit bindings as documented in [Atomic Quality Checks](checks/README.md).

For GPU execution, install `operators/checks[gpu]` following the [installation guide](checks/README.md#installation-and-execution) and append `--backend cuda` to the command. Pixel operators use NVDEC/CUDA, while hand geometry, pose geometry, and capture-gap operators use CUDA; metadata loading, duration projection, pose numerical boundary arbitration, and publication conformance remain on CPU.

[`global_pinhole_video`](global_pinhole_video/README.md) also offers optional CUDA remapping while keeping video decoding and `libx264` CRF encoding on CPU. Enabling a GPU backend does not guarantee lower wall time on every input resolution or codec profile; always measure end-to-end runtime including host-device transfers and publication. Note that while the CUDA pose and capture-gap paths have passed full parity verification, the CUDA video remapping path remains experimental pending root-cause analysis of an intermittent post-encoding pixel discrepancy.

## Migrating from Legacy Entry Points

`wmdata-checks` 0.3.0 consolidated five legacy quality packages (`rgb_exception`, `vision_quality`, `hand_quality`, `hand_visibility`, and `hand_gpu`) and removed their standalone package entry points without legacy command aliases. Historical data contracts and previously published Datasets remain readable without rewriting.

New runs use `wmdata-checks run --operator ID --backend cpu|cuda` with repeated `--operator` flags or a JSON configuration file. Map fields from legacy multi-column tables to the corresponding atomic operator IDs above; new runs publish single-label contracts rather than legacy multi-column tables. Note that `rgb_stripe` has updated semantic scope compared to the legacy stripe check, so review its parameters when migrating configurations.

`_shared/` provides shared publication and geometry helpers and is not registered as an operator. For repository-wide Python package dependencies, see [Python Package Inventory](../docs/python-packages.md). For multi-step orchestration and resume support, see [Pipelines](../pipelines/README.md).

## Output Conventions

- Input Datasets are read-only. Outputs publish a new `dataset_version` while preserving all existing Streams and keeping published versions immutable.
- Single-label check outputs use Dataset-local contracts, recording input bindings, method IDs, code hashes, and configuration digests in provenance.
- `true / false / unknown` denote positive detection, negative detection, and insufficient evidence, respectively. A `true` label (such as static video/pose) does not automatically imply corrupted data, and `false` does not guarantee ground-truth annotation accuracy.
- Vision and `hand_out_of_frame` checks use the target RGB timeline, hand quality checks use the hand observation timeline, and `pose_jump` uses the pose timeline. Downstream policies own cross-timeline alignment and window aggregation.
- Diagnostic scores, trigger reasons, and contiguous intervals stay in `work-dir` outside the Dataset. Model weights and inference dependencies are managed by each operator's runtime environment.
- Label conformance validation, window selection, and downstream training impact are distinct verification stages. [`wmdata-select`](../integrations/selection/README.md) emits window selection decisions only and never runs training.
