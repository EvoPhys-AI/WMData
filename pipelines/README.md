# WMData Annotation Pipelines

`pipelines/` provides runnable multi-step orchestration for WMData operators—taking an immutable published WMData Dataset as input and producing a new Dataset version that preserves all source Streams while appending derived Streams.

For single-step atomic quality checks, invoke [`wmdata-checks`](../operators/checks/README.md) directly:

```sh
wmdata-checks run --input /data/base --output /data/checked-v1 \
  --dataset-version checked-v1 --work-dir /runs/checked-v1 \
  --config pipelines/configs/vision_checks.json
```

[`vision_checks.json`](configs/vision_checks.json), [`hand_checks.json`](configs/hand_checks.json), and [`pose_checks.json`](configs/pose_checks.json) select atomic check subsets and publish a single Dataset version per run. Camera and hand-source bindings should be configured to match the target Dataset. Motion blur is produced by the standalone `motion_blur` operator step rather than inside `checks`; downstream selection policies bind its output Stream directly. Training-window exclusion rules are evaluated downstream by [`wmdata-select`](../integrations/selection/README.md).

When `operators/checks[gpu]` is installed, passing `--backend cuda` to `wmdata-checks run` activates the GPU execution paths for visual, hand, pose, and capture-gap checks while preserving identical check IDs, input bindings, and output structure; see [Installation and Execution](../operators/checks/README.md#installation-and-execution) for backend scope and input constraints.

`pipelines/annotate.py` orchestrates multi-step operator workflows across `checks`, `motion_blur`, and `global_pinhole_video`. Within a pipeline configuration, `operator: "checks"` invokes `python -m wmdata_checks.cli run` using a step-specific parameter file whose `operators` array lists concrete check IDs (for example, `["rgb_near_black", "hand_unavailable"]`). Agents running targeted checks can invoke `wmdata-checks` with those specific operator IDs directly without running a full multi-step pipeline.

```text
Raw files -> converters/<source> -> Canonical WMData Dataset
  -> Pipeline steps (checks batches, motion_blur, global_pinhole_video)
  -> WMData Dataset with derived Streams
```

Raw acquisition and canonical conversion happen upstream. External 21-joint hand-pose estimators (such as WiLoR) can publish `hand/landmarks21@v1` Streams directly via `wmdata_standard.dataset_output.write_dataset_version` before or alongside these pipeline steps. Window selection and model-specific training adaptation happen downstream. CPU/GPU check kernels are managed by each operator package; `annotate.py` owns step scheduling, intermediate Dataset staging, final publication, and step-level resume.

## Configuration and Execution

[`annotate.py`](annotate.py) passes `--input`, `--output`, `--dataset-version`, `--work-dir`, and `--config` to each configured step in order. [`annotation.json`](configs/annotation.json) and [`rgb_and_blur.json`](configs/rgb_and_blur.json) provide reference multi-step templates (for example, running `rgb_near_black`, `rgb_near_white`, and `rgb_stripe` in a `checks` batch followed by standalone `motion_blur` in its own inference environment).

```sh
python pipelines/annotate.py \
  --input /data/base --output /data/annotated-v1 \
  --dataset-version annotated-v1 --work-dir /runs/annotated-v1 \
  --config pipelines/configs/annotation.json --dry-run
```

`--dry-run` prints the resolved commands without writing files or launching operators. Configure target devices and local ARNIQA weight paths for `motion_blur`, activate the isolated Python environment(s) containing the required operator packages, and remove `--dry-run` to execute.

| Step Field | Meaning |
|---|---|
| `operator` | Step type to run: `checks` (batch of atomic checks), `motion_blur`, or `global_pinhole_video` |
| `config` | Path to the operator's JSON config file (relative paths resolve from the pipeline config directory) |
| `python` | Optional Python interpreter path for this step; defaults to the interpreter running `annotate.py` |

Different steps may specify distinct `python` interpreters to isolate dependencies (for instance, separating `wmdata-checks` from `wmdata-motion-blur` inference dependencies). Enable GPU execution for a `checks` or `global_pinhole_video` step via `"backend": "cuda"` in that step's JSON config. Steps execute sequentially in configuration order, and `global_pinhole_video` can be appended as the final step when rectified pinhole RGB Streams are needed. See [WMData Operators](../operators/README.md) for per-operator algorithms and constraints.

## Artifacts and Resume Semantics

```text
/data/annotated-v1/            # Final published WMData Dataset
/runs/annotated-v1/
├── contract.json              # Input metadata digest, step configs, code digests, and step plan
├── datasets/                  # Intermediate Dataset versions published by non-terminal steps
├── runs/<step>/               # Operator-internal diagnostics, receipts, and audit artifacts
├── logs/<step>.log
├── completed/<step>.json      # Completion receipt and output metadata digest per finished step
└── complete.json              # End-to-end pipeline completion receipt
```

- After every step succeeds, `annotate.py` verifies Dataset identity and standard catalog metadata; operator-specific semantic validation is enforced by each operator entry point.
- Re-running the exact same command resumes from completed steps whenever input metadata digests, step configurations, and operator code digests (covering Python modules, JSON parameter assets, and `.cu` sources) match identically, handing off the first unfinished step to its operator.
- Whenever input Datasets, step configurations, or model weights change, supply fresh `--work-dir` and `--output` paths; conflicting resume state fails closed.
- Step resume relies on published Dataset version immutability and does not re-traverse or re-hash inherited video files between steps. Run `wmdata-validate --deep` explicitly for a full physical payload audit.
- Execution stops immediately on the first failing step while preserving logs and already completed intermediate versions. If an interrupted step left non-resumable work-dir state, rerun using a fresh work directory and output path.
