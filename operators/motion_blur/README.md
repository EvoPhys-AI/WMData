# Motion Blur Operator

`wmdata-motion-blur` reads an RGB Stream and its same-camera `camera_pose` Stream to produce frame-aligned `quality/motion_blur@v2` labels. Fast camera rotation first proposes candidate motion intervals, and visual quality/sharpness scoring confirms actual motion blur.

## Inputs and Outputs

Each target RGB Stream must resolve to a single complete video Extent with a unique camera/pixel-domain binding and an available pose Stream on the same camera frame. The pose Stream must contain at least two contiguous valid samples; cropped, shared-file, or multi-Extent RGB Streams are currently unsupported.

RGB and pose `timestamp_ns` values share the canonical trajectory time origin; video PTS values are used strictly for frame-accurate decoder seeking. Invalid pose samples split contiguous segments, and candidate interval padding is bounded within each valid pose segment.

The output preserves all existing Dataset Streams and appends a new quality Stream in the published Dataset version:

| Column | Semantics |
|---|---|
| `timestamp_ns` | Exact timestamp of the bound RGB frame |
| `motion_blur` | Tri-state label: `true`, `false`, or `unknown` |

## Processing Logic

```text
Contiguous valid pose segments
  -> Angular velocity from adjacent rotations + 5-sample median smoothing
  -> >= 90 deg/s sustained for >= 0.2 s, padded by 0.5 s on each side
  -> Mapped onto RGB timestamps and exact video PTS
  -> ARNIQA/CSIQ perceptual quality score + Laplacian/Tenengrad sharpness
  -> Local baseline comparison and minimum duration filter
  -> Per-frame tri-state labels -> New WMData Dataset version
```

Visual confirmation requires all three conditions simultaneously over a contiguous duration of at least `0.05 s`: quality drop `>= 0.02`, Laplacian ratio `<= 0.60`, and Tenengrad ratio `<= 0.90`, evaluated against an `8 s` local baseline window with a `0.25 s` guard band.

Frames covered by valid pose segments that do not intersect any motion candidate interval are labeled `false` without invoking the visual scoring network. Frames inside candidate intervals are labeled `true` when visual evidence confirms blur and `false` when evaluated without sufficient blur evidence. Frames outside valid pose coverage or inside inter-segment pose gaps are labeled `unknown`. Runtime or decoding failures raise an explicit error.

A `false` label means camera-motion-induced blur was not detected by this operator; it does not rule out defocus blur or independent hand/object motion blur while the camera is stationary.

## Source Modules and Parameters

The [underlying detection modules](src/video_preprocess/) are bundled directly in this package.

| Module | Responsibility |
|---|---|
| [run.py](src/wmdata_motion_blur/run.py) | Candidate generation, timeline binding, detector bridge, and Dataset publication |
| [pose.py](src/video_preprocess/motion_blur/pose.py) | Pose angular-velocity candidate proposal |
| [arniqa.py](src/video_preprocess/motion_blur/arniqa.py) | ARNIQA quality network and weight loading |
| [features.py](src/video_preprocess/motion_blur/features.py) | Laplacian/Tenengrad sharpness and local baseline statistics |
| [detector.py](src/video_preprocess/motion_blur/detector.py) | Temporal blur evidence confirmation |
| [pipeline.py](src/video_preprocess/motion_blur/pipeline.py) | Video decoding, batched scoring, and detection orchestration |
| [rgb24.py](src/video_preprocess/rgb24.py) | Reference uint8 RGB preprocessing |
| [validate.py](src/wmdata_motion_blur/validate.py) | Label schema, frame count, timestamp, provenance, and source-preservation checks |

The [default configuration](configs/default.json) preserves the reference algorithm thresholds and weight digests. Before running, configure `quality.device`, `encoder_weights`, and `regressor_weights` (model weights are supplied externally and are not distributed in this repository). Under the default `cpu_tensor` preprocessing backend, image resizing and normalization run on CPU, while ARNIQA scoring can run on CUDA, MUSA, or CPU.

When scoring on CUDA under `cpu_tensor`, sharpness extraction converts RGB to grayscale on CUDA in chunks of at most `2^23` pixels (bounding temporary GPU memory regardless of segment length) before running the reference CPU resize and sharpness reductions, and reuses a single stacked RGB batch across quality and sharpness paths. Custom scorers overriding `prepare_frames` retain their public hook. CPU, MUSA, and zero-candidate paths retain their exact baseline behavior, thresholds, FP32 precision policy, and weights.

`cuda_tensor` is an opt-in NVIDIA CUDA preprocessing backend (disabled by default) requiring both `[inference]` and `[cuda-preprocess]` extras under a verified Torch 2.13 / torchvision 0.28 CUDA 13 environment; enabling it on unverified versions raises an explicit error without fallback. It reproduces the CPU `uint8` anti-aliased resize integer weights, per-axis `uint8` rounding, and FP32 normalization directly on GPU—generating full-scale and half-scale model tensors plus the 180-px short-side grayscale thumbnail on CUDA, and passing only that small grayscale thumbnail to the CPU sharpness statistics. Source upload and horizontal intermediate buffers each process row strips capped at `32 MiB` (excluding caller input/output tensors and filter-coefficient caches). Torch and CuPy share a single producer CUDA stream synchronized with the scoring stream via CUDA events. Each scorer receipt records `cuda_preprocess_version`, which must be bumped in Python whenever `.cu` kernels change; resuming across CPU and CUDA preprocessing backends or across different `cuda_preprocess_version` values is rejected.

## Reference Commands

```sh
python -m pip install -e . -e 'operators/motion_blur[inference]'
python operators/motion_blur/run.py \
  --input /data/base --output /data/blur-v2 \
  --dataset-version blur-v2 --work-dir /runs/blur-v2 \
  --config /path/to/motion-blur.json
python operators/motion_blur/validate.py /data/base /data/blur-v2
```

FFmpeg and `ffprobe` are required. The runner executes `prepare -> detect -> integrate` and skips neural network initialization when pose motion produces zero candidate intervals. Inspect per-stage flags via `python operators/motion_blur/run.py <stage> --help`.

Candidate intervals, visual score traces, and unknown-coverage intervals are written to `work-dir`. Any pre-existing `v1` blur Streams remain untouched; downstream consumers must select `quality/motion_blur@v2` by schema or Stream ID and must never relabel `v1` Streams as `v2`.

### Enabling Native CUDA Preprocessing

Prepare an isolated Python environment with matching Torch 2.13 / torchvision 0.28 CUDA 13 builds, then install from the repository root:

```bash
python -m pip install -e . -e 'operators/motion_blur[inference,cuda-preprocess]'
```

Copy [configs/default.json](configs/default.json) to a local config file, set `quality.preprocessing_backend="cuda_tensor"` and `quality.device="cuda:0"`, and supply local paths for `encoder_weights` and `regressor_weights`. To match the benchmark configuration below, keep `batch_size=16`, `prefetch_batches=2`, `cpu_threads=8`, and `precision_policy="strict_fp32"`. Run via `wmdata-motion-blur` (or `operators/motion_blur/run.py`) using fresh, disjoint `--output` and `--work-dir` paths.

Verified target environment: single CUDA 13 workstation GPU, Torch `2.13.0+cu130`, torchvision `0.28.0+cu130`, CuPy `14.2.0`, and AVX512 CPU reference dispatcher. Bitwise parity and throughput numbers are not guaranteed automatically across untested GPU architectures or CPU dispatchers. CuPy compiles `resize_uint8.cu` at runtime via NVRTC using the CUDA 13 runtime and driver (PyNvVideoCodec is not required; RGB decoding continues to use PyAV on CPU).

### Running CPU and CUDA Tests Separately

Run the portable CPU regression suite from the repository root with live GPU testing disabled:

```bash
env -u WMDATA_BLUR_CUDA_TESTS CUDA_VISIBLE_DEVICES='' \
  PYTHONPATH=src:operators/motion_blur/src \
  python -m pytest operators/motion_blur/tests -rs
```

Environments without Torch skip Torch-dependent tests, and environments outside Torch 2.13 / torchvision 0.28 skip version-pinned filter-coefficient oracle tests; live GPU tests are skipped unless explicitly enabled. Skipped tests do not constitute CUDA verification. After confirming an allocated, idle CUDA GPU, run the full CUDA gate:

```bash
CUDA_VISIBLE_DEVICES=<allocated-gpu> WMDATA_BLUR_CUDA_TESTS=1 \
  PYTHONPATH=src:operators/motion_blur/src \
  python -m pytest operators/motion_blur/tests -rs
```

On the verified target environment, the full suite completes with `113 passed, 0 skipped`.

## Device Precision Policy

`quality.precision_policy` defaults to `strict_fp32`, enforcing highest-precision FP32 matrix multiplication and disabling TF32 on both MUSA (`muDNN` TF32 off) and CUDA (`matmul`/`cuDNN` TF32 off). Because default MUSA TF32 settings previously introduced score drift beyond the CPU parity tolerance, precision flags are configured explicitly prior to scoring and recorded in per-video scorer metadata. `runtime_default` preserves ambient runtime flags strictly for legacy baseline comparisons; the precision policy is part of the run fingerprint, preventing mixed-policy resume runs.

## Native CUDA Preprocessing Validation Scope

Benchmarked on 2026-10-23 on a single CUDA 13 workstation GPU comparing `quality.preprocessing_backend="cuda_tensor"` against the `cpu_tensor` baseline (already including bounded CUDA grayscale conversion and shared RGB batch stacking), under Torch `2.13.0+cu130`, torchvision `0.28.0+cu130`, CuPy `14.2.0`, 8 pinned CPU cores, `batch_size=16`, `prefetch_batches=2`, and `strict_fp32`, with identical weights, thresholds, decoding, and sampling.

Two real `1920x1456` stereo RGB/pose/calibration benchmark recordings were evaluated using cold-process ABBA runs (measuring process import, weight load, `prepare/detect/integrate`, operator validation with `deep=False`, and process exit, without flushing OS page cache):

| Subset | Baseline A (s) | CUDA Candidate B (s) | Median Wall-Time Reduction |
| --- | --- | --- | ---: |
| Stereo 1,744 RGB frames | 23.0644, 22.5692 | 13.1083, 13.0777 | 42.62% |
| Stereo 4,068 RGB frames | 46.6445, 47.0135 | 24.0977, 23.9882 | 48.66% |

The timings above exclude standalone stock Core `deep=True` validation (which ran separately in `13.288/13.258 s` for the smaller recording and `27.579/27.642 s` for the medium recording with 0 errors and 0 warnings).

Across both B runs and the trailing A run compared against the initial A run, all numerical features, sharpness series, temporal baselines/MADs, decision windows, bindings, and published tri-state labels matched bit-for-bit—excluding only the two runtime telemetry fields `quality_trace.scoring_runtime_s` and `score_refinement.runtime_s` (`12 true / 1,732 false` on the smaller recording; `4,068 false` on the medium recording). An additional 64-frame `1280x960` real-video batch-tail parity check (`16/16/16/15/1`) produced zero numerical difference across resized views, strides, sharpness, and model scores.

In addition to the 113 operator regression tests, 84 pixel-exact kernel primitive checks and 11 compute-sanitizer memcheck tests passed with zero device errors. Under a synthetic single-frame 8K stress test, the largest single strip allocation request was `33,546,240 B` (`< 32 MiB`), with CuPy pool peak usage of `85,344,768 B` (`112,050,688 B` reserved); full pipeline VRAM and host RSS depend on model weights and batch prefetch settings.
