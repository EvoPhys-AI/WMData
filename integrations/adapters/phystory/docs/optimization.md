# WMData -> Training: Portable Optimization Presets

This guide documents the portable optimization presets and pipeline configuration helpers in `wmtrain`, reusing the mainline encoding algorithms without duplicating external model repositories, checkpoints, or standalone VAE forks. The `pipelined` execution mode in `wmtrain` combines lossless asynchronous BF16 shard compression, four-thread sequential frame transformation, pinned Target staging, a Target-only prefix buffer, and bounded streaming publication copies, together with copyable JSON templates, a CPU-only config generator CLI, and early validation rejecting unsupported Target batch sizes.

## Choosing an Encoding Preset

| Encoding Config | Supported Entry Points | Explicitly Enabled Options |
| --- | --- | --- |
| `examples/encoding.json` | `encode` / `run` / `batch` / `pipeline` | Reference BF16 baseline, `vae_fusion=none` |
| `examples/encoding_fast.json` | `encode` / `run` / `batch` / `pipeline` | `exact_u8`, channels-last, norm/spatial fusion, T33 cuDNN search limit=4 |
| `examples/encoding_pipelined.json` | **`pipeline` with `execution=pipelined`** | `fast` options + `frame_prefetch=64` + pipelined scheduling hooks |

All three presets keep `Memory batch=8`, `Target batch=1`, and blank-Target caching disabled. Passing `encoding_pipelined.json` alone to `wmtrain encode` applies only its JSON encoding fields; the pipelined scheduling hooks are installed exclusively when running `wmtrain pipeline` with `execution=pipelined`. CPU preparation, image decoding/resizing, shard compression, and publication remain on CPU, and there is no CPU fallback for VAE encoding. All optimization presets are explicit opt-ins leaving the `baseline` default unchanged.

Copy the example templates and fill in your local model asset directory, prompt embedding path, architecture-specific `build_directory`, and explicit source Stream IDs. For full pipeline runs, each entry in `jobs.json` must specify its policy group `family` (`xr_headset`, `teleop_studio`, `egodex`, `egoverse`, or `holoassist`), `annotation_deltas`, and complete quality `bindings` (matching the `jobs` section of `examples/pipeline.json`; minimal `prepare`-only job lists with bare Stream IDs are rejected by `pipeline`). `configure-pipeline` accepts either a dedicated full-job list or a template JSON containing a top-level `jobs` array:

```bash
wmtrain configure-pipeline --jobs /path/to/edited-pipeline-template.json \
  --encoding /path/to/edited-encoding_pipelined.json \
  --prepare-options /path/to/prepare.json --context-config /path/to/context.json \
  --execution pipelined --device 0 --publish-workers 16 \
  --output-root /path/to/durable/jobs --scratch-root /path/to/node-local/scratch \
  --state-root /path/to/state --output-config /path/to/run/pipeline.json

# configure-pipeline writes JSON only: it does not import Torch, read Datasets,
# initialize CUDA, or allocate cluster nodes. After verifying GPU ownership,
# idle device status, dependencies, and mounts, launch the pipeline explicitly:
wmtrain pipeline --config /path/to/run/pipeline.json
```

`configure-pipeline` never guesses Stream bindings, backfills missing labels, or rewrites storage paths. `prepare.json` accepts only `ready` trajectories by default; accepting `partial` trajectories must be enabled explicitly in `prepare.json` or per-job `prepare_options`. Each GPU runs one independent process with one persistent VAE encoder; for multi-GPU hosts, partition `jobs` across processes with mutually disjoint `state_root`, `scratch_root`, `output_root`, and `build_directory` paths. `publish_workers=16` reflects the historical benchmark setup below rather than a universal optimum across all storage backends.

## Historical Eight-GPU Steady-State Benchmark Scope

Measured on 2026-10-28 on a single node equipped with eight CUDA workstation GPUs, reusing resident VAE processes and autotuning caches across interleaved ABBA phases. Every phase processed the exact same 32 complete sources (`60,960` model frames) spanning `egodex`, `egoverse`, and `holoassist`:

| Phase | Node Wall Time (s) | Model Frames / s | Standalone Post-Run Readback (s) |
| --- | ---: | ---: | ---: |
| A0 (`fast` baseline) | 210.718774 | 289.295533 | 12.146567 |
| B1 (`pipelined`) | 103.802511 | 587.269032 | 11.937591 |
| B2 (`pipelined`) | 101.999681 | 597.648929 | 12.146831 |
| A3 (`fast` baseline) | 207.148026 | 294.282312 | 12.652050 |

Reported node wall time includes delta composition, preparation and quality snapshotting, VAE encoding, six policy groups / nine experiment reference views, **object-storage publication, and local scratch cleanup**. It excludes initial warmup, first-time model load / JIT compilation, and the standalone post-run full-dataset readback pass (though the live pipeline still performs its standard post-scratch bounded readback on the first non-empty source per policy family). Thus these numbers represent warm steady-state node throughput rather than cold-start end-to-end runtime. The aggregate ABBA speedup is `2.030429x` (and `1.995597x` comparing shortest A against longest B), so speedups should be treated as approximately `2x` on this workload rather than guaranteed strictly above `2x` across all hardware or load conditions.

Across all 64 paired A/B source runs in the ABBA experiment, every discrete selection artifact and every encoded BF16 latent shard matched **bit-for-bit**. A separate lifecycle test verified four complete sources plus drain-and-resume across two remaining sources with zero duplicate or dropped outputs and exact output parity. Note that this ABBA comparison isolates pipelined scheduling on top of the `fast` VAE preset; numerical tolerances between `fast` fusion and the unfused `baseline` preset remain governed by their own kernel parity checks. Speedup ratios from earlier 129-frame micro-benchmarks or different GPU architectures must not be multiplied together with these steady-state ratios.

## Extrapolation Bounds for Multi-Node Scaling

Under linear scaling across 32 identical GPUs with balanced per-GPU workloads and no CPU, network, or shared object-storage bottleneck, the eight-GPU measurement above extrapolates to roughly **2,349–2,391 model frames/s** (approximately 4,439–4,518 identically distributed sources per hour). Treat this strictly as an upper-bound linear projection rather than a measured 32-GPU benchmark or full-corpus ETA. Separate CPU-only nodes do not automatically contribute throughput to GPU encoding workers:

Each `pipelined` GPU worker spawns four image-transform threads alongside video decode/clip/pin prefetching, an asynchronous shard-compression worker, and preparation/publication file-copy threads—capping Torch/BLAS native thread pools to 1 thread does not mean a worker consumes only a single CPU core. Because all of those stages execute inside the same process and host as the GPU encoder, extra remote CPU-only nodes do not offload in-process worker threads. Always measure host CPU core saturation, memory bandwidth, video decode throughput, and shared object-storage ingress directly on the target GPU nodes rather than summing parallel thread CPU times or scaling shared storage bandwidth linearly by `32 / 8`.

All invariant training semantics remain unchanged under `pipelined`: 30 fps model timeline, 2 fps Memory timeline, standard two-step BF16 rounding, immutable quality snapshots, latent cache/View identity checks, and causal Policy rules (`Target = C`, `Context = strictly past B + C`, `A` and `review` excluded from training, `unknown` never coerced automatically to `C`), with no batch-size, precision, or blank-cache relaxations. Portable CPU and wheel packaging checks do not replace live GPU verification on new model checkouts, PyTorch/CUDA releases, or GPU architectures.
