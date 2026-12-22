# WMData -> PhyStory Training Adapter (`wmtrain`)

`wmdata-phystory` (CLI entry point `wmtrain`) is an independently installable adapter that transforms published WMData Datasets into PhyStory indexed BF16 latent shards, immutable quality snapshots, and runtime A/B/C Policy Views. It does not bundle raw-source converters, model weights, training model checkpoints, datasets, credentials, or cluster job schedulers, and it never mutates WMData Core, source Datasets, canonical labels, timestamps, or provenance.

```text
published WMData + explicitly selected annotation deltas
  -> private local work view -> 30 fps plans + immutable quality snapshot
  -> persistent VAE -> indexed BF16 latent shards (encode once)
  -> Policy selection -> C Targets + strictly past B/C Context -> training Dataset
```

## Installation and Model Boundary

Install from the repository root. The `[runtime]` extra requires a PyTorch build matching your CUDA environment; CPU planning, policy evaluation, and readback tests also use PyTorch without initializing CUDA.

```bash
python -m pip install -e . -e 'integrations/adapters/phystory[runtime,test]'
wmtrain --help
export WMTRAIN_MODEL_ROOT=/path/to/compatible/PhyStory
```

`WMTRAIN_MODEL_ROOT` must point to a compatible PhyStory checkout containing its `diffsynth` package (not a checkpoint weights directory). Install that model checkout's dependencies; an arbitrary upstream `diffsynth` package is not guaranteed to be compatible. `encoding.model_dir` separately points to the Wan2.2-TI2V-5B VAE asset directory (or falls back to `WMTRAIN_MODEL_DIR_DEFAULT` when set), and `encoding.prompt_emb_source` points to a caller-supplied `.pt` prompt embedding matching the training prompt. Encoding loads only the VAE and reuses the supplied prompt embedding—it never loads the DiT backbone or re-encodes text. FFmpeg, `ffprobe`, the CUDA toolkit, and a working C++/CUDA compiler toolchain are required; VAE encoding never silently falls back to CPU or MUSA.

Supported `WMTRAIN_*` runtime environment variables:

- `WMTRAIN_MODEL_ROOT`: external PhyStory repository root providing `diffsynth`.
- `WMTRAIN_MODEL_DIR_DEFAULT`: default asset directory for Wan2.2-TI2V-5B when `encoding.model_dir` is omitted.
- `WMTRAIN_PATH_REMAP_FROM` and `WMTRAIN_PATH_REMAP_TO`: runtime path-prefix remapping across storage mounts without rewriting published JSON/Parquet indices.
- `WMTRAIN_INDEXED_LATENT_CACHE_MAX_VIDEOS` and `WMTRAIN_INDEXED_LATENT_CACHE_MAX_BYTES`: per-worker LRU cache bounds for open indexed latent shards during dataset loading.

`wmtrain/model/` contains only preprocessing, camera geometry, indexed latent readback, and loader helpers; neural network definitions are imported from the external model checkout. See [NOTICE](NOTICE) for attribution and license terms.

## Inputs, Alignment, and Invariant Training Semantics

- `jobs` explicitly declare `package_root`, `rgb_stream_ids`, `hand_stream_ids`, and a unique job `id`. Streams are never auto-selected from directory names, first-matching schemas, or implicit model preferences. Camera pose must uniquely match the target RGB Stream's `camera_frame_id`, and calibration must uniquely match both camera frame and `pixel_domain_id`.
- Required inputs are `rgb/frames@v1`, `camera_pose/pose9@v1`, and a matching supported calibration (`pinhole`, `opencv_radtan5`, `opencv_fisheye4`, or `fisheye624`). Explicitly selected hand Streams use `hand/landmarks21@v1` (at most one Stream per hand side). Each RGB Stream must currently map to a single video Extent. During preparation, `ffprobe` scans each video File once in decode order to map Extent frame indices to exact PTS values—supporting mid-file Extent starts and frame skips while failing closed on missing, ambiguous, or non-monotonic physical frame order. Taking the quality snapshot does not open RGB video payloads.
- The model timeline runs at `30 fps`, with standalone Memory frames sampled at `2 fps`. Targets span `33` frames with stride `32`, preserving the VAE's preceding-segment anchor convention. RGB and hand observations match by nearest timestamp (ties pick the earlier sample); hand matching uses a `100 ms` default tolerance, and failed hand observations remain invalid rather than borrowing adjacent valid frames. Camera poses use linear translation interpolation and Slerp rotation interpolation; invalid pose samples or configured pose gaps split contiguous segments. `true` timestamps on explicit `split_bindings` also split contiguous segments and reset causal Context across the boundary.
- Segments with missing/invalid calibration or fewer than 33 contiguous frames are recorded under `prepared/index.json.rejected`. `missing_hand_policy=allow` renders unavailable hands as zeroed black conditioning, whereas `reject` rejects trajectories lacking hand Streams. Whether `partial` trajectories are accepted is controlled explicitly via `accepted_trajectory_status`.
- Aspect-preserving letterbox resizing selects the closest aspect ratio among `640x352`, `640x480`, and `640x640`. `pose12` flattens the top three rows of the anchor-relative camera-to-world (`C2W`) matrix in row-major order, preserving canonical WMData meter units.
- Source quality labels are snapshotted on their native timelines with `true/false/unknown` preserved verbatim. Each binding must declare Stream ID (or an exact `schema + method + target` selector that fails closed on zero or multiple matches), target, field, and alignment mode, verifying trajectory, hand source/side, camera/pixel domain, and provenance namespace. Hand quality bindings must match the exact hand Stream consumed by the model.
- Tier `A` frames never enter Target or Context; Targets are drawn exclusively from tier `C`; causal Context is drawn strictly from earlier `B + C` Memory frames within the same contiguous segment. `review` frames never enter training, and `unknown` labels follow the explicit Policy rather than silently promoting to `C`. `natural`/`recent` Context takes up to the `512` most recent frames; `fixed` quota Context samples exact B/C quotas in strictly increasing, duplicate-free order and withholds the Target whenever past frames cannot satisfy the quota. Multi-view collection readers load natural Context lazily while retaining filtered sample positions for fixed-quota views so shard cache eviction never alters Target index mappings.

## Step-by-Step Execution

Copy the templates in [examples/](examples) to an external working directory and replace every `/path/to/...` placeholder and example Stream ID. Templates illustrate configuration schemas rather than pre-populated dataset manifests. All output directories must reside outside the immutable input Dataset.

```bash
wmtrain prepare --jobs jobs.json --output /path/to/run/prepared
wmtrain encode --plans /path/to/run/prepared/index.json --cache /path/to/run/latents \
  --config encoding.json --device 0
wmtrain select --plans /path/to/run/prepared/index.json --cache /path/to/run/latents \
  --policy policy.json --context-config context.json --output /path/to/run/view
wmtrain validate-view --view /path/to/run/view/view.json --output /path/to/run/readback.json
```

Changing selection rules requires re-running only `select` without re-running VAE encoding. `batch` supports explicit multi-GPU device lists with bounded CPU preparation and one persistent VAE encoder per GPU; `configure` writes batch JSON manifests without initializing GPUs. `batch-select` replays Policies across encoded caches, and `freeze-targets` pins an identical trainable `C` Target cohort across multiple Policy Views. For cross-mount reads, pass `--path-map` (or set `WMTRAIN_PATH_REMAP_FROM` / `WMTRAIN_PATH_REMAP_TO`) without mutating published indices.

## Single-GPU Pipeline, State Management, and Recovery

[`pipeline.json`](examples/pipeline.json) defines a full single-GPU pipeline configuration. Callers supply resolved Dataset paths and explicit bindings upfront; `wmtrain` does not auto-discover cluster nodes, allocate GPUs, scan storage buckets, or launch distributed training.

```bash
wmtrain pipeline --config pipeline.json
wmtrain status --state /path/to/state
wmtrain drain --state /path/to/state
# drain takes effect cleanly at the next source boundary without sending OS signals,
# holding at most one in-flight source. Once the process exits, archive DRAIN and resume:
mv /path/to/state/DRAIN /path/to/state/DRAIN.completed
wmtrain pipeline --config pipeline.json --resume
```

`output_root`, `scratch_root`, and `state_root` must be mutually disjoint, and at most one pipeline process may run against a given configuration. Verify GPU ownership and idle occupancy before launch (`wmtrain` also checks and rejects occupied target GPUs). Each pipeline process bounds concurrency to at most one active preparation, one persistent VAE encoder instance, and bounded publication workers. Source QC and binding checks run prior to encoding: incomplete upstream inputs are recorded as `held_input`, whereas GPU or code errors fail immediately without being masked as held inputs.

For each source, `prepared/`, `latents/`, and `policy_views/` payload members are written and path-relocated before the terminal `SOURCE_COMPLETE.json` marker is committed (recording input Dataset identity, member byte sizes, and selection outcomes). After scratch staging is removed, `PolicyDataset` executes a bounded live readback check on the first readable source of each policy family. This provides a crash-resumable completion protocol without assuming transactional directory renames on object storage. Committed sources are reused on `--resume` only when the full job specification, Dataset header, active source version, RGB/hand selection, and preparation options match identically; missing members, altered configs, uncommitted directories, or legacy pre-PTS-fix plans/caches fail closed rather than being silently overwritten. Inspect failed output directories and retry using fresh output/state paths instead of deleting completion markers in place. Pipeline summaries explicitly list held, remaining, and zero-C-candidate sources; CLI runs ending with held or drained sources exit with status code `2`. `complete` means every assigned source produced a verified processing receipt, not that every source yielded trainable `C` Targets.

policy group selection spans **five policy families**—`xr_headset`, `teleop_studio`, `egodex`, `egoverse`, and `holoassist`—with six built-in policy groups and nine experiment configurations (experiments 7/8/9 reuse Views 1/2/6 with distinct shuffle seeds, and groups 2/3 enforce identical `C` Target IDs). The raw all-C baseline disables filtering rules without mutating `unknown` labels, while the remaining policies apply family-specific tri-state filtering rules. `wmtrain` emits per-source experiment references without guessing train/validation splits or automatically marking collections `training_ready`; downstream training workflows hold out complete source recordings when assembling split manifests.

## Optional Annotation Composition

```bash
wmtrain compose --source /path/to/published-source --deltas deltas.json \
  --work /path/to/new-work --version adapter-work-v1
```

`deltas.json` maps branch names to committed delta receipts (`{ "hand": "/path/to/hand/COMMITTED.json", ... }`). Each `COMMITTED.json` records `source_root`, `archive`, and `archive_bytes`, where the tar archive contains `bundle.json` and `package/`. `bundle.json` declares exact `source_dataset`, `output_dataset`, and `source_file_mapping` (`file_id`, `source_relative_path`, `output_relative_path`). Inherited source payloads continue to be read directly from the immutable source Dataset while incremental metadata and derived payloads are extracted from the delta archive. Newly added File IDs and relative paths across independent delta branches undergo private remapping; any Stream or provenance collision, added trajectory, mismatched source version, conflicting local contract, or divergent metadata under the same namespace fails closed. Historical namespaces resolve strictly through verified append chains or preserved branch metadata and are retained in the quality snapshot.

WMData Core `main` targets WMData Core 1.0 and does not expose private 1.1 writer APIs; while `wmtrain` can read existing 1.1 `metadata_path` layouts, composed outputs are explicitly stamped as `wmtrain_composed_package_v1` with `canonical_wmdata_publication=false`. They serve solely as disposable adapter work views rather than canonical WMData publications and must not be used to claim Package Core Conformance.

## CUDA Options and Validation Scope

Example configurations default to `baseline` with `vae_fusion=none`; throughput optimizations are never enabled silently. `exact_u8`, channels-last memory format, and encode-only norm/spatial fusion are explicit opt-ins. `execution=pipelined` additionally requires `exact_u8`, `memory_image_encoder_norm_spatial`, and `frame_prefetch=64`, enabling bounded asynchronous shard compression, parallel sequential frame transforms, pinned Target staging, and the Target-only prefix-buffer path while preserving standard BF16 shard storage, two-step rounding semantics, `target_batch_size=1`, disabled blank-Target caching, and identical Policy decisions. Compile custom CUDA extensions into a dedicated `build_directory` per GPU architecture rather than sharing compiled binaries across architectures. For copyable `baseline` / `fast` / `pipelined` presets, the CPU-only `configure-pipeline` CLI, and multi-GPU benchmark boundaries, see [optimization.md](docs/optimization.md). Note that passing `encoding_pipelined.json` to `encode` sets encoding parameters only; full pipelined hooks are installed exclusively by `wmtrain pipeline` with `execution=pipelined`. Re-verify numerical parity and throughput whenever migrating across model checkouts, PyTorch/CUDA versions, or GPU architectures—portable CPU tests do not substitute for live GPU validation.

```bash
PYTHONPATH=src:integrations/adapters/phystory/src \
  python -m pytest integrations/adapters/phystory/tests
# Setting a compatible WMTRAIN_MODEL_ROOT enables real CausalConv3d CPU contract tests;
# CUDA tests skip explicitly when no CUDA device is available. No weights are downloaded.
```

See [validation.md](docs/validation.md) for full regression details.
