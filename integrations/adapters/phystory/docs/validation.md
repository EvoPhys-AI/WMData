# PhyStory Adapter Validation

Verification date: 2026-10-29 (with 2026-10-30 portability and review-fix addenda). These checks validate the standalone `wmdata-phystory` package contract rather than claiming full-corpus production completion.

## 2026-10-30 Portable Preset and CLI Addendum

- Using the CPU environment below plus a compatible external PhyStory checkout, the full adapter test suite completed with **254 passed, 17 skipped** (skips limited strictly to live CUDA gates); without an external model checkout, the portable suite completed with **219 passed, 52 skipped**.
- Added 16 targeted regression tests covering early rejection of unsupported pipelined Target batch sizes, baseline batch/prefetch contracts, Torch-free and model-free CLI execution for `configure-pipeline`, preservation of explicit `jobs` and `bindings`, overwrite rejection, and single-run hook scoping.
- Built the standalone adapter wheel cleanly, verifying inclusion of all four `.cpp`/`.cu` extension sources and the pipelined execution module. Installed the wheel into an isolated environment outside the repository tree and verified `wmtrain configure-pipeline` end-to-end without reading Datasets or initializing GPUs, using repository example templates with zero external directory dependencies.
- Live GPU benchmarks were not re-run in this packaging pass; historical eight-GPU ABBA throughput and bit-exactness scope are documented separately in [optimization.md](optimization.md).

## CPU Regression Suite

Tested under Python 3.12, PyTorch `2.14.1+cpu`, PyArrow `26.0.0`, and SciPy `1.18.1`:

- WMData Core test suite: `275 passed`, with zero modifications to Core source, Standard specifications, or the central schema registry.
- Adapter test suite: `246 passed, 17 skipped` (prior to the 16-test addendum above) with `WMTRAIN_MODEL_ROOT` pointing to a compatible external PhyStory checkout to exercise real `CausalConv3d` and encoder down-block CPU contracts. All 17 skips were live CUDA gates; no model checkpoints were downloaded or loaded.
- When `WMTRAIN_MODEL_ROOT` is unset, external model contract tests skip explicitly while all portable planning, composition, selection, and loader tests run normally.

```bash
PYTHONPATH=src python -m pytest tests -o addopts='' -q
PYTHONPATH=src:integrations/adapters/phystory/src \
  WMTRAIN_MODEL_ROOT=/path/to/compatible/PhyStory \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest integrations/adapters/phystory/tests -o addopts='' -q
```

Verified coverage includes:

- `metadata_path` handling, direct Parquet catalog reads, immutable quality snapshots, and tri-state label semantics;
- hand source/side, camera, and pixel-domain binding verification, plus append-ancestry and provenance namespace resolution;
- independent annotation-branch File ID and relative-path collision remapping, `source_file_mapping` verification, ancestry verification prior to remapping, same-namespace conflict rejection, and quality snapshot reads after disposable work-package cleanup;
- 30 fps timeline planning, bounded pose/hand alignment, contiguous segment splitting, and A/B/C/review frame classification;
- strictly causal Context selection, strictly increasing duplicate-free fixed-quota sampling, quota-shortfall Target withholding, lazy natural Context loading, stable Target indexing across LRU shard cache eviction, and CPU PyTorch `DataLoader` materialization;
- frozen Target cohort pinning across Views, explicit `--path-map` / `WMTRAIN_PATH_REMAP_*` resolution, latent cache identity checks, and committed member verification;
- bounded sequential frame transforms, lossless BF16 latent shards, pipelined hook scoping, and post-exception hook cleanup;
- pipeline `held_input` classification, source-boundary `drain` and `--resume`, config-drift rejection, atomic completion markers, post-scratch bounded readback ordering, and zero GPU initialization when all assigned sources are already committed.

Pipeline orchestration tests inject a deterministic CPU mock encoder/reader to verify scheduling and crash-recovery protocols; preparation, selection, indexed latent readback, and annotation composition are covered directly by GPU-free integration tests.

## Wheel Packaging Check

Both Core and adapter wheels build cleanly. Verified from a fresh virtual environment outside the repository root with only base dependencies installed:

- `wmtrain`, `wmtrain.cli`, `wmtrain.compose`, and `wmdata_standard` resolve from `site-packages`;
- `wmtrain --help` and `pip check` succeed with zero missing dependencies;
- all four `.cpp`/`.cu` extension files are packaged inside the wheel, and base module imports neither import PyTorch nor initialize CUDA.

Base dependencies cover CLI inspection, metadata validation, and lightweight configuration tooling; full preparation, dataset loading, and encoding require `[runtime]` as documented in [README.md](../README.md). Continuous integration runs the portable CPU suite with CPU PyTorch; external model checkout and live CUDA gates require dedicated GPU runners.

## Explicitly Unverified Scope

These packaging and CPU regression checks do not launch GPU jobs or run full-dataset VAE encoding with production checkpoints. Opt-in CUDA kernels, norm/spatial fusion, and `execution=pipelined` must be re-validated for numerical parity and throughput whenever migrating to a new model checkout, GPU architecture, compiler toolchain, or PyTorch/CUDA release. Passing CPU contract tests does not by itself certify BF16 GPU numerical drift bounds, cross-node mount stability, or multi-day training convergence.

## 2026-10-30 Review-Fix Regression

Verified under Python `3.11.15`, PyTorch `2.7.1`, and PyArrow `25.0.1` in an isolated review environment:

- Added 21 targeted regression cases (19 initially failing before fixes, reproducing mid-file PTS seeking, resume-identity validation, and nullable `source_recording_id` edge cases); all pass after the fixes, bringing the portable model-free suite to `236 passed, 52 skipped` (skips strictly CUDA and external-model gates).
- WMData Core suite remained at `275 passed` with zero Core, Standard, or registry edits.
- CLI `--help`, Torch-free base imports, `python -m compileall`, and `git diff --check` all passed cleanly.

Additional scenarios covered: real Core-deep-validated H.264 single-Extent streams starting at physical frame 25 with frame skips, pixel-accurate sequential and parallel frame-reader verification, fail-closed rejection of missing PTS or backward physical frame order, single-pass `ffprobe` PTS scanning per video File (600 s timeout), Policy re-selection from immutable quality snapshots without RGB payloads present, nullable/absent `source_recording_id` handling, and pre-VAE-load rejection of drifted RGB/hand selections, Dataset versions, `metadata_path` overrides, or legacy pre-PTS-fix plan/latent receipts while still reusing valid preparation outputs across Policy-only updates.
