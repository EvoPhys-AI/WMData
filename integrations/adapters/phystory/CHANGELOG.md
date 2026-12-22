# Changelog

## Unreleased

- Add portable fast/pipelined encoding presets and CPU-only `configure-pipeline`;
  retain the baseline defaults and existing production implementation.
- Reject unsupported pipelined Target batch sizes before GPU initialization.
- Document the historical eight-GPU ABBA scope, exact comparisons, and limits
  of extrapolating to 32 GPUs and nine CPU nodes.

## 0.1.0

- Package the PhyStory WMData preparation, indexed latent storage, VAE encoding,
  A/B/C Policy views, causal sampling, and lazy collection reader independently
  from WMData Core and the model checkout.
- Add explicit same-source annotation composition as a private adapter work
  view, retaining verified source/append branch namespaces and rejecting
  conflicting immutable metadata or local contracts.
- Add bounded single-device pipeline staging, persistent encoding, six Hj
  policies/nine experiment references across the five policy group families
  (`xr_headset`, `teleop_studio`, `egodex`, `egoverse`, `holoassist`),
  publication, readback, source-boundary drain, held-input reporting, and
  committed-source resume.
- Retain the corrected unique fixed-quota Context sampling and lazy collection
  eviction behavior. CUDA input/fusion and pipelined execution remain explicit options.
