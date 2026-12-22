# Quality operator support

Reusable metadata, payload and publication helpers for `wmdata-checks`.
Reuses the existing QC `PackageReader` and registered WMData bindings.
It contains no neural estimator or training filtering policy.

The publisher checks disjoint paths and input conformance, appends bound Streams,
preserves source payloads and local contracts, validates the result, and atomically
publishes a new version. Registry updates replace files instead of modifying hard
links to the source. Existing output/staging is rejected; pipeline resume owns reuse.

Install from the repository root:

```bash
python -m pip install -e . -e integrations/reviewers/assets -e integrations/reviewers/qc \
  -e operators/_shared -e operators/checks
python -m pytest operators/_shared/tests
```

`package.Result` identifies the target Stream, aligned rows, supporting Stream IDs
and external evidence refs. Policies and thresholds remain with the owning operator.
Experimental schemas use `evophys.quality`; existing central schemas remain unchanged.

## Optional strict NVDEC evidence

CPU installation and default Core/ffprobe validation are unchanged. The optional
`wmdata_operator_support.nvdec` module imports only Python standard-library modules
at module load; PyAV and CuPy are used only by an explicitly started validation
worker. Install the optional backend on a compatible NVIDIA CUDA13 system:

```bash
python -m pip install -e . -e integrations/reviewers/assets -e integrations/reviewers/qc \
  -e 'operators/_shared[nvdec]'
```

This extra requires WMData Core `>=1.4,<2` for its `video_probe` interface,
PyAV `>=19,<20`, and CuPy CUDA13 `>=14.2,<15`. The ordinary CPU dependency
range is unchanged; the NVDEC helper is not advertised for older Core releases.

`VideoEvidence` provides an explicit ffprobe-compatible `video_probe` callback.
The independent child performs a complete NVDEC decode with PyAV19 strict
`HWAccel`, `allow_software_fallback=False`, and a hardware-use check. Unsupported
codecs, corrupt frames and missing PTS fail; there is no CPU decode fallback.
Stock Core still checks metadata, Parquet, numeric payloads, PTS and keyframes.
Within one active package, later probes require exact immutable compressed-byte
equality before reusing first-decode evidence; package end releases snapshots.
No checksum or numeric validation is skipped by supplying this callback.

The caller must own the selected GPU. Check live occupancy before launch, expose
only that allocated physical GPU, and pass its logical `device=0`. The validation
child belongs to the same task; never use it to share another user's busy GPU.
For inference pipelines, run validation after inference on the same owned GPU.
CUDA-fatal errors must propagate so the owning process exits; recovery uses a new
process, not a retry in a poisoned context. Waiting alone does not trigger restart.

Each `VideoEvidence` session runs a fresh validation worker process and performs a
complete hardware video decode while preserving all ordinary Core checks and
returning actual decode, proof, and snapshot counters. Missing optional
dependencies fail explicitly. Report metadata/frame parity and complete Core
conformance separately from performance: an independent validation-only run on a
separate GPU is not a single-GPU inference-and-publication end-to-end speed claim.
