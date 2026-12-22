# Source Converters

`converters/` contains non-normative, independently packaged source-dataset conversion tooling. Nothing here modifies WMData Core or the Central Registry. The repository root only catalogs these subprojects; it does not install or import them.

Each converter integration must:

- live in its own installable subproject with isolated dependencies;
- depend only on the installed public Core package (`evophys-wmdata-standard`), not on a local source checkout;
- keep source-specific parsing out of `src/wmdata_standard`;
- keep conversion receipts, run logs, caches, and candidate outputs outside immutable WMData Datasets and out of Git;
- gate semantic assumptions with explicit source evidence and configuration;
- test source parsing, coordinate conversion, observation validity, and output round-trip reading;
- hand final candidates to the standard package validator and post-conversion QC tools.

RGB stream reuse, encoding decisions, and current Depth storage trade-offs are documented in [Storage and Size](../docs/storage.md). Encoding parameters belong to individual converters; they do not alter Core semantics or substitute for source timestamp evidence.

Converters, annotation operators, and reviewers are independent peers. A converter must not depend on reviewer implementations, and post-conversion QC is decoupled from raw conversion.

Available public converters:

- [`egodex/`](egodex): EgoDex RGB, HDF5 metric camera pose, pinhole calibration, and 21-keypoint hand landmark conversion.
- [`egoverse/`](egoverse): EgoVerse RGB video and raw Zarr camera pose, calibration, and 21-keypoint hand landmark conversion.
- [`h2o/`](h2o): H2O split-archive conversion across five RGB/depth cameras, static pinhole calibration, camera pose, and hand payloads (depth requires Standard >= 1.2.0; opt-in `uint16-mm` depth profile requires Standard >= 1.4.0).
- [`holoassist/`](holoassist): HoloAssist RGB, right-handed metric reference frame camera pose, pinhole calibration, and 21-keypoint hand landmark conversion.
- [`realcam_vid/`](realcam_vid): RealEstate10K RGB, world-to-camera pose reconstruction, and pinhole calibration conversion.

Each converter README documents its supported source scope, coordinate conventions, CLI flags, and validation behavior. Bundled test suites verify standalone installation, source parsing, coordinate transforms, and small-sample WMData round-trip conformance.

See [Processing Pipelines](../pipelines/README.md) for end-to-end orchestration. Converters only ingest raw source datasets into WMData; derived annotations are produced separately by [`operators/`](../operators/README.md).
