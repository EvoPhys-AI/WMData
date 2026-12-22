# Integrations

`integrations/` contains optional, non-normative, independently packaged
implementations built against EvoPhys WMData. Nothing here changes the Standard,
Central Registry, Storage Profile, or Package Core Conformance.

Dependency direction is one-way: integration subprojects may depend on the public
`evophys-wmdata-standard` package; the Core package must not import or require
an integration subproject. Integration subprojects do not depend on one another unless
their own documentation explicitly states otherwise.

Available subprojects:

- [`readers/`](readers): reusable read-only file and video access libraries.
- [`selection/`](selection): explicit tri-state label policies over fixed training
  windows; emits selection indices without modifying the Dataset.
- [`decontamination/`](decontamination): `wmdata-decontamination`, four-layer
  session and DINOv2 perceptual benchmark decontamination against evaluation splits.
- [`reviewers/`](reviewers): read-only post-conversion QC, derived-hand stream
  comparison, and human-review reporting.
- [`adapters/`](adapters): downstream model-specific adapters (currently
  `phystory` / `wmtrain` for PhyStory) that transform
  published WMData into reproducible model-ready samples without modifying the
  source Dataset.

Each executable subproject owns its dependencies, version, changelog, tests,
and entry points. The reviewers share only the dedicated `wmdata-review-assets`
runtime asset package; Core documentation links here strictly as an implementation
catalog.

For package names, versions, entry points, and dependencies across this repository,
see the [Python package inventory](../docs/python-packages.md). Quality operators
also use the QC package through `wmdata-operator-support`; installing the Core
package alone does not install these tools.

Source converters live in [`../converters/`](../converters/README.md).
Derived Stream operators live in [`../operators/`](../operators/README.md),
with runnable multi-step workflows in [`../pipelines/`](../pipelines/README.md).
