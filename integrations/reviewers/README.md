# Read-only reviewers

These tools read published WMData and generate QC or human-review artifacts.
They never modify a Dataset, and their policies and outputs are not WMData Core
requirements.

- [`assets/`](assets): shared Source Han Sans CN runtime asset package used by
  both reviewers without duplicating the font in their wheels.
- [`qc/`](qc): general post-conversion QC scanning and visualization.
- [`hand_comparison/`](hand_comparison): fixed baseline-versus-derived
  `hand/landmarks21@v1` sampling, trajectory/difference figures, RGB overlays,
  and portable reports.
