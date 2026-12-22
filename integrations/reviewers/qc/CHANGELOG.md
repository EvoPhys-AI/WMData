# Changelog

## 0.1.0 — Unreleased

- Support `camera_calibration/pinhole@v2` with the existing pinhole projection
  and unprojection equations; retain exact camera/pixel binding for RGB views.
- Isolate the optional QC scanner and visualizer as an independently packaged,
  non-normative integration subproject.
- Preserve the existing QC policy, report contract, visualization behavior, and
  bundled Source Han Sans font.
- Consume Source Han Sans CN from the shared `wmdata-review-assets` runtime
  package instead of vendoring a second copy.
