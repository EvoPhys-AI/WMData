# Changelog

## Unreleased

- Parse and project `camera_calibration/pinhole@v2` with the same pinhole
  equations as v1; keep overlay camera/pixel binding and alignment unchanged.
- Consume Source Han Sans CN from the shared `wmdata-review-assets` runtime
  package while retaining deterministic Chinese rendering.

## 0.4.0

- Replace exact timestamp joins with one candidate/left-RGB anchored comparison
  table for asynchronous baseline and derived candidate hand Streams.
- Resample the original hand with bounded adjacent-sample interpolation and a
  boundary-only nearest fallback; reject invalid brackets and large gaps.
- Record alignment provenance and quality distributions, and use the same
  aligned rows for metrics, motion figures, overlays, and Chinese reports.
- Resample asynchronous camera poses onto RGB timestamps with bounded linear
  translation and shortest-arc SO(3) rotation interpolation, and distinguish
  unavailable pose alignment from unavailable calibration in overlays.
- Fail report computation when valid candidate data cannot produce any
  comparable frame instead of silently emitting all-zero metrics.

## 0.3.0

- Add an ordered, manifest-driven collection report that displays multiple
  completed review bundles in one Chinese HTML page.
- Keep collection statistics scoped to each dataset instead of averaging
  quantiles across unrelated datasets.
- Validate bundle assets and emit only portable relative asset references.

## 0.2.0

- Generate the HTML report, static figures, and RGB overlay labels in Simplified
  Chinese directly from the review workflow.
- Bundle Source Han Sans CN so Chinese text renders consistently in local and
  headless cluster environments.

## 0.1.0

- Add exact-timestamp baseline-versus-derived hand comparison tables.
- Add fixed orthogonal trajectory, motion timeline, distribution, and joint
  difference figures in SVG and PNG.
- Add deterministic trajectory-balanced sampling and projected RGB overlays.
- Add portable HTML report and configuration/style receipt.
