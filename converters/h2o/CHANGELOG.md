# Changelog

## 0.4.0 — 2026-10-22

- Require Core >=1.4.0; add opt-in uint16-mm depth storage with BSS and Zstd level 9.
- Preserve the default Base float32 path with Zstd level 3; explicit compression overrides both defaults.
- Record the physical contract in receipts and reject incompatible profile resume before skipping outputs.

## 0.1.0 — 2026-09-09

- Package the H2O ETHZ source converter as a standalone WMData integration.
- Preserve source inventory, coordinate conventions, validity rules, and fragment layout.
- Provide an independent CLI with isolated dependencies and round-trip smoke tests.
- Use the installed public WMData Standard; keep Core and Central Registry unchanged.
