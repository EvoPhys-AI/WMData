# Changelog

## 0.2.0 — 2026-10-22

- Require Core >=1.4.0 and reject unknown or incompatible storage mappings before payload reads.
- Decode compact uint16-mm depth through the shared Core implementation; cache logical tables.
- Preserve projection, index order, duplicates and nulls without raster reads for timestamp-only access.

## 0.1.0

- Public read-only DatasetReader for Base Parquet/video locators.
- Row/column/time-range access, merged batches, bounded caches, exact PTS video access.
- VFR/B-frame/multi-file, source locator failure and resource lifecycle tests.

