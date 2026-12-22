# Readers

- [`python/`](python): `wmdata-reader`, a public read-only Python file and video access library for published WMData Datasets.

Readers are independently installable integrations; WMData Core does not depend on any Reader package or video decoder.
A Reader strictly resolves registered File/Extent locators and canonical timestamps—camera or derived-Stream selection, cross-stream timestamp alignment, interpolation, and model-specific window sampling belong to downstream callers.
