# Central Schema Registry

This directory is the single machine-readable entry point for the **EvoPhys WMData Central Schema Registry**.

- `index.json` maps every central `schema_id` to exactly one immutable contract.
- `schemas/` stores self-identifying JSON schema contracts.
- `CHANGELOG.md` records append-only Registry additions without reopening Core 1.0.
- Existing IDs, contract paths, and semantics are immutable; Registry growth is strictly append-only.
- Adding a compatible schema does not change Dataset `wmdata_version="1.0"`.

Complete schema IDs are flat, independent Registry entries. Prefixes such as `hand`, `quality`, and `caption` are modality categories rather than parent schemas. Provenance `method_id` strings identify producers in `meta/provenance.parquet`, whereas `schema_id` identifies the canonical data contract in `meta/streams.parquet`.

Dataset-local Experimental Extensions do not belong in this directory; they travel with their Dataset under `extensions/registry.json` and carry no central interoperability guarantee.

## Criteria for Central Registration

A candidate schema belongs in the Central Registry only when:
- It represents reusable canonical data semantics rather than a task-specific training threshold, ranking score, or UI label;
- At least one pilot conversion has validated its payload, time, unit, coordinate-frame, binding, validity, and provenance rules end-to-end;
- Its mathematical and structural semantics are self-contained without unstated source conventions;
- It does not duplicate an existing registered schema;
- Independent readers can validate and consume it from the contract alone;
- Edge and failure cases have explicit `status="fail"` / `"unknown"` representations.

New central schemas start at `@v1` (`@v0` is never used in the Central Registry).

## Registration Change Set

Adding a new central schema requires:
1. One JSON contract at `registry/schemas/<modality>/<representation>@vN.json`;
2. One appended entry in `registry/index.json` with matching `schema_id`, `modality`, and `contract_path`;
3. Compatible `content_type` and `required_stream_content_types` mappings in `src/wmdata_standard/contracts/storage-profile.json` (and `storage-profile-depth-u16-mm.json` when applicable);
4. Conformance and validator tests covering lookup, payload types, valid/fail invariants, and bindings;
5. An entry in `registry/CHANGELOG.md`.

## Immutability and Promotion from Dataset-Local Extensions

Never alter the meaning or path of a released `schema_id` (`scripts/check_registry_append_only.py` enforces byte-level append-only immutability in CI). Any change to fields, shapes, units, coordinate frames, transform direction, topology, time, binding, or validity requires registering a new `@vN` identifier.

Promoting a Dataset-local Experimental Extension to the Central Registry never aliases the old local ID:

```text
custom/quality/motion_blur@v1   # Dataset-local experimental identity
quality/motion_blur@v1          # Central Registry identity
```

Previously published Datasets retain their local ID and remain immutable; adopting the central ID publishes a new `dataset_version` after verifying complete semantic equivalence.

## Example: Gate-Aware Motion Blur (`quality/motion_blur@v2`)

[`operators/motion_blur/`](../operators/motion_blur/README.md) publishes Streams using the central `quality/motion_blur@v2` schema (`timestamp_ns` + tri-state `motion_blur` bound to a target RGB Stream). Frames within valid pose gate coverage outside detector candidates evaluate to `"false"`, while frames lacking usable pose coverage remain `"unknown"`. Detector scores, thresholds, and downstream training window policies remain external to the canonical Dataset payload.
