# Post-conversion QC review

This document is non-normative.
[`STANDARD.md`](../../../../standard/STANDARD.md) and the
machine-readable contracts remain authoritative.

The QC tools run after Canonical Conversion against a published WMData Dataset.
They form a downstream read-only View:

```text
Published WMData Dataset
        │
        ├── wmdata-validate       Core/package conformance
        │
        └── wmdata-qc-*          policy-driven human review
              ├── scanner report outside Dataset Root
              └── 3D + 2D review video outside Dataset Root
```

The scanner always preserves the validator conclusion separately. Physical
motion thresholds, capture-gap thresholds, freeze detection and a requested
wrist/landmark exact-sync relationship are QC policy decisions. They must not
change canonical Stream status or be presented as Core requirements.

All registered Core 1.0 representations are consumed directly. When a
representation does not contain enough information for a derived visual, the
renderer exposes the encoded facts and states the limitation. In particular,
the registered MANO schemas carry parameters but not the external model file, so the
renderer shows the directly encoded MANO root transform and does not fabricate
a mesh or landmarks.

Unknown Experimental Extensions are listed for coverage accounting and then
ignored, as permitted by Core. Supporting one requires its namespaced contract
and toolchain; shape or field-name guessing is forbidden.
