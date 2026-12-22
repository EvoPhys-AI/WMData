# Model adapters

`integrations/adapters/` is the catalog for optional, non-normative downstream
integrations that transform a published WMData Dataset into model-ready samples.
Adapters are outside WMData Core and do not affect Package Core Conformance.

The boundary is:

```text
Source Dataset
    ↓  converters/<source>/
WMData Dataset
    ├── explicitly selected source and derived Streams
    ↓  integrations/adapters/<model>/
model-ready samples
```

An adapter may perform model-specific alignment, resampling, interpolation,
windowing, sampling, cropping, relative-pose computation, rasterization,
tokenization, latent generation, batching, or tensor layout conversion. These
outputs are reproducible downstream Views or caches, not canonical WMData
Streams.

Each adapter must:

- live in its own independently installable subproject;
- consume published WMData through the public Standard and registered
  contracts, without returning to raw source data to reinterpret canonical
  facts;
- declare every required Stream ID or provenance selector explicitly, validate
  its bindings, and fail closed when a required Stream is missing or ambiguous;
- never infer a preferred Stream from a directory name or silently choose the
  first same-schema match;
- keep model-ready samples, caches, run logs, and other generated artifacts
  outside the immutable WMData Dataset;
- never rewrite canonical payloads, metadata, timestamps, provenance, validity,
  or Dataset status;
- document alignment, sampling, interpolation, failure, and missing-data
  policies that affect model inputs;
- own its dependencies, version, changelog, tests, and executable entry points;
- depend only on the public Core package unless its own documentation declares
  another integration dependency. Core must never depend on an adapter.

Create a new integration at `integrations/adapters/<model-or-framework>/`.

Implemented integrations:

- [`phystory/`](phystory): PhyStory
  training adapter (`wmtrain`): WMData -> 30 fps plans -> indexed BF16 latents ->
  immutable A/B/C Policy views and causal training Dataset; optional private
  annotation composition, persistent CUDA encoding, and bounded
  staging/publication. Model code and weights are supplied separately.
