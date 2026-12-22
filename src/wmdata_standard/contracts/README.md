# Machine-readable contracts

These files mirror
[`STANDARD.md`](../../../standard/STANDARD.md) and ship with the
Python package.

[`PROCESSING_PROTOCOL.md`](../../../protocol/PROCESSING_PROTOCOL.md) is the
dataset-neutral procedure given directly to implementation agents. It does not
override this Registry, the Storage Profile, or the Core Standard.

[`HUMAN_GUIDE.md`](../../../docs/guides/HUMAN_GUIDE.md) gives the non-normative human mental
model and design explanation.

| File | Scope |
|---|---|
| `dataset.schema.json` | Core 1.0 `dataset.json` identity and duplicate-truth exclusions |
| `metadata-contracts.json` | Trajectory, Stream, provenance, enums, bindings, and forbidden fields |
| [`registry/index.json`](../../../registry/index.json) | Central Registry entry point; maps immutable IDs to immutable contracts under `registry/schemas/` |
| `local-registry-contract.json` | Dataset-local `extensions/registry.json` packaging and ID/path rules |
| `storage-profile.json` | File/Extent contracts, content mappings, direct video fields, and Parquet/video profiles |

The central Registry is append-only. Existing `schema_id` semantics are
immutable; a payload, coordinate, unit, transform, topology, or frame change
requires a new ID. Adding a compatible optional schema does not change
`wmdata_version=1.0`.

Central IDs use `<modality>/<representation>@vN`. Dataset-local IDs use
`<namespace>/<modality>/<representation>@vN` and resolve only through the
Dataset's `extensions/registry.json`; Readers must not scan paths or infer from
payload shape. The current Registry for Core 1.0 registers RGB, optical-Z depth,
camera pose, model-specific camera calibration schemas, five Hand
representations, and the `quality/motion_blur@v1`, `quality/motion_blur@v2` and `quality/rgb_exception@v1`
quality schemas. A Dataset-local extension cannot redefine
registered modalities. A later central schema unknown to an older Reader is
`unsupported_by_reader / conformance_unvalidated`, not automatically an
invalid Dataset; a broken local self-reference is `invalid_reference`.

`logical_type` fixes payload scalar type and per-observation shape. Arrow MAY
encode a logical tensor with nested fixed-size lists or nested variable lists;
every non-null observation MUST still have the exact registered shape and leaf
type (`float32` for registered spatial payloads and depth, `uint8` for RGB frames
and depth validity masks). Depth requires fixed nonempty rectangular H/W per Stream
with strict mask/status/finite-positive-Z rules. Pinhole v2 permits RGB or depth
image bindings; previously released calibration v1 contracts remain RGB-bound. A
primary numeric observation is represented by a null
outer value when `status=fail`; failed primary numeric payloads must not contain
zeros, NaNs, prior values, or placeholders. Registered calibration parameters
are scalar float64 values with positive int32 image dimensions. Unregistered
modalities and unsupported calibration models belong to approved namespaced
Experimental Extensions, not new Dataset-local registered schemas.

Source and derived Streams share one Dataset and its five metadata tables.
Distinct Stream IDs and provenance retain both results without overriding source
data. New fitting/inference/detection uses `derived`; historical `fitted` stays
unchanged. A derived hand producer is a method recorded in provenance, not a schema:
its Hand payload uses registered Hand representations, while motion blur and RGB exception use independent
RGB-bound three-valued quality schemas. New results require a new Dataset version.
