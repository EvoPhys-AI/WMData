# Caption Tables

The Central Schema Registry defines three optional, method-independent Caption schemas:

| Schema ID | One Row Represents | Columns |
| :--- | :--- | :--- |
| `caption/segment@v1` | An action interval `[timestamp_ns, end_timestamp_ns)` | 25 |
| `caption/context@v1` | A recording- or subsequence-level scene/task context | 26 |
| `caption/key_event@v1` | A timestamped key event linked to a context row | 9 |

All singleton fields are flat top-level Parquet columns (including `action`, `arm`, `progress`, and `camera_motion`). Repeated structured elements use typed Arrow `list<struct<...>>` or `list<string>` columns—never untyped JSON-string blobs.

## Published Dataset Layout

```text
wmdata/
├── dataset.json
├── meta/
│   ├── trajectories.parquet
│   ├── streams.parquet
│   ├── provenance.parquet
│   ├── files.parquet
│   └── extents.parquet
└── data/
    ├── rgb/...
    ├── camera_pose/...          # required, bound to RGB cameras
    ├── camera_calibration/...
    ├── hand/...                 # optional
    ├── quality/...              # optional
    └── caption/
        └── vlm_annotator/       # illustrative producer folder, not a schema namespace
            ├── segments-00000.parquet
            ├── context-00000.parquet
            └── key_events-00000.parquet
```

Because these schemas live in the Central Registry, no dataset-local `extensions/` entry is required. `caption/segment@v1` may be published standalone; `context@v1` and `key_event@v1` are optional. File content types are `caption/segment`, `caption/context`, and `caption/key_event` with `format_version = parquet_aligned_v1` (denoting row-group-to-Extent alignment, not 1:1 frame-count parity with RGB).

## Fields and Constraints

The immutable JSON contracts define every column type, nested struct, and enum:
[`segment@v1.json`](../registry/schemas/caption/segment@v1.json),
[`context@v1.json`](../registry/schemas/caption/context@v1.json), and
[`key_event@v1.json`](../registry/schemas/caption/key_event@v1.json).

| Segment Fields | Meaning & Invariants |
| :--- | :--- |
| `timestamp_ns`, `end_timestamp_ns`, `segment_id` | Non-negative `int64` trajectory interval `[start, end)` with `start < end`; `segment_id` unique within Stream. Gaps and overlaps are allowed. |
| `status`, `fail_reason` | `"valid"` requires `fail_reason = null`; `"fail"` requires non-empty `fail_reason` and `null` semantic columns. |
| `language`, `action` | Required for valid rows: non-empty language tag (e.g., `en`, `zh`, `und`) and natural-language action description. |
| `arm` | Required for valid rows: `"left"`, `"right"`, `"both"`, `"none"` (explicit non-manual segment), or `"unknown"`. |
| `hands_visible` | Required tri-state string `"true" / "false" / "unknown"` indicating whether any hand appears in the segment evidence (`"false"` does not imply `arm="none"`). |
| `hands_wearing`, `object`, `destination`, `spatial_relation`, `notes` | Optional descriptive strings. |
| `contribution`, `progress` | Optional `"advancing" / "wasteful" / "idle" / "unknown"` and finite `float64` in `[0, 1]`. |
| `progress_scope_kind`, `progress_scope_timestamp_ns`, `progress_scope_end_timestamp_ns`, `progress_scope_description` | Scope for `progress`: `"task" / "subsequence" / "recording"` requires a covering interval and goal description; `"unknown"` requires `null` bounds. |
| `end_effectors`, `target_objects`, `uncertainties` | Optional typed struct lists (`null` if omitted, `[]` if explicitly empty). |
| `camera_view`, `camera_motion` | Optional text attributes independent of hand motion. |

`caption/context@v1` captures `scope_kind` (`"recording"` or `"subsequence"`), optional `summary / viewpoint / scene_setting`, typed `scene_objects / tasks / state_changes / scene_graph / recoveries / instruction_variants / issues`, seven flat `completion_*` columns, and `key_events_status` (`"provided"`, `"empty"`, or `"not_provided"`).

| Key-Event Fields | Meaning & Invariants |
| :--- | :--- |
| `timestamp_ns`, `event_id` | Event timestamp within `[context.start, context.end)` and Stream-unique ID. |
| `context_stream_id`, `context_id` | Foreign-key pair resolving to a valid `provided` context bound to the same RGB Stream. |
| `language`, `label` | Non-empty language tag and semantic event label. |
| `kind`, `outcome`, `note` | Optional event category, `"success" / "failure" / "unclear"`, and note. |

## Time, RGB Binding, and Provenance

Every Caption Stream references exactly one RGB Stream in the same Dataset via `provenance.source_refs` (`kind = "wmdata_stream"`) and inherits its `trajectory_index`, `timestamp_origin`, `camera_frame_id`, and `pixel_domain_id` without adopting the RGB frame rate. All caption timestamps must lie within the `[min, max]` hull of the bound RGB Stream's timestamps.

## Example Payload and Arrow Schema Helper

See [`examples/caption/sample_short_rows.json`](../examples/caption/sample_short_rows.json) for a complete validated readback fixture containing two action segments, one subsequence context, and one linked key event (`("caption-pilot-sample-context", "example-caption-context-001")`):

| Trajectory Time (ns) | Action / Event |
| :--- | :--- |
| `[10000000000, 14000000000)` | `pull right door open` (`arm="right"`, `hands_visible="true"`) |
| `[14000000000, 16500000000)` | `release door and look inside` (`arm="right"`, `hands_visible="false"`) |
| `14000000000` | `Open the right cabinet door` (`subgoal_complete`, `success`) |

```python
import pyarrow.parquet as pq
from wmdata_standard.caption import caption_arrow_schema

schema = caption_arrow_schema("caption/segment@v1")
actions = pq.read_table(
    "wmdata/data/caption/vlm_annotator/segments-00000.parquet",
    columns=["timestamp_ns", "end_timestamp_ns", "action", "arm", "hands_visible"],
)
```

Run `wmdata-validate --deep /path/to/wmdata` to verify Arrow types, Stream-unique IDs, validity closure, RGB bindings, timestamp bounds, and context-to-event foreign keys.
