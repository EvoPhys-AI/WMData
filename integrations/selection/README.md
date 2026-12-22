# WMData selection policies

`wmdata-selection` evaluates frozen quality labels against explicit training
windows. It writes a selection JSON only. It does not change the Dataset,
remove data, generate model tensors or run training. This version supports
WMData `1.0` with the fixed `meta/` layout only. Other `wmdata_version` values
or a `metadata_path` override fail closed; later layouts need a reader update.

```sh
pip install ./integrations/selection
wmdata-select --dataset /data/release --windows windows.json \
  --policy policy.json --output /results/selection.json
```

`windows.json` is a nonempty list. Times are canonical trajectory-relative
nanoseconds; each interval is half-open. IDs must be unique.

```json
[{"id":"clip-1","trajectory_index":0,"rgb_stream_id":"rgb-left","start_ns":0,"end_ns":1000000000}]
```

`policy.json` names exact quality Streams, fields and input target Streams.
No source, side or camera is guessed. This version runs one explicit set of
bindings per trajectory; evaluate other trajectories in separate invocations.

```json
{
  "bindings": {
    "blur": {
      "stream_id": "blur-result", "field": "motion_blur",
      "target_stream_id": "rgb-left", "alignment": {"method":"exact"}
    },
    "motion": {
      "stream_id": "left-hand-motion", "field": "motion_outlier",
      "target_stream_id": "derived-left-landmarks",
      "alignment": {"method":"nearest", "tolerance_ns":20000000}
    }
  },
  "rules": [{
    "id":"blur-with-stable-hand",
    "expression":{"all":[
      {"equals":{"binding":"blur","value":"true"}},
      {"equals":{"binding":"motion","value":"false"}}
    ]},
    "aggregation":{"method":"fraction","threshold":0.1}
  }],
  "unknown":"separate"
}
```

The central `quality/motion_blur@v2` and `quality/rgb_exception@v1` contracts
are bundled and can be selected directly. Other quality schemas resolve through
the Dataset-local registry with `label_fields` and `target_schemas`, including
historical multi-field Vision/Hand results. Its first provenance reference must
identify the declared target Stream in this Dataset version. Thus explicit
hand target IDs also select their actual source and side. RGB-bound quality
must match the window's RGB target and any declared camera/pixel domain.
Historical `quality/motion_blur@v1` is deliberately unsupported because its
semantics differ from v2. Existing supported results need no rewriting.

Expressions support `all`, `any`, `not`, and `equals` only. `equals true` or
`equals false` on `unknown` remains unknown; `equals unknown` explicitly tests
missing evidence. Boolean combinations use three-valued logic: false dominates
`all`, true dominates `any`. Nearest alignment picks the earlier timestamp on
a tie. A nearest row labeled unknown stays unknown; it is never skipped.
RGB-target labels require exact alignment. Nearest alignment is available only
for native hand-target labels projected onto window RGB timestamps. Before
alignment, every quality Stream must retain its own target's exact timestamps,
count and timestamp origin. Missing or shifted native rows are malformed input,
not unknown evidence. All declared label columns, Arrow dtypes and File storage
contracts are checked, including fields not selected by the policy. Core
quality provenance must use `origin=derived` with method/code/config identities
present. Native input Streams retain their own origin classifications.
Alignment cannot cross trajectories. These are selection-time alignments,
not new canonical observations.

Rules are evaluated on actual RGB frame timestamps inside each window.
`any` and `all` preserve unknown unless a known value decides the result.
`fraction` excludes when known true frames / all RGB frames reaches the
inclusive threshold; it keeps when even counting all unknown frames as true
cannot reach it. Otherwise the result is unknown. Empty windows are unknown.
Rules combine as OR for exclusion. `unknown` can explicitly be `keep` or
`exclude`; the default `separate` keeps an undecided index. The original
tri-state result is retained even when this override is applied.

The output includes window decisions, separate indices, per-rule true/false/
unknown counts, pairwise true-rule overlap, exact policy, Dataset identity,
metadata/contract/quality-payload SHA256 hashes and input-manifest hashes.
RGB times are frozen through extent metadata; video pixels are not read.
Durations are requested interval nanoseconds, not inferred usable footage.
Bindings may additionally declare `support_stream_ids` as an exact set of
non-target WMData support references and `side` as `left` or `right` to assert
the expected hand input. These assertions are optional; absent supports in a
valid unknown result are not guessed or required. An asserted side without
a verifiable hand input fails. The report includes the engine version and a
hash of installed Python code and bundled contracts.

Both sum of window durations and union per trajectory/RGB are reported;
overlapping camera views must not be interpreted as unique scene time.
Output must be a new file outside the Dataset. Existing outputs are rejected.
