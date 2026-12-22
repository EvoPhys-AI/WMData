# WMData hand comparison

`wmdata-hand-review` is a read-only, non-normative workflow for displaying the
difference between a baseline/source `hand/landmarks21@v1` Stream and a
derived `hand/landmarks21@v1` Stream. It produces the same tables, figures, clip overlays, and HTML
layout on every run with the same inputs and configuration.

The original Stream is a **baseline, not ground truth**. The workflow therefore
uses the words distance, difference, ratio, coverage, and fluctuation. It does
not label a large difference as an error or turn the metrics into a quality
score.

The generated HTML, static figures, and RGB overlay labels use Simplified
Chinese (`zh-CN`). The package bundles Source Han Sans CN so the output is
rendered consistently on local machines and headless workers.

## Install

From the repository root:

```bash
python -m pip install -e ./integrations/reviewers/assets
python -m pip install -e "./integrations/reviewers/hand_comparison[test]"
```

## One-command workflow

The baseline and candidate may be separate Dataset Roots, or the same Root when
the formal derived hand Streams have been appended to a published package:

```bash
wmdata-hand-review build \
  --baseline-root /path/to/baseline-wmdata \
  --candidate-root /path/to/wmdata-with-derived-hand \
  --audit-root /optional/path/to/candidate-hand-audit \
  --camera-side left \
  --output-root /path/outside-datasets/hand-review
```

The output root must be outside both immutable Dataset Roots. By default the
command creates three six-second, uniformly spaced clips for every trajectory.
Pass an existing JSON, JSONL, or Parquet manifest with `--samples`, or change
the fixed sampling policy using `--samples-per-trajectory` and `--clip-seconds`.
Sampled overlays seek to the keyframes preceding the selected clips; they do not
decode the unselected intervals between clips. Use `--skip-overlay` when only
static review is needed.
An external manifest is normalized into the bundle as
`sampling_manifest.parquet`; its SHA-256 is recorded in `receipt.json` by default. Pass `build --no-checksums`
to omit all report-receipt digests without reading files for hashing.

Camera selection is explicit command-line state: use `--camera-side left|right`
for the side and `--camera-frame-id FRAME_ID` when a Dataset has an exact frame
name. Overlay width and codec are likewise set with `--overlay-width` and
`--video-codec`; there is no external workflow configuration file.

To display new hand results on an already saved rectified video package, pass
`--overlay-root /path/to/saved-video-wmdata` and repeat
`--overlay-rgb-stream-id STREAM_ID` once per sampled trajectory. Select the
rectified RGB Stream explicitly when raw and rectified views share the same
camera frame. Metrics still come from `--candidate-root`; only overlay RGB,
camera poses and pixel-domain calibration come from the overlay package.
Both packages must preserve the same trajectory identities, reference
coordinates and RGB timeline. There is no automatic cross-dataset registration.
The tool uses the selected video's registered projection model: for a saved
f480 pinhole video, points are transformed into that camera and projected with
its f480 intrinsics, then scaled to the displayed clip resolution. It does not
reuse DS pixel coordinates or the inference detector/local focal lengths.
Selected Stream IDs, pixel domains and calibration schemas are recorded in the
overlay manifest. Clip MP4 metadata is written at the front for web playback.

That clip manifest requires:

| Field | Meaning |
|---|---|
| `sample_id` | Unique, filesystem-safe review identifier |
| `trajectory_index` | Candidate package trajectory index |
| `start_timestamp_ns` | Inclusive canonical clip start |
| `end_timestamp_ns` | Inclusive canonical clip end |

Optional fields such as `trajectory_id`, `anchor_timestamp_ns`, and `reason`
are preserved in the overlay manifest and `report/data.json`; the visible
report uses fixed Chinese clip labels instead of displaying raw manifest text.

## Multiple completed reviews in one HTML

Dataset selection stays outside this tool. Once the selected data paths have
been processed into review bundles, list those bundle paths in their intended
display order. `collection-report` never samples dataset entries; the clip
sampling described above belongs only to each completed review bundle.

```json
{
  "format_version": 1,
  "title": "Derived Hand Collection Review",
  "items": [
    {
      "id": "operating-box-01",
      "label": "Operating Box 01",
      "review_path": "operating-box-01"
    },
    {
      "id": "power-switch-02",
      "label": "Power Switch 02",
      "review_path": "power-switch-02"
    }
  ]
}
```

The collection manifest has one non-empty, ordered `items` list:

| Field | Required | Meaning |
|---|---|---|
| `format_version` | yes | Must be `1` |
| `title` | no | Page title; uses a fixed Simplified Chinese default when omitted |
| `items[].id` | yes | Unique identifier using letters, digits, `.`, `_`, or `-` |
| `items[].label` | no | Human-facing item name; defaults to a numbered dataset label when omitted |
| `items[].review_path` | yes | Unique relative POSIX path to a completed review bundle |

No other fields are accepted. `review_path` is resolved below the common
output root; absolute paths, path escapes, symlink escapes, and the reserved
`report` directory are rejected. The output root must already exist and contain
all listed bundles. Build the collection page with:

```bash
wmdata-hand-review collection-report \
  --manifest /path/to/collection.json \
  --output-root /path/to/hand-review-collection
```

The command writes `hand-review-collection/report/index.html`, `data.json`, and `receipt.json`.
The HTML contains the ordered overview and every dataset's complete trajectory
figures and overlays; it does not use iframes or merely link to separate pages.
Images load lazily and videos load on demand. Dataset-level quantiles remain
separate and are never averaged together. The command only reads the listed
review bundles and does not discover, select, process, or modify datasets.

## Output bundle

```text
hand-review/
  receipt.json
  comparison_samples.parquet
  trajectory_summary.parquet
  dataset_summary.json
  sampling_manifest.parquet
  figure_manifest.json
  overlay_manifest.json
  figures/trajectory-00000/
    motion-orthogonal.{svg,png}
    motion-timeline.{svg,png}
    difference-distributions.{svg,png}
    joint-difference.{svg,png}
  overlays/<sample-id>.mp4
  report/index.html
  report/data.json
```

`comparison_samples.parquet` is the single source for all downstream display.
It keeps both complete 21-point hands, status/coverage, direct differences, and
motion fields. Every row is anchored to one candidate/RGB frame and also
records how the baseline hand Stream was resampled (`exact`, `interpolated`,
`nearest`, or `unmatched`), the contributing baseline timestamps, their time
distance, and any rejection reason. This prevents the static figures, video
text, and report from quietly using different definitions.

## Fixed display definitions

- **Spatial distribution:** the complete wrist trajectory in XY, XZ, and YZ;
  left is blue, right is orange; circle is start and square is end.
- **Method identity:** baseline is thin/dashed/hollow; the derived candidate
  hand stream is thick/solid/filled. Failures remain gaps. Predicted frames use
  lower opacity when the optional audit supplies `kind=predicted`.
- **Wrist distance:** Euclidean distance between wrist joint 0, in millimetres.
- **Wrist-relative shape difference:** mean joint distance after subtracting
  each method's wrist, excluding joint 0.
- **Palm-normal angle:** angle between normals formed by wrist, index MCP, and
  little-finger MCP.
- **Hand-scale ratio:** candidate divided by baseline total skeleton-bone length.
- **Fluctuation:** wrist residual from a centred 0.5-second moving trend. The
  window uses the candidate/RGB time axis, derivatives use actual `dt`, and
  neither method crosses a non-valid gap.
- **Joint difference:** direct per-joint distance, displayed on a fixed hand
  diagram using the trajectory median.
- **Coverage/status:** explicit `both_valid`, `only_baseline`, `only_candidate`,
  or `neither`. The visible report calls `both_valid` a comparable frame.
  Overlay status lanes describe the candidate hand stream itself and therefore
  do not turn a valid candidate frame into a failure merely because its
  baseline is unavailable.

The palette and line/marker contract live in
`src/wmdata_hand_review/assets/visual-style.json` and are shared by Matplotlib,
OpenCV, and the HTML report. Source Han Sans CN is provided once by the shared
`wmdata-review-assets` runtime package.

## Staged commands

Each stage can run independently:

```bash
wmdata-hand-review compute --baseline-root ... --candidate-root ... --output-root ...
wmdata-hand-review sample --comparison .../comparison_samples.parquet --output .../samples.parquet
wmdata-hand-review render --comparison .../comparison_samples.parquet --output-root ...
wmdata-hand-review overlay --candidate-root ... --comparison ... --samples ... --output-root ...
wmdata-hand-review report --output-root ...
```

Stream discovery pairs a derived `hand/landmarks21@v1` candidate Stream against
a non-candidate baseline `hand/landmarks21@v1` Stream. Ambiguous discovery
fails closed; pass `--baseline-method-id` or `--candidate-method-id` explicitly
instead of accepting an arbitrary Stream.

When several original Streams have the same method (for example, independent
left-eye and right-eye reconstructions), repeat `--baseline-stream-id` to name
exactly one original Stream for every trajectory and hand side:

```bash
wmdata-hand-review build \
  --baseline-root /path/to/wmdata \
  --candidate-root /path/to/wmdata \
  --baseline-stream-id t00000-hand-left-eye-left \
  --baseline-stream-id t00000-hand-left-eye-right \
  --camera-side left \
  --output-root /path/outside-datasets/hand-review
```

For a multi-trajectory Dataset, include each trajectory's intended left/right
hand Stream IDs. Duplicate, unknown, unused, or incomplete selections fail;
the tool does not infer a source eye from Stream names or average independent
baselines. Method filters still apply. The explicit selection is recorded in
the summary and build receipt. `--camera-side` only selects the overlay view;
it does not select the original hand reconstruction.

## Alignment and safety

- The candidate derived-hand / left-RGB timestamps are the only output time
  axis; baseline-only timestamps do not create comparison rows.
- At each candidate timestamp, the baseline hand is linearly interpolated only
  between its immediately adjacent valid samples when their gap is at most
  25 ms. Interpolation never crosses an invalid sample or a larger gap.
- A nearest baseline sample is used only outside the baseline Stream's time
  range, and only within 10 ms. Otherwise the frame is explicitly marked
  unmatched with a machine-readable reason.
- Candidate frame indices and timestamps must exactly equal the left RGB Stream
  mapping before any report is produced.
- Camera pose is resampled onto each RGB timestamp using a bounded policy:
  exact samples are retained; otherwise translation is interpolated linearly
  and rotation follows the shortest SO(3) arc between adjacent valid poses.
  When interpolation is unavailable, the immediately nearest pose sample is
  accepted only when it is valid and within 100 ms. The resolver never searches
  past that sample, and poses more than 100 ms from the RGB frame are rejected.
- Calibration is the active registered sample at the RGB timestamp and must be
  valid. Missing pose alignment and missing calibration are reported separately
  on the overlay frame.
- Pinhole, OpenCV radtan5, OpenCV fisheye4, fisheye624, and Double Sphere
  calibration models are projected using their registered fields. DS overlays
  honor its full valid ray domain, including visible rays with non-positive Z.
- All package paths are resolved through File/Extent catalogs and root escapes
  fail. The tool never changes either input Dataset Root.
