# WMData Benchmark Decontamination (`wmdata-decontamination`)

`wmdata-decontamination` provides a fail-closed, four-layer benchmark decontamination engine for **EvoPhys WMData** Core 1.0 packages and candidate trajectory tables. It prevents overlapping rooms, capture sessions, renamed takes, or visually near-identical clips from leaking between evaluation benchmarks (such as **LotusTea-Bench**, **WorldOracle**, and **WorldMemBench**) and foundation/post-training corpora.

## Four-Layer Defense in Depth

1. **Layer 1 — Exact Identifier, Holdout Split & Fail-Closed Session Metadata Gate**
   - Rejects trajectories flagged as held-out evaluation splits (`is_held_out_split = True`) or matching per-trajectory Core 1.0 identifiers (`trajectory_id`, `source_recording_id`, `parent_recording_id`, `participant_group_id`), per-trajectory provenance `source_refs`, and per-trajectory file paths.
   - Rejects trajectories missing all session/recording metadata fail-closed by default (`require_session_metadata = True`, overrideable only via `--allow-incomplete-session-metadata`), without ever substituting `dataset_id` as a synthetic session key or ingesting dataset-family `"source"` fields as exclusion keys.
2. **Layer 2 — Capture-Time Session Window & Normalized Key Anti-Join**
   - Extracts UUIDs, `>=16`-character hexadecimal hashes, episode directories, and UTC-normalized capture timestamps (`YYYYMMDD_HHMMSS`, compact ISO `YYYYMMDDTHHMMSSZ`, timezone-aware ISO-8601, and Unix epochs in s/ms/ns on dedicated timestamp fields) while ignoring generic filename stems (`rgb.mp4`, `left_camera.mp4`, `wrist_camera.mp4`, `history.mp4`).
   - Persists benchmark capture epochs (`benchmark_epochs.parquet` + Arrow schema metadata) alongside `exclusion_keys.parquet` so `--session-window-seconds` (e.g., `1800` for a 30-minute session buffer) works seamlessly across multi-process `build-registry` and `audit-package` workflows.
3. **Layer 3 — Fixed-Point Transitive Alias Closure**
   - Computes fixed-point closure across explicit alias edges (`aliases.json`) and shared extracted non-generic identity keys so multi-hop renames crossing paths, UUIDs, hexadecimal hashes, and take IDs cannot bypass exclusion regardless of load order.
4. **Layer 4 — Fail-Closed Perceptual Near-Duplicate Screening (DINOv2)**
   - Flags candidate windows/trajectories whose exact L2-normalized DINOv2 CLS cosine similarity against any benchmark fingerprint meets or exceeds `--cosine-threshold` (default `0.96`), storing namespaced `cid|<candidate_id>` exclusions so even candidates with generic names cannot survive anti-joins.
   - Fails closed on empty evaluation banks, invalid thresholds outside `(0, 1]`, shape mismatches, non-finite values, or zero/degenerate L2-norm vectors (`<= 1e-12`).

All layers materialize into an auditable `exclusion_keys.parquet` registry (plus `benchmark_epochs.parquet`) and execute a declarative SQL anti-join via DuckDB (when installed) or a bit-identical SQLite + PyArrow fallback. Missing or empty exclusion manifests fail closed.

## Installation

```bash
# Core decontamination registry, anti-join engine, and CLI
python -m pip install -e . -e "integrations/decontamination[test]"

# Optional DuckDB backend and DINOv2 perceptual extractor dependencies
python -m pip install -e "integrations/decontamination[duckdb,perceptual]"
```

## CLI Usage

```bash
# 1. Compile multiple benchmark manifests + aliases + optional Layer 4 DINOv2 screening
wmdata-decontaminate build-registry \
  --benchmark lotustea=/path/to/lotustea_manifest.jsonl \
  --benchmark worldoracle=/path/to/worldoracle.json \
  --benchmark worldmembench=/path/to/worldmembench.csv \
  --aliases /path/to/aliases.json \
  --eval-embeddings /path/to/eval_dinov2.npy \
  --candidate-embeddings /path/to/candidate_dinov2.npz \
  --cosine-threshold 0.96 \
  --output ./work/exclusion_keys.parquet

# 2. Audit a published WMData Core 1.0 package directly (exits 0 if clean, 2 if any match or missing session metadata)
wmdata-decontaminate audit-package \
  --dataset /path/to/wmdata_package \
  --registry ./work/exclusion_keys.parquet \
  --eval-embeddings /path/to/eval_dinov2.npy \
  --candidate-embeddings /path/to/package_dinov2.npz \
  --cosine-threshold 0.96 \
  --session-window-seconds 1800 \
  --work-dir ./work/audit_tables \
  --output ./work/decontamination_report.json
```

Pass `--allow-incomplete-session-metadata` to `audit-package` only when auditing legacy or synthetic packages that intentionally omit `parent_recording_id`, `participant_group_id`, and `source_recording_id` in `meta/trajectories.parquet`.

## Python API

```python
from wmdata_decontamination import (
    DecontaminationRegistry,
    DecontaminationTable,
    TrajectoryCandidate,
)

registry = DecontaminationRegistry(session_window_seconds=1800)
registry.load_benchmark_manifest("lotustea_manifest.jsonl", benchmark_name="lotustea")
registry.exclude_perceptual_near_duplicates(
    candidate_ids=["traj_001", "traj_002"],
    candidate_embeddings=cand_dinov2_embs,
    eval_embeddings=eval_dinov2_embs,
    cosine_threshold=0.96,
)

engine = DecontaminationTable("./work/decontam", require_session_metadata=True)
engine.write_candidates(
    [
        TrajectoryCandidate(
            candidate_id="traj_001",
            recording_id="rec_20261015_090000",
            session_id="session_lab_a_01",
            capture_timestamp_utc="2026-10-15T09:00:00Z",
        )
    ],
    registry=registry,
)
engine.write_exclusion_registry(registry)
clean_arrow_table = engine.query_clean_candidates()
```
