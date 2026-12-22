from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wmdata_standard.caption import (
    CONTEXT, KEY_EVENT, SEGMENT,
    caption_arrow_schema,
    validate_caption_links, validate_caption_rows,
)
from wmdata_standard.contracts import registered_schemas, storage_contract
from wmdata_standard.validator import validate_dataset
from test_validator import _build_dataset, _file_row, _refresh_file_metadata


def _row(schema_id, **values):
    row = dict.fromkeys(caption_arrow_schema(schema_id).names)
    row.update(values)
    return row


def _rows():
    segments = [
        _row(SEGMENT, timestamp_ns=100_000_000, end_timestamp_ns=350_000_000,
             segment_id="action-1", status="valid", language="en",
             action="pull right door open", arm="right", hands_visible="true"),
        _row(SEGMENT, timestamp_ns=350_000_000, end_timestamp_ns=700_000_000,
             segment_id="action-2", status="valid", language="en",
             action="release door and look inside", arm="right", hands_visible="false"),
    ]
    contexts = [_row(CONTEXT, timestamp_ns=0, end_timestamp_ns=750_000_000,
                     context_id="context-1", scope_kind="subsequence", status="valid",
                     language="en", viewpoint="first_person", key_events_status="provided")]
    events = [_row(KEY_EVENT, timestamp_ns=350_000_000, event_id="event-1",
                   context_stream_id="contexts", context_id="context-1",
                   language="en", label="Open the right cabinet door",
                   kind="subgoal_complete", outcome="success", note="")]
    return {SEGMENT: segments, CONTEXT: contexts, KEY_EVENT: events}


def test_registry_resolves_flat_contracts_and_storage():
    schemas = registered_schemas()["schemas"]
    storage = storage_contract()
    for sid in (SEGMENT, CONTEXT, KEY_EVENT):
        schema = caption_arrow_schema(sid)
        assert schemas[sid]["schema_id"] == sid
        assert schemas[sid]["additional_payload_fields"] is False
        assert len(schema.names) == len(set(schema.names))
        assert all(not pa.types.is_struct(field.type) for field in schema)
        assert storage["required_stream_content_types"][sid] == [sid.split("@")[0]]
        assert storage["content_types"][sid.split("@")[0]]["schema_ids"] == [sid]
    assert {"action", "arm", "hands_visible", "progress", "camera_view"} <= set(caption_arrow_schema(SEGMENT).names)
    assert "caption" not in caption_arrow_schema(SEGMENT).names
    assert "key_events" not in caption_arrow_schema(CONTEXT).names
    assert "segment_id" not in caption_arrow_schema(KEY_EVENT).names


def test_sample_caption_readback_roundtrips_as_typed_parquet(tmp_path):
    rows = json.loads((Path(__file__).parents[1] / "examples/caption/sample_short_rows.json").read_text())
    for sid, key in ((SEGMENT, "segment_rows"), (CONTEXT, "context_rows"), (KEY_EVENT, "key_event_rows")):
        assert validate_caption_rows(sid, rows[key]) == []
        table = pa.Table.from_pylist(rows[key], schema=caption_arrow_schema(sid))
        path = tmp_path / (key + ".parquet")
        pq.write_table(table, path, row_group_size=1)
        assert pq.read_table(path).to_pylist() == rows[key]
    assert pq.read_table(tmp_path / "segment_rows.parquet", columns=["action", "arm"])["arm"].to_pylist() == ["right", "right"]
    event = rows["key_event_rows"][0]
    assert event["timestamp_ns"] == 14_000_000_000


@pytest.mark.parametrize("change,expected", [
    ({"arm": "center"}, "invalid enum"),
    ({"hands_visible": True}, "expected string"),
    ({"action": None}, "valid row requires action"),
    ({"action": "  "}, "nonempty"),
    ({"progress": 1.1}, "numeric range"),
    ({"progress": float("nan")}, "finite"),
    ({"progress": 0.5}, "requires progress_scope_kind"),
    ({"progress_scope_kind": "unknown", "progress_scope_timestamp_ns": 0}, "null bounds"),
    ({"progress_scope_timestamp_ns": 0}, "require a kind"),
    ({"progress_scope_kind": "task", "progress_scope_timestamp_ns": 0,
      "progress_scope_end_timestamp_ns": 500_000_000}, "goal description"),
    ({"end_timestamp_ns": 100_000_000}, "start < end"),
    ({"timestamp_ns": -1}, "trajectory timestamp"),
    ({"status": "fail", "fail_reason": "generation failed"}, "null semantic"),
    ({"fail_reason": "unreviewed"}, "valid row must have null"),
    ({"caption": {"action": "nested"}}, "columns must exactly"),
    ({"end_effectors": [{"side": "left", "kind": "camera", "motion": None, "visibility": None}]}, "invalid enum"),
])
def test_reject_invalid_segment_claims(change, expected):
    row = _rows()[SEGMENT][0]
    row.update(change)
    assert any(expected in message for message in validate_caption_rows(SEGMENT, [row]))


def test_visibility_is_independent_of_participating_hand():
    row = _rows()[SEGMENT][0]
    row.update(arm="both", hands_visible="false", end_effectors=[], target_objects=[])
    assert validate_caption_rows(SEGMENT, [row]) == []
    row.update(progress=0.8, progress_scope_kind="unknown")
    assert validate_caption_rows(SEGMENT, [row]) == []


def test_known_progress_scope_and_failure_rows():
    row = _rows()[SEGMENT][0]
    row.update(progress=0.5, progress_scope_kind="task", progress_scope_timestamp_ns=0,
               progress_scope_end_timestamp_ns=500_000_000, progress_scope_description="Open the cabinet")
    assert validate_caption_rows(SEGMENT, [row]) == []
    for sid in (SEGMENT, CONTEXT):
        failed = _row(sid, timestamp_ns=0, end_timestamp_ns=1, status="fail", fail_reason="no usable evidence")
        failed["segment_id" if sid == SEGMENT else "context_id"] = "failed"
        if sid == CONTEXT:
            failed["scope_kind"] = "subsequence"
        assert validate_caption_rows(sid, [failed]) == []
        failed["fail_reason"] = ""
        assert any("requires fail_reason" in message for message in validate_caption_rows(sid, [failed]))


def test_sparse_visibility_does_not_claim_verified_frame():
    row = _rows()[SEGMENT][0]
    visibility = dict(initial_visible=False, first_visible_timestamp_ns=200_000_000,
                      first_visible_time_basis="first_observed_sample", evidence="Sample at 0.2s")
    row["end_effectors"] = [dict(side="right", kind="human_hand", motion="reaches", visibility=visibility)]
    assert validate_caption_rows(SEGMENT, [row]) == []
    visibility["first_visible_time_basis"] = None
    assert any("supplied together" in message for message in validate_caption_rows(SEGMENT, [row]))
    visibility["first_visible_time_basis"] = "first_observed_sample"
    visibility["first_visible_timestamp_ns"] = row["end_timestamp_ns"]
    assert any("outside segment" in message for message in validate_caption_rows(SEGMENT, [row]))


def test_context_nested_time_and_completion_constraints():
    row = _rows()[CONTEXT][0]
    row["state_changes"] = [{"timestamp_ns": row["end_timestamp_ns"], "object": "door", "from": "closed", "to": "open"}]
    assert any("half-open" in message for message in validate_caption_rows(CONTEXT, [row]))
    row["state_changes"] = None
    row["completion_completed_at_ns"] = 100_000_000
    assert any("completion_outcome" in message for message in validate_caption_rows(CONTEXT, [row]))
    row["completion_outcome"] = "success"
    assert validate_caption_rows(CONTEXT, [row]) == []
    row["tasks"] = [dict(task_id="t", timestamp_ns=0, end_timestamp_ns=100_000_000,
                        task="open door", objects=None, outcome="success",
                        success_predicate=None, completed_at_ns=100_000_000, note=None)]
    assert any("task completion" in message for message in validate_caption_rows(CONTEXT, [row]))


def _links(data=None):
    data = data or _rows()
    rows = {"actions": data[SEGMENT], "contexts": data[CONTEXT], "events": data[KEY_EVENT]}
    streams = {"actions": {"schema_id": SEGMENT}, "contexts": {"schema_id": CONTEXT}, "events": {"schema_id": KEY_EVENT}}
    targets = dict.fromkeys(streams, "rgb-0")
    return rows, streams, targets


def test_event_at_action_boundary_has_no_forced_action_association():
    rows, streams, targets = _links()
    assert rows["events"][0]["timestamp_ns"] == rows["actions"][0]["end_timestamp_ns"]
    assert validate_caption_links(rows, streams, targets) == []


@pytest.mark.parametrize("mutation,expected", [
    ("missing_context", "unknown context"),
    ("wrong_stream", "unknown context"),
    ("end_boundary", "half-open context"),
    ("failed_context", "valid half-open context"),
    ("empty_with_event", "key_events_status"),
    ("provided_without_event", "key_events_status"),
    ("different_rgb", "same target RGB"),
])
def test_event_foreign_keys_and_reporting_status(mutation, expected):
    rows, streams, targets = _links()
    if mutation == "missing_context":
        rows["events"][0]["context_id"] = "missing"
    elif mutation == "wrong_stream":
        rows["events"][0]["context_stream_id"] = "actions"
    elif mutation == "end_boundary":
        rows["events"][0]["timestamp_ns"] = rows["contexts"][0]["end_timestamp_ns"]
    elif mutation == "failed_context":
        rows["contexts"][0]["status"] = "fail"
    elif mutation == "empty_with_event":
        rows["contexts"][0]["key_events_status"] = "empty"
    elif mutation == "provided_without_event":
        rows["events"] = []
    elif mutation == "different_rgb":
        targets["events"] = "rgb-1"
    assert any(expected in message for message in validate_caption_links(rows, streams, targets))


def test_no_events_and_multiple_context_streams_are_unambiguous():
    rows, streams, targets = _links()
    rows["events"] = []
    for status in ("empty", "not_provided"):
        rows["contexts"][0]["key_events_status"] = status
        assert validate_caption_links(rows, streams, targets) == []
    rows, streams, targets = _links()
    rows["contexts-2"] = copy.deepcopy(rows["contexts"])
    rows["contexts-2"][0]["key_events_status"] = "empty"
    streams["contexts-2"] = {"schema_id": CONTEXT}
    targets["contexts-2"] = "rgb-0"
    assert validate_caption_links(rows, streams, targets) == []


@pytest.fixture(scope="module")
def base_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("caption-base")
    _build_dataset(root)
    return root


@pytest.fixture
def caption_dataset(tmp_path, base_dataset):
    root = tmp_path / "dataset"
    shutil.copytree(base_dataset, root)
    meta = {name: pq.read_table(root / "meta" / (name + ".parquet")).to_pylist()
            for name in ("streams", "provenance", "files", "extents")}
    descriptor = json.loads((root / "dataset.json").read_text())
    namespace = f"wmdata:{descriptor['dataset_id']}:{descriptor['dataset_version']}"
    meta["provenance"].append(dict(provenance_id="prov-caption", origin="derived",
        method_id="caption/test@v1", code_version="test", config_digest="sha256:" + "a"*64,
        source_refs=[dict(kind="wmdata_stream", namespace=namespace, object_id="rgb-0", checksum=None)]))
    rows = _rows()
    for index, (sid, schema_id) in enumerate((("actions", SEGMENT), ("contexts", CONTEXT), ("events", KEY_EVENT))):
        relative = f"data/caption/test/{sid}.parquet"
        table = pa.Table.from_pylist(rows[schema_id], schema=caption_arrow_schema(schema_id))
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path, row_group_size=1)
        fid = 20 + index
        meta["streams"].append(dict(stream_id=sid, trajectory_index=0, modality="caption",
            schema_id=schema_id, sample_count=len(table), timestamp_origin="sensor_capture",
            provenance_id="prov-caption", camera_frame_id="camera-0", pixel_domain_id="pixels-0", side=None))
        meta["files"].append(_file_row(fid, relative, "parquet", schema_id.split("@")[0],
                                     "parquet_aligned_v1", path))
        for offset in range(len(table)):
            meta["extents"].append(dict(stream_id=sid, logical_sample_start=offset,
                logical_sample_count=1, file_id=fid, row_group_id=offset,
                row_offset_in_group=None, video_pts_start=None, video_frame_pts=None, video_timestamp_ns=None))
    for name, values in meta.items():
        pq.write_table(pa.Table.from_pylist(values), root / "meta" / (name + ".parquet"))
    return root


def _rewrite_payload(root, sid, table):
    path = root / f"data/caption/test/{sid}.parquet"
    pq.write_table(table, path, row_group_size=1)
    _refresh_file_metadata(root, {"actions": 20, "contexts": 21, "events": 22}[sid], path)


def test_complete_package_with_different_rgb_and_caption_rates(caption_dataset):
    assert validate_dataset(caption_dataset).ok
    report = validate_dataset(caption_dataset, deep=True)
    assert report.validation_status == "PASS", report.errors


@pytest.mark.parametrize("mutation,expected", [
    ("duplicate_identity", "duplicate segment_id"),
    ("float32_progress", "Arrow types"),
    ("bool_visibility", "Arrow types"),
    ("json_list", "Arrow types"),
    ("missing_optional_column", "columns"),
    ("bad_event_reference", "unknown context"),
    ("outside_rgb", "RGB timestamp support"),
    ("nested_wrong_type", "Arrow types"),
])
def test_deep_package_validation_catches_payload_errors(caption_dataset, mutation, expected):
    sid = "events" if mutation == "bad_event_reference" else "actions"
    table = pq.read_table(caption_dataset / f"data/caption/test/{sid}.parquet")
    if mutation == "duplicate_identity":
        table = table.set_column(table.schema.get_field_index("segment_id"), "segment_id", pa.array(["same", "same"]))
    elif mutation == "float32_progress":
        table = table.set_column(table.schema.get_field_index("progress"), "progress", pa.array([None, None], type=pa.float32()))
    elif mutation == "bool_visibility":
        table = table.set_column(table.schema.get_field_index("hands_visible"), "hands_visible", pa.array([True, False]))
    elif mutation == "json_list":
        table = table.set_column(table.schema.get_field_index("target_objects"), "target_objects", pa.array(["[]", "[]"]))
    elif mutation == "missing_optional_column":
        table = table.drop(["notes"])
    elif mutation == "bad_event_reference":
        table = table.set_column(table.schema.get_field_index("context_id"), "context_id", pa.array(["missing"]))
    elif mutation == "outside_rgb":
        table = table.set_column(table.schema.get_field_index("end_timestamp_ns"), "end_timestamp_ns", pa.array([350_000_000, 800_000_000], type=pa.int64()))
    elif mutation == "nested_wrong_type":
        table = table.set_column(table.schema.get_field_index("uncertainties"), "uncertainties",
                                 pa.array([[1], None], type=pa.list_(pa.int64())))
    _rewrite_payload(caption_dataset, sid, table)
    report = validate_dataset(caption_dataset, deep=True)
    assert not report.ok
    assert any(expected in message for message in report.errors), report.errors


@pytest.mark.parametrize("mutation,expected", [
    ("missing_rgb", "exactly one local RGB"),
    ("camera_mismatch", "binding differs"),
    ("clock_mismatch", "binding differs"),
    ("native_origin", "derived or exact_conversion"),
    ("missing_config", "config_digest"),
])
def test_metadata_validation_enforces_caption_binding(caption_dataset, mutation, expected):
    name = "streams" if mutation in {"camera_mismatch", "clock_mismatch"} else "provenance"
    path = caption_dataset / "meta" / (name + ".parquet")
    table = pq.read_table(path)
    rows = table.to_pylist()
    if name == "streams":
        row = next(row for row in rows if row["stream_id"] == "actions")
        row["camera_frame_id" if mutation == "camera_mismatch" else "timestamp_origin"] = (
            "camera-other" if mutation == "camera_mismatch" else "derived_cfr")
    else:
        row = next(row for row in rows if row["provenance_id"] == "prov-caption")
        if mutation == "missing_rgb":
            row["source_refs"] = []
        elif mutation == "native_origin":
            row["origin"] = "native"
        else:
            row["config_digest"] = None
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
    report = validate_dataset(caption_dataset)
    assert not report.ok
    assert any(expected in message for message in report.errors), report.errors


def test_segment_only_package(caption_dataset):
    # Removing optional context/events does not invalidate action publication.
    root = caption_dataset
    for name in ("streams", "files", "extents"):
        path = root / "meta" / (name + ".parquet")
        table = pq.read_table(path)
        rows = [row for row in table.to_pylist()
                if row.get("stream_id") not in {"contexts", "events"} and row.get("file_id") not in {21, 22}]
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
    (root / "data/caption/test/contexts.parquet").unlink()
    (root / "data/caption/test/events.parquet").unlink()
    report = validate_dataset(root, deep=True)
    assert report.ok, report.errors


@pytest.mark.parametrize("kind,case", [
    (kind, case) for kind in ("task", "subsequence", "recording")
    for case in ("before", "after", "boundary")
] + [("unknown", "unknown")])
def test_progress_scope_stays_within_target_rgb(caption_dataset, kind, case):
    # A positive RGB origin makes an early scope nonnegative and otherwise valid.
    extents_path = caption_dataset / "meta/extents.parquet"
    extents = pq.read_table(extents_path)
    extent_rows = extents.to_pylist()
    for extent in extent_rows:
        if extent["stream_id"] == "rgb-0":
            extent["video_timestamp_ns"] = [t + 50_000_000 for t in extent["video_timestamp_ns"]]
    pq.write_table(pa.Table.from_pylist(extent_rows, schema=extents.schema), extents_path)
    contexts = pq.read_table(caption_dataset / "data/caption/test/contexts.parquet")
    context_rows = contexts.to_pylist()
    context_rows[0]["timestamp_ns"] = 50_000_000
    _rewrite_payload(caption_dataset, "contexts", pa.Table.from_pylist(context_rows, schema=contexts.schema))

    path = caption_dataset / "data/caption/test/actions.parquet"
    table = pq.read_table(path)
    rows = table.to_pylist()
    for row in rows:
        row.update(progress=0.5, progress_scope_kind=kind,
                   progress_scope_timestamp_ns=None if case == "unknown" else
                       0 if case == "before" else 50_000_000,
                   progress_scope_end_timestamp_ns=None if case == "unknown" else
                       1_000_000_000_000 if case == "after" else 800_000_000,
                   progress_scope_description=None if case == "unknown" else "Open the cabinet")
    _rewrite_payload(caption_dataset, "actions", pa.Table.from_pylist(rows, schema=table.schema))
    report = validate_dataset(caption_dataset, deep=True)
    assert report.ok is (case in {"boundary", "unknown"}), report.errors
    if not report.ok:
        assert report.errors and all("progress scope lies outside target RGB timestamp support" in e
                                     for e in report.errors), report.errors
    assert pq.read_table(path).to_pylist() == rows  # Validation never clips or rewrites.
