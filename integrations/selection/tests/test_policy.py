import copy
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wmdata_selection.policy import select
from wmdata_selection.cli import main


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def inputs(tmp_path):
    root = tmp_path / "dataset"
    write_json(root / "dataset.json", {"dataset_id":"test", "dataset_version":"1", "wmdata_version":"1.0", "storage_profile":"wmdata_base_storage_v1"})
    sid = "evophys/quality/hand_motion@v1"
    streams = [
        {"stream_id":"rgb", "schema_id":"rgb/frames@v1", "modality":"rgb", "sample_count":3, "trajectory_index":0, "provenance_id":"native", "camera_frame_id":"camera", "pixel_domain_id":"raw"},
        {"stream_id":"hand", "schema_id":"hand/landmarks21@v1", "modality":"hand", "sample_count":3, "trajectory_index":0, "provenance_id":"native", "side":"left"},
        {"stream_id":"quality", "schema_id":sid, "modality":"evophys.quality", "sample_count":3, "trajectory_index":0, "provenance_id":"derived"}]
    for stream in streams:
        stream["timestamp_origin"] = "sensor_capture"
    tables = {"streams":streams, "trajectories":[{"trajectory_index":0,"trajectory_id":"recording"}],
              "provenance":[{"provenance_id":"native","origin":"native","source_refs":[]},
                            {"provenance_id":"derived","origin":"derived","method_id":"hand_motion@v1","code_version":"test","config_digest":"test","source_refs":[{"kind":"wmdata_stream","namespace":"wmdata:test:1","object_id":"hand","checksum":None}]}],
              "files":[{"file_id":"video","relative_path":"data/rgb.mp4","storage_type":"video","content_type":"rgb_video"},
                       {"file_id":"labels","relative_path":"data/labels.parquet","storage_type":"parquet","content_type":"evophys/quality/hand_motion","format_version":"parquet_aligned_v1"},
                       {"file_id":"hand-file","relative_path":"data/hand.parquet","storage_type":"parquet","content_type":"hand_landmarks21","format_version":"parquet_aligned_v1"}],
              "extents":[{"stream_id":"rgb","file_id":"video","logical_sample_start":0,"logical_sample_count":3,"video_timestamp_ns":[10,20,30],"video_frame_pts":[0,1,2],"row_group_id":None},
                         {"stream_id":"quality","file_id":"labels","logical_sample_start":0,"logical_sample_count":3,"row_group_id":0,"video_timestamp_ns":None,"video_frame_pts":None},
                         {"stream_id":"hand","file_id":"hand-file","logical_sample_start":0,"logical_sample_count":3,"row_group_id":0,"video_timestamp_ns":None,"video_frame_pts":None}]}
    for name, rows in tables.items():
        path = root / "meta" / f"{name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        columns = set().union(*(row.keys() for row in rows))
        pq.write_table(pa.Table.from_pylist([{k: row.get(k) for k in columns} for row in rows]), path)
    (root / "data").mkdir()
    pq.write_table(pa.table({"timestamp_ns":[9,19,31], "motion_outlier":["true","unknown","false"]}), root / "data/labels.parquet")
    pq.write_table(pa.table({"timestamp_ns":[9,19,31]}), root / "data/hand.parquet")
    write_json(root / "extensions/registry.json", {"registry_format":"wmdata_dataset_local_registry@v1","schemas":[{"schema_id":sid,"modality":"evophys.quality","contract_path":"schemas/motion.json"}]})
    write_json(root / "extensions/schemas/motion.json", {"schema_id":sid,"modality":"evophys.quality","target_schemas":["hand/landmarks21@v1"],"label_fields":["motion_outlier"],"storage":{"content_type":"evophys/quality/hand_motion","storage_type":"parquet","format_version":"parquet_aligned_v1"}})
    windows = [{"id":"a","trajectory_index":0,"rgb_stream_id":"rgb","start_ns":10,"end_ns":21},
               {"id":"b","trajectory_index":0,"rgb_stream_id":"rgb","start_ns":20,"end_ns":31}]
    policy = {"bindings":{"m":{"stream_id":"quality","field":"motion_outlier","target_stream_id":"hand","alignment":{"method":"nearest","tolerance_ns":2}}},
              "rules":[{"id":"motion","expression":{"equals":{"binding":"m","value":"true"}},"aggregation":{"method":"any"}}]}
    return root, windows, policy


def test_native_hand_alignment_and_overlap(inputs):
    root, windows, policy = inputs
    result = select(root, windows, policy)
    assert result["indices"] == {"keep":[], "exclude":["a"], "unknown":["b"]}
    assert result["duration"]["window_sum_ns"] == 22
    assert result["duration"]["union_per_rgb_ns"] == 21
    assert "data/labels.parquet" in result["source_sha256"]


def test_fraction_bounds_unknown_override_and_boolean(inputs):
    root, windows, policy = inputs
    rule = policy["rules"][0]
    rule["aggregation"] = {"method":"fraction","threshold":0.75}
    result = select(root, windows, policy)
    assert result["indices"]["unknown"] == ["a"]
    assert result["indices"]["keep"] == ["b"]
    policy["unknown"] = "exclude"
    assert select(root, windows, policy)["windows"][0]["predicate_decision"] == "unknown"
    rule["expression"] = {"all":[rule["expression"], {"not":{"equals":{"binding":"m","value":"unknown"}}}]}
    assert select(root, windows, policy)["indices"]["keep"] == ["a","b"]


def test_exact_missing_and_empty_windows(inputs):
    root, windows, policy = inputs
    policy["bindings"]["m"]["alignment"] = {"method":"exact"}
    windows.append({**windows[0], "id":"empty", "start_ns":40,"end_ns":50})
    assert select(root, windows, policy)["indices"]["unknown"] == ["a","b","empty"]


@pytest.mark.parametrize("mutation", ["field", "target", "tolerance", "trajectory", "expression", "duplicate"])
def test_reject_bad_configuration(inputs, mutation):
    root, windows, policy = inputs
    if mutation == "field": policy["bindings"]["m"]["field"] = "guess"
    if mutation == "target": policy["bindings"]["m"]["target_stream_id"] = "rgb"
    if mutation == "tolerance": policy["bindings"]["m"]["alignment"]["tolerance_ns"] = -1
    if mutation == "trajectory": windows[0]["trajectory_index"] = 1
    if mutation == "expression": policy["rules"][0]["expression"] = {"eval":"True"}
    if mutation == "duplicate": windows.append(copy.deepcopy(windows[0]))
    with pytest.raises(ValueError): select(root, windows, policy)


def test_invalid_nearest_row_not_skipped(inputs):
    root, windows, policy = inputs
    pq.write_table(pa.table({"timestamp_ns":[9,19,31],"motion_outlier":["true",None,"false"]}), root / "data/labels.parquet")
    with pytest.raises(ValueError, match="invalid label"): select(root, windows, policy)


def test_cli_exclusive_output(inputs, tmp_path):
    root, windows, policy = inputs
    write_json(tmp_path / "windows.json", windows)
    write_json(tmp_path / "policy.json", policy)
    args = ["--dataset",str(root),"--windows",str(tmp_path / "windows.json"),"--policy",str(tmp_path / "policy.json"),"--output",str(tmp_path / "selection.json")]
    main(args)
    report = json.loads((tmp_path / "selection.json").read_text())
    assert report["input_sha256"]["policy"]
    with pytest.raises(SystemExit): main(args)
    args[-1] = str(root / "selection.json")
    with pytest.raises(SystemExit): main(args)


def test_nearest_tie_uses_earlier_even_if_unknown():
    from wmdata_selection.policy import align
    rows = [{"timestamp_ns":10,"label":"unknown"},{"timestamp_ns":20,"label":"true"}]
    assert align(rows, "label", 15, {"method":"nearest","tolerance_ns":5}) == "unknown"
    assert align(rows, "label", 15, {"method":"nearest","tolerance_ns":4}) == "unknown"


def test_existing_central_motion_blur_without_local_registry(inputs):
    root, windows, policy = inputs
    path = root / "meta/streams.parquet"
    rows = pq.read_table(path).to_pylist()
    q = next(s for s in rows if s["stream_id"] == "quality")
    q.update(schema_id="quality/motion_blur@v2",modality="quality",camera_frame_id="camera",pixel_domain_id="raw")
    pq.write_table(pa.Table.from_pylist(rows), path)
    path = root / "meta/provenance.parquet"
    rows = pq.read_table(path).to_pylist()
    next(p for p in rows if p["provenance_id"] == "derived")["source_refs"][0]["object_id"] = "rgb"
    pq.write_table(pa.Table.from_pylist(rows), path)
    pq.write_table(pa.table({"timestamp_ns":[10,20,30],"motion_blur":["true","unknown","false"]}), root / "data/labels.parquet")
    path = root / "meta/files.parquet"
    files = pq.read_table(path).to_pylist()
    next(f for f in files if f["file_id"] == "labels")["content_type"] = "quality/motion_blur"
    pq.write_table(pa.Table.from_pylist(files), path)
    binding = policy["bindings"]["m"]
    binding.update(field="motion_blur",target_stream_id="rgb",alignment={"method":"exact"})
    (root / "extensions/registry.json").unlink()
    report = select(root, windows, policy)
    assert report["indices"]["exclude"] == ["a"]
    assert "quality/motion_blur@v2" in report["central_contract_sha256"]
    q["camera_frame_id"] = "wrong"
    pq.write_table(pa.Table.from_pylist([q if s["stream_id"] == "quality" else s for s in pq.read_table(root / "meta/streams.parquet").to_pylist()]), root / "meta/streams.parquet")
    with pytest.raises(ValueError, match="camera/pixel"): select(root, windows, policy)


def change_rows(root, table, fn):
    path = root / "meta" / f"{table}.parquet"
    rows = pq.read_table(path).to_pylist()
    fn(rows)
    pq.write_table(pa.Table.from_pylist(rows), path)


@pytest.mark.parametrize("fault", ["shifted", "missing", "timestamp_type", "label_type", "extra_column", "content_type", "format", "origin", "provenance", "negative", "version", "metadata_path"])
def test_fail_closed_contract_faults(inputs, fault):
    root, windows, policy = inputs
    label_path = root / "data/labels.parquet"
    if fault == "shifted":
        pq.write_table(pa.table({"timestamp_ns":[8,19,31],"motion_outlier":["true","unknown","false"]}), label_path)
    if fault == "missing":
        pq.write_table(pa.table({"timestamp_ns":[9,31],"motion_outlier":["true","false"]}), label_path)
        change_rows(root, "extents", lambda rows: next(r for r in rows if r["stream_id"] == "quality").update(logical_sample_count=2))
        change_rows(root, "streams", lambda rows: next(r for r in rows if r["stream_id"] == "quality").update(sample_count=2))
    if fault == "timestamp_type":
        pq.write_table(pa.table({"timestamp_ns":pa.array([9,19,31],type=pa.int32()),"motion_outlier":["true","unknown","false"]}), label_path)
    if fault == "label_type":
        pq.write_table(pa.table({"timestamp_ns":[9,19,31],"motion_outlier":[True,None,False]}), label_path)
    if fault == "extra_column":
        table = pq.read_table(label_path).append_column("score", pa.array([1.,2.,3.]))
        pq.write_table(table, label_path)
    if fault in ("content_type", "format"):
        key = "content_type" if fault == "content_type" else "format_version"
        change_rows(root,"files",lambda rows: next(r for r in rows if r["file_id"] == "labels").update({key:"wrong"}))
    if fault == "origin":
        change_rows(root,"streams",lambda rows: next(r for r in rows if r["stream_id"] == "quality").update(timestamp_origin="container"))
    if fault == "provenance":
        change_rows(root,"provenance",lambda rows: next(r for r in rows if r["provenance_id"] == "derived").update(code_version=None))
    if fault == "negative": windows[0]["start_ns"] = -1
    if fault in ("version","metadata_path"):
        data = json.loads((root / "dataset.json").read_text())
        data.update({"wmdata_version":"1.1"} if fault == "version" else {"metadata_path":"other"})
        write_json(root / "dataset.json",data)
    with pytest.raises(ValueError): select(root,windows,policy)


def test_source_assertions_and_engine_identity(inputs):
    root,windows,policy = inputs
    binding = policy["bindings"]["m"]
    binding.update(side="left",support_stream_ids=[])
    report = select(root,windows,policy)
    assert report["engine"]["version"] == "0.1.0"
    assert len(report["engine"]["source_sha256"]) == 64
    assert list(report["rule_counts"]["motion"]) == ["true","false","unknown"]
    binding["side"] = "right"
    with pytest.raises(ValueError,match="side assertion"): select(root,windows,policy)
    binding.update(side="left",support_stream_ids=["hand"])
    with pytest.raises(ValueError,match="support Stream assertion"): select(root,windows,policy)


def test_rgb_nearest_and_missing_rgb_label_are_rejected(inputs):
    # Convert the minimal fixture to an RGB-bound local check.
    root,windows,policy = inputs
    contract_path = root / "extensions/schemas/motion.json"
    contract = json.loads(contract_path.read_text())
    contract["target_schemas"] = ["rgb/frames@v1"]
    write_json(contract_path,contract)
    change_rows(root,"streams",lambda rows: next(r for r in rows if r["stream_id"] == "quality").update(camera_frame_id="camera",pixel_domain_id="raw"))
    change_rows(root,"provenance",lambda rows: next(r for r in rows if r["provenance_id"] == "derived")["source_refs"][0].update(object_id="rgb"))
    binding = policy["bindings"]["m"]
    binding["target_stream_id"] = "rgb"
    with pytest.raises(ValueError,match="nearest alignment"): select(root,windows,policy)
    binding["alignment"] = {"method":"exact"}
    with pytest.raises(ValueError,match="native target timestamps"): select(root,windows,policy)


def test_hand_pair_cannot_cross_sides(inputs):
    root,windows,policy = inputs
    def add_hand(rows):
        hand = next(s for s in rows if s["stream_id"] == "hand")
        rows.append({**hand,"stream_id":"other-hand","side":"right"})
    change_rows(root,"streams",add_hand)
    def add_ref(rows):
        refs = next(p for p in rows if p["provenance_id"] == "derived")["source_refs"]
        refs.append({**refs[0],"object_id":"other-hand"})
    change_rows(root,"provenance",add_ref)
    with pytest.raises(ValueError,match="support side mismatch"): select(root,windows,policy)


@pytest.mark.parametrize("schema_kind", ["local", "central"])
def test_native_quality_cannot_bypass_method_identity(inputs, schema_kind):
    root, windows, policy = inputs
    if schema_kind == "central":
        change_rows(root, "streams", lambda rows: next(r for r in rows if r["stream_id"] == "quality").update(
            schema_id="quality/motion_blur@v2", modality="quality", camera_frame_id="camera", pixel_domain_id="raw"))
        change_rows(root, "provenance", lambda rows: next(r for r in rows if r["provenance_id"] == "derived")["source_refs"][0].update(object_id="rgb"))
        change_rows(root, "files", lambda rows: next(r for r in rows if r["file_id"] == "labels").update(content_type="quality/motion_blur"))
        pq.write_table(pa.table({"timestamp_ns":[10,20,30], "motion_blur":["true","unknown","false"]}), root / "data/labels.parquet")
        policy["bindings"]["m"].update(field="motion_blur", target_stream_id="rgb", alignment={"method":"exact"})
    # First prove the fixture would otherwise be accepted.
    select(root, windows, policy)
    change_rows(root, "provenance", lambda rows: next(r for r in rows if r["provenance_id"] == "derived").update(
        origin="native", method_id=None, code_version=None, config_digest=None))
    with pytest.raises(ValueError, match="origin must be derived"):
        select(root, windows, policy)
