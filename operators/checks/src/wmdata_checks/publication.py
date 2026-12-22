"""Publish and independently revalidate a batch of single-label quality Streams."""
from __future__ import annotations

from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from wmdata_standard import validate_dataset
from wmdata_standard.dataset_output import write_dataset_version
from wmdata_qc_review.common import PackageReader, safe_package_path
from wmdata_operator_support.package import (
    _register, digest, disjoint, json_digest, rows_for, timestamps, write_json,
)

from .catalog import CHECKS
from .runtime import evaluate, parameters
from .execution import preflight, validate_record

LABELS = ("true", "false", "unknown")
TABLES = ("trajectories", "streams", "provenance", "files", "extents")


def code_identity(backend="cpu", operators=None):
    """Hash actual installed code/resources, not checkout paths or pyc files."""
    packages = ("wmdata_checks", "wmdata_standard", "wmdata_operator_support", "wmdata_qc_review")
    h = hashlib.sha256()
    for name in packages:
        module = importlib.import_module(name)
        root = Path(module.__file__).parent
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix in (".py", ".json", ".cu"):
                h.update((name + "/" + path.relative_to(root).as_posix() + "\0").encode())
                h.update(path.read_bytes())
    return "sha256:" + h.hexdigest()


def source_snapshot(reader):
    """Freeze registered input bytes as well as configuration and metadata."""
    paths = {"dataset.json", *(f"meta/{name}.parquet" for name in TABLES)}
    paths.update(row["relative_path"] for row in reader.files)
    paths.update(p.relative_to(reader.root).as_posix() for p in (reader.root / "extensions").rglob("*") if p.is_file())
    return {name: digest(safe_package_path(reader.root, name)) for name in sorted(paths)}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _core(root, timeout):
    report = validate_dataset(root, deep=True, ffprobe_timeout_seconds=timeout)
    _require(report.ok, "Core validation failed: " + "; ".join(report.errors[:8]))
    return report


def _binding(result):
    return {"target_stream_id": result.target["stream_id"], "instance_id": result.instance_id,
            "support_stream_ids": list(dict.fromkeys(x for x in result.support_ids if x != result.target["stream_id"]))}


def _instance_config(result, plan):
    spec = CHECKS[result.operator_id]
    return {"operator_id": result.operator_id, "backend": plan["backend"],
            "parameters": plan[spec.domain], "binding": _binding(result), "features": list(spec.features)}


def _result_key(result):
    return json.dumps({"operator_id": result.operator_id, **_binding(result)}, sort_keys=True, separators=(",", ":"))


def _check_results(reader, results, plan):
    seen = set()
    selected = set(plan["operators"])
    for result in results:
        _require(result.operator_id in selected, "evaluator returned an unrequested operator")
        spec = CHECKS[result.operator_id]
        target = reader.streams_by_id.get(result.target["stream_id"])
        _require(target == result.target, "result target is not an actual unmodified source Stream")
        _require(target["schema_id"] in spec.contract()["target_schemas"], "unsupported result target schema")
        _require(isinstance(result.instance_id, str), "instance_id must be a string")
        for sid in result.support_ids:
            support = reader.streams_by_id.get(sid)
            _require(support is not None and support["trajectory_index"] == target["trajectory_index"], "support must exist in the same source trajectory")
        key = _result_key(result)
        _require(key not in seen, "duplicate logical result instance")
        seen.add(key)
        _require(timestamps(result.rows, target["sample_count"]) == timestamps(rows_for(reader, target)), "result must retain exact target timestamps")
        _require(all(set(row) == {"timestamp_ns", spec.field} and row[spec.field] in LABELS for row in result.rows), "result must have one true/false/unknown label")
    _require({r.operator_id for r in results} == selected, "one or more requested operators have no supported target Streams")


def _preserved(base, candidate, snapshot):
    _require(candidate.dataset == {**base.dataset, "dataset_version": candidate.dataset["dataset_version"]}
             and candidate.dataset["dataset_version"] != base.dataset["dataset_version"], "Dataset identity changed beyond its version")
    _require(base.trajectories == candidate.trajectories, "source trajectories changed")
    for stream in base.streams:
        _require(candidate.streams_by_id.get(stream["stream_id"]) == stream, "source Stream changed")
    old_namespace = f"wmdata:{base.dataset['dataset_id']}:{base.dataset['dataset_version']}"
    new_namespace = f"wmdata:{candidate.dataset['dataset_id']}:{candidate.dataset['dataset_version']}"
    provenance = {p["provenance_id"]: p for p in candidate.provenance}
    for original in base.provenance:
        refs = [{**r, "namespace": new_namespace} if r["kind"] == "wmdata_stream" and r["namespace"] == old_namespace else r
                for r in original["source_refs"]]
        _require(provenance.get(original["provenance_id"]) == {**original, "source_refs": refs}, "source provenance changed")
    for original in base.files:
        current = candidate.files_by_id.get(str(original["file_id"]))
        _require(current is not None and {k: v for k, v in current.items() if k != "relative_path"}
                 == {k: v for k, v in original.items() if k != "relative_path"}, "source File metadata changed")
        _require(digest(safe_package_path(candidate.root, current["relative_path"])) == snapshot[original["relative_path"]], "source payload changed")
    for extent in base.extents:
        _require(extent in candidate.extents, "source Extent changed")
    for name, checksum in snapshot.items():
        if name.startswith("extensions/") and name != "extensions/registry.json":
            _require(digest(safe_package_path(candidate.root, name)) == checksum, "source extension object changed")
    registry = base.root / "extensions/registry.json"
    if registry.exists():
        old = json.loads(registry.read_text())["schemas"]
        new = json.loads((candidate.root / "extensions/registry.json").read_text())["schemas"]
        _require(all(entry in new for entry in old), "source registry entries changed")


def _load_batch(base, candidate):
    batches = [p for p in (candidate.root / "extensions/checks/batches").glob("*.json")
               if not (base.root / p.relative_to(candidate.root)).exists()]
    _require(len(batches) == 1, "expected exactly one new check batch manifest")
    batch = json.loads(batches[0].read_text())
    _require(batch.get("format") == "wmdata_check_batch@v1", "unknown check batch format")
    return batch


def validate(source, output, *, recompute=True):
    """Validate preserved bytes and the complete independently recomputed result set."""
    base, candidate = PackageReader(Path(source)), PackageReader(Path(output))
    batch = _load_batch(base, candidate)
    plan = parameters(batch["config"])
    _require(batch["config"] == plan, "noncanonical stored pipeline configuration")
    _require(batch["source_dataset"] == base.dataset, "batch source Dataset differs")
    snapshot = source_snapshot(base)
    _require(snapshot == batch["source_snapshot"], "input bytes changed since batch computation")
    execution = preflight(base, plan)
    validate_record(batch["execution"], plan)
    _require(batch["code_version"] == code_identity(plan["backend"], plan["operators"]), "validation requires the exact recorded code/resources")
    _core(base.root, plan["ffprobe_timeout_seconds"])
    report = _core(candidate.root, plan["ffprobe_timeout_seconds"])
    _preserved(base, candidate, snapshot)
    if not recompute:
        raise ValueError("atomic semantic validation requires recomputation")
    expected, _, references = evaluate(base, plan)
    _check_results(base, expected, plan)
    _require(references == batch["references"], "reserved batch references must be empty")
    entries = batch["results"]
    expected_by_key = {_result_key(r): r for r in expected}
    _require(len(entries) == len(expected_by_key) and {x["result_key"] for x in entries} == set(expected_by_key), "published result set differs from requested results")
    new_streams = {s["stream_id"]: s for s in candidate.streams if s["stream_id"] not in base.streams_by_id}
    _require(set(new_streams) == {x["stream_id"] for x in entries} and len(entries) == len(new_streams), "missing, duplicate or extra result Streams")
    source_prov_ids = {p["provenance_id"] for p in base.provenance}
    source_file_ids = {str(f["file_id"]) for f in base.files}
    new_prov = {p["provenance_id"]: p for p in candidate.provenance if p["provenance_id"] not in source_prov_ids}
    _require(set(new_prov) == {new_streams[e["stream_id"]]["provenance_id"] for e in entries}, "extra or missing result provenance")
    referenced_files = set()
    counts = {}
    namespace = f"wmdata:{candidate.dataset['dataset_id']}:{candidate.dataset['dataset_version']}"
    local = json.loads((candidate.root / "extensions/registry.json").read_text()) if entries else {"schemas": []}
    for entry in entries:
        result = expected_by_key[entry["result_key"]]
        spec = CHECKS[result.operator_id]
        stream = new_streams[entry["stream_id"]]
        _require(set(entry) == {"operator_id", "stream_id", "schema_id", "label_field", "result_key", "binding"}
                 and entry["schema_id"] == spec.schema_id and entry["label_field"] == spec.field,
                 "batch schema or label field differs from its operator contract")
        _require(entry["operator_id"] == result.operator_id and entry["binding"] == _binding(result), "result instance binding changed")
        for key in ("trajectory_index", "camera_frame_id", "pixel_domain_id", "sample_count", "timestamp_origin"):
            _require(stream[key] == result.target[key], "result target metadata changed: " + key)
        _require(stream["schema_id"] == spec.schema_id and stream["modality"] == "evophys.quality" and stream["side"] is None, "result schema or side changed")
        contract_entries = [x for x in local["schemas"] if x["schema_id"] == spec.schema_id]
        _require(len(contract_entries) == 1, "result contract registration missing or duplicated")
        contract_path = safe_package_path(candidate.root, "extensions/" + contract_entries[0]["contract_path"])
        _require(json.loads(contract_path.read_text()) == spec.contract(), "result contract changed")
        config = _instance_config(result, plan)
        cfg_digest = json_digest(config)
        cfg_path = safe_package_path(candidate.root, "extensions/checks/configs/" + cfg_digest.split(":")[-1] + ".json")
        _require(json.loads(cfg_path.read_text()) == config, "instance configuration changed")
        refs = [{"kind": "wmdata_stream", "namespace": namespace, "object_id": sid, "checksum": None}
                for sid in [result.target["stream_id"], *_binding(result)["support_stream_ids"]]]
        prov = new_prov[stream["provenance_id"]]
        _require(prov["origin"] == "derived" and prov["method_id"] == spec.method_id
                 and prov["config_digest"] == cfg_digest and prov["code_version"] == batch["code_version"]
                 and prov["source_refs"] == refs, "result provenance differs from its bound computation")
        _require(rows_for(candidate, stream) == result.rows, "published labels differ from semantic recomputation")
        for extent in candidate.extents:
            if extent["stream_id"] != stream["stream_id"]:
                continue
            file = candidate.files_by_id[str(extent["file_id"])]
            referenced_files.add(str(file["file_id"]))
            _require(str(file["file_id"]) not in source_file_ids, "result unexpectedly aliases an original payload")
            _require(file["content_type"] == spec.contract()["storage"]["content_type"], "wrong result content type")
            schema = pq.ParquetFile(safe_package_path(candidate.root, file["relative_path"])).schema_arrow
            _require(schema.names == ["timestamp_ns", spec.field] and schema.field(0).type == pa.int64()
                     and schema.field(1).type == pa.string(), "result must contain int64 timestamp and one string label")
        counts[stream["stream_id"]] = dict(Counter(row[spec.field] for row in result.rows))
    _require(referenced_files == {str(f["file_id"]) for f in candidate.files} - source_file_ids, "extra or missing result files")
    _require(source_snapshot(PackageReader(base.root)) == snapshot, "input changed during validation")
    return {"status": "pass", "semantic_recomputed": True, "result_streams": len(entries),
            "referenced_streams": len(references), "label_counts": counts, "core_warnings": report.warnings,
            "recompute_execution": execution}


def produce(source, output, version, work, config):
    """Compute selected checks and publish one immutable Dataset version."""
    source, output, work, stage = disjoint(Path(source), Path(output), Path(work))
    _require(not work.exists() or not any(work.iterdir()), "work-dir must be new or empty")
    plan = parameters(config)
    reader = PackageReader(source)
    _require(isinstance(version, str) and version.strip() and version != reader.dataset["dataset_version"], "a new nonempty Dataset version is required")
    execution = preflight(reader, plan)
    _core(source, plan["ffprobe_timeout_seconds"])
    frozen = source_snapshot(reader)
    code = code_identity(plan["backend"], plan["operators"])
    results, diagnostics, references = evaluate(reader, plan)
    _check_results(reader, results, plan)
    _require(results, "no selected operator has a result")
    _require(source_snapshot(PackageReader(source)) == frozen and code_identity(plan["backend"], plan["operators"]) == code, "source or code changed during computation")
    namespace = f"wmdata:{reader.dataset['dataset_id']}:{reader.dataset['dataset_version']}"
    additions = {name: [] for name in ("streams", "provenance", "files", "extents")}
    integer_ids = bool(reader.files) and all(type(f["file_id"]) is int for f in reader.files)
    next_id = max((f["file_id"] for f in reader.files), default=0) + 1 if integer_ids else 0
    entries = []
    stage.mkdir(parents=True)
    for index, result in enumerate(results):
        spec = CHECKS[result.operator_id]
        instance = _instance_config(result, plan)
        config_digest = json_digest(instance)
        token = json_digest({"source": reader.dataset, "version": version, "config": config_digest, "code": code})[7:31]
        stream_id, provenance_id = "check-" + token, "check-prov-" + token
        file_id = next_id + index if integer_ids else "check-file-" + token
        additions["streams"].append({**result.target, "stream_id": stream_id, "side": None,
                                     "schema_id": spec.schema_id, "modality": "evophys.quality", "provenance_id": provenance_id})
        refs = [{"kind": "wmdata_stream", "namespace": namespace, "object_id": sid, "checksum": None}
                for sid in [result.target["stream_id"], *_binding(result)["support_stream_ids"]]]
        additions["provenance"].append({"provenance_id": provenance_id, "origin": "derived", "method_id": spec.method_id,
                                        "code_version": code, "config_digest": config_digest, "source_refs": refs})
        if result.rows:
            relative = f"data/quality/{result.operator_id}/{token}.parquet"
            path = stage / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            schema = pa.schema([("timestamp_ns", pa.int64()), (spec.field, pa.string())])
            pq.write_table(pa.Table.from_pylist(result.rows, schema=schema), path, row_group_size=len(result.rows))
            additions["files"].append({"file_id": file_id, "relative_path": relative, "storage_type": "parquet",
                "content_type": spec.contract()["storage"]["content_type"], "format_version": "parquet_aligned_v1",
                "byte_size": path.stat().st_size, "checksum": digest(path)})
            additions["extents"].append({"stream_id": stream_id, "file_id": file_id, "logical_sample_start": 0,
                "logical_sample_count": len(result.rows), "row_group_id": 0, "row_offset_in_group": None,
                "video_timestamp_ns": None, "video_frame_pts": None})
        entries.append({"operator_id": result.operator_id, "stream_id": stream_id, "schema_id": spec.schema_id,
                        "label_field": spec.field, "result_key": _result_key(result), "binding": _binding(result)})
    write_dataset_version(source, stage, version, **additions)
    for result in results:
        _register(stage, CHECKS[result.operator_id].contract())
        instance = _instance_config(result, plan)
        write_json(stage / "extensions/checks/configs" / (json_digest(instance).split(":")[-1] + ".json"), instance)
    batch = {"format": "wmdata_check_batch@v1", "source_dataset": reader.dataset,
             "source_snapshot": frozen, "config": plan, "code_version": code,
             "results": entries, "references": references, "execution": execution}
    batch_name = json_digest({"source": reader.dataset, "version": version, "config": plan, "code": code})[7:31] + ".json"
    write_json(stage / "extensions/checks/batches" / batch_name, batch)
    # Work evidence survives failed validation; the public output name appears only on success.
    write_json(work / "diagnostics.json", diagnostics)
    report = validate(source, stage)
    receipt = {"dataset_version": version, "source": str(source), "output": str(output),
               "code_version": code, "config_digest": json_digest(plan), "results": entries,
               "references": references, "validation": report, "execution": execution}
    write_json(work / "operator_receipt.json", receipt)
    stage.rename(output)
    return receipt
