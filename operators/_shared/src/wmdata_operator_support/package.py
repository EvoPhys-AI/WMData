"""Preserve input Streams and publish explicitly bound local quality results."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import pyarrow as pa
import pyarrow.parquet as pq

from wmdata_standard import validate_dataset
from wmdata_standard.validator import DEFAULT_FFPROBE_TIMEOUT_SECONDS
from wmdata_standard.dataset_output import write_dataset_version
from wmdata_qc_review.common import PackageReader, safe_package_path

LABELS = ("true", "false", "unknown")
TABLES = ("trajectories", "streams", "provenance", "files", "extents")


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return "sha256:" + result.hexdigest()


def json_digest(value: Any) -> str:
    return "sha256:" + hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                                separators=(",", ":")).encode()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)  # Never modify a registry hard-linked to the input.


def write_diagnostics_compact(path: Path, value: Any) -> None:
    """Write every diagnostic value with the standard one-shot compact JSON encoder."""
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def timestamps(rows: list[dict], expected: int | None = None) -> list[int]:
    values = [row.get("timestamp_ns") for row in rows]
    if any(type(t) is not int or t < 0 for t in values):
        raise ValueError("timestamp_ns must contain nonnegative integer nanoseconds")
    if any(b <= a for a, b in zip(values, values[1:])):
        raise ValueError("sample timestamps must be strictly increasing in logical order")
    if expected is not None and len(values) != expected:
        raise ValueError("sample count disagrees with the registered Stream")
    return values


def rows_for(reader: PackageReader, stream: dict) -> list[dict]:
    if stream["schema_id"] == "rgb/frames@v1":
        rows = reader.rgb_metadata(stream["stream_id"]) if stream["sample_count"] else []
    else:
        extents = [e for e in reader.extents if e["stream_id"] == stream["stream_id"]]
        types = {reader.files_by_id[str(e["file_id"])]["content_type"] for e in extents}
        if not extents and stream["sample_count"] == 0:
            return []
        if len(types) != 1:
            raise ValueError("quality input requires one unambiguous payload content type")
        rows = reader.component(stream["stream_id"], types.pop()).to_pylist()
    timestamps(rows, stream["sample_count"])
    return rows


def disjoint(source: Path, output: Path, work: Path) -> tuple[Path, Path, Path, Path]:
    source, output, work = (p.expanduser().resolve() for p in (source, output, work))
    stage = output.with_name(output.name + ".incomplete")
    paths = [source, output, work, stage]
    for i, a in enumerate(paths):
        for b in paths[i + 1:]:
            if a == b or a.is_relative_to(b) or b.is_relative_to(a):
                raise ValueError("input, output, staging and work-dir must be disjoint")
    if output.exists() or stage.exists():
        raise ValueError("output/staging already exists; use a new output or pipeline resume")
    return source, output, work, stage


@dataclass
class Result:
    target: dict
    rows: list[dict]
    support_ids: list[str] = field(default_factory=list)
    external_refs: list[dict] = field(default_factory=list)


def _code_version(module: Path) -> str:
    from wmdata_qc_review import common
    from wmdata_qc_review import scan_wmdata
    paths = [*module.parent.rglob("*.py"), *module.parent.rglob("schema.json"),
             Path(__file__), Path(common.__file__), Path(scan_wmdata.__file__)]
    hasher = hashlib.sha256()
    for path in sorted(set(paths)):
        hasher.update(path.name.encode())
        hasher.update(path.read_bytes())
    return "sha256:" + hasher.hexdigest()


def _register(stage: Path, contract: dict) -> None:
    path = stage / "extensions/registry.json"
    value = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "registry_format": "wmdata_dataset_local_registry@v1", "schemas": []}
    found = [e for e in value["schemas"] if e["schema_id"] == contract["schema_id"]]
    if found:
        existing = stage / "extensions" / found[0]["contract_path"]
        if json.loads(existing.read_text(encoding="utf-8")) != contract:
            raise ValueError("immutable local schema contract conflicts with input")
        return
    relative = "schemas/evophys/" + contract["schema_id"].split("/")[-1] + ".json"
    write_json(stage / "extensions" / relative, contract)
    value["schemas"].append({"schema_id": contract["schema_id"], "modality": contract["modality"],
                             "contract_path": relative})
    write_json(path, value)


def validate_result(source: Path, output: Path, contract: dict, method_id: str, *,
                    ffprobe_timeout_seconds: float = DEFAULT_FFPROBE_TIMEOUT_SECONDS,
                    video_probe: Callable[[Path], dict[str, Any]] | None = None,
                    payload_proof: Callable[[Path, Path], None] | None = None,
                    reader_factory: Callable[[Path], PackageReader] | None = None,
                    numeric_payload_checker: Callable[[str, pa.Table], Any] | None = None) -> dict:
    """Validate Core, alignment and preservation; a proof must raise on unequal bytes.

    The caller owns any reader cache and must not reuse readers after mutation.
    """
    read = PackageReader if reader_factory is None else reader_factory
    base, candidate = read(source), read(output)
    probe_options = {"video_probe": video_probe} if video_probe is not None else {}
    if numeric_payload_checker is not None:
        probe_options["numeric_payload_checker"] = numeric_payload_checker
    core = validate_dataset(output, deep=True, ffprobe_timeout_seconds=ffprobe_timeout_seconds,
                            **probe_options)
    if not core.ok:
        raise ValueError("output Core conformance failed: " + "; ".join(core.errors[:10]))
    if (candidate.dataset != {**base.dataset, "dataset_version": candidate.dataset["dataset_version"]}
            or base.dataset["dataset_version"] == candidate.dataset["dataset_version"]):
        raise ValueError("output must preserve dataset_id and use a new dataset_version")
    registry = json.loads((output / "extensions/registry.json").read_text(encoding="utf-8"))
    entries = [e for e in registry["schemas"] if e["schema_id"] == contract["schema_id"]]
    if len(entries) != 1 or json.loads((output / "extensions" / entries[0]["contract_path"]).read_text(encoding="utf-8")) != contract:
        raise ValueError("published local quality contract differs from this operator")
    if base.trajectories != candidate.trajectories:
        raise ValueError("source Trajectories changed")
    for stream in base.streams:
        if candidate.streams_by_id.get(stream["stream_id"]) != stream:
            raise ValueError("source Stream changed or disappeared")
    old_namespace = f"wmdata:{base.dataset['dataset_id']}:{base.dataset['dataset_version']}"
    namespace = f"wmdata:{candidate.dataset['dataset_id']}:{candidate.dataset['dataset_version']}"
    new_prov = {p["provenance_id"]: p for p in candidate.provenance}
    for original in base.provenance:
        expected = dict(original)
        expected["source_refs"] = [{**ref, "namespace": namespace}
                                  if ref["kind"] == "wmdata_stream" and ref["namespace"] == old_namespace
                                  else ref for ref in original["source_refs"]]
        actual = new_prov.get(original["provenance_id"], {})
        if any(actual.get(k) != v for k, v in expected.items()) or any(v is not None for k, v in actual.items() if k not in expected):
            raise ValueError("source provenance changed beyond namespace relocation")
    for original in base.files:
        current = candidate.files_by_id.get(str(original["file_id"]))
        if current is None or any(current.get(k) != v for k, v in original.items() if k != "relative_path"):
            raise ValueError("source File metadata changed")
        original_path = safe_package_path(source, original["relative_path"])
        current_path = safe_package_path(output, current["relative_path"])
        if payload_proof is not None:
            payload_proof(original_path, current_path)
        elif digest(original_path) != digest(current_path):
            raise ValueError("source payload changed")
    for extent in base.extents:
        if extent not in candidate.extents:
            raise ValueError("source Extent changed")
    # Existing local contracts/auxiliary objects must also remain byte-identical.
    for path in (source / "extensions").rglob("*"):
        if path.is_file() and path.name != "registry.json":
            counterpart = output / path.relative_to(source)
            if not counterpart.is_file():
                raise ValueError("source extension object changed")
            if payload_proof is not None:
                payload_proof(path, counterpart)
            elif digest(path) != digest(counterpart):
                raise ValueError("source extension object changed")
    if (source / "extensions/registry.json").exists():
        old_entries = json.loads((source / "extensions/registry.json").read_text(encoding="utf-8"))["schemas"]
        new_entries = json.loads((output / "extensions/registry.json").read_text(encoding="utf-8"))["schemas"]
        if any(e not in new_entries for e in old_entries):
            raise ValueError("source local registry entry changed")
    fields = contract["label_fields"]
    stats = {name: Counter() for name in fields}
    seen = set()
    results = [s for s in candidate.streams if s["stream_id"] not in base.streams_by_id
               and s["schema_id"] == contract["schema_id"]]
    for stream in results:
        provenance = new_prov[stream["provenance_id"]]
        if provenance.get("method_id") != method_id or provenance.get("origin") != "derived":
            raise ValueError("quality method/origin mismatch")
        if not provenance.get("code_version") or not provenance.get("config_digest"):
            raise ValueError("missing quality code/config provenance")
        refs = provenance["source_refs"]
        if not refs or refs[0]["kind"] != "wmdata_stream" or refs[0]["namespace"] != namespace:
            raise ValueError("quality must explicitly reference its input target first")
        target = base.streams_by_id.get(refs[0]["object_id"])
        if target is None or target["schema_id"] not in contract["target_schemas"]:
            raise ValueError("quality target is missing or unsupported")
        if target["stream_id"] in seen:
            raise ValueError("multiple new quality results for one target")
        seen.add(target["stream_id"])
        if stream.get("side") is not None:
            raise ValueError("quality side must be null; Hand side is bound through the target reference")
        for key in ("trajectory_index", "camera_frame_id", "pixel_domain_id", "sample_count", "timestamp_origin"):
            if stream.get(key) != target.get(key):
                raise ValueError("quality binding does not match target: " + key)
        rows = rows_for(candidate, stream)
        for extent in candidate.extents:
            if extent["stream_id"] != stream["stream_id"]:
                continue
            file_row = candidate.files_by_id[str(extent["file_id"])]
            if file_row["content_type"] != contract["storage"]["content_type"]:
                raise ValueError("quality payload content_type differs from local contract")
            schema = pq.ParquetFile(safe_package_path(output, file_row["relative_path"])).schema_arrow
            if schema.names != ["timestamp_ns", *fields] or schema.field("timestamp_ns").type != pa.int64() or any(schema.field(f).type != pa.string() for f in fields):
                raise ValueError("quality payload columns/dtypes differ from local contract")
        target_rows = rows_for(base, target)
        if timestamps(rows) != timestamps(target_rows):
            raise ValueError("quality timestamps must exactly match target logical order")
        for row in rows:
            if set(row) != {"timestamp_ns", *fields}:
                raise ValueError("quality payload columns do not match local contract")
            for name in fields:
                if row[name] not in LABELS:
                    raise ValueError("quality labels must be true/false/unknown")
                stats[name][row[name]] += 1
    if not results:
        raise ValueError("no new quality Streams found")
    return {"core_conformance": "pass", "source_preservation": "pass", "alignment": "pass",
            "streams": len(results), "labels": {k: dict(v) for k, v in stats.items()},
            "core_warnings": core.warnings, "ffprobe_timeout_seconds": ffprobe_timeout_seconds}


def publish(source: Path, output: Path, version: str, work: Path, config: dict,
            contract: dict, method_id: str, module: Path,
            evaluate: Callable[[PackageReader, dict], tuple[list[Result], list[dict]]], *,
            ffprobe_timeout_seconds: float = DEFAULT_FFPROBE_TIMEOUT_SECONDS,
            input_video_probe: Callable[[Path], dict[str, Any]] | None = None,
            output_video_probe: Callable[[Path], dict[str, Any]] | None = None,
            precommit_validate: Callable[[Path, Path, dict], None] | None = None,
            payload_proof: Callable[[Path, Path], None] | None = None,
            reader_factory: Callable[[Path], PackageReader] | None = None,
            code_version: str | None = None,
            diagnostics_writer: Callable[[Path, Any], None] | None = None,
            numeric_payload_checker: Callable[[str, pa.Table], Any] | None = None) -> dict:
    if code_version is not None and (not isinstance(code_version, str) or not code_version.strip()):
        raise ValueError("code_version must be a nonempty string")
    source, output, work, stage = disjoint(source, output, work)
    read = PackageReader if reader_factory is None else reader_factory
    reader = read(source)
    if not isinstance(version, str) or not version.strip() or version == reader.dataset["dataset_version"]:
        raise ValueError("a new nonempty dataset-version is required")
    # Retained videos still require deep Core validation.
    input_probe_options = {"video_probe": input_video_probe} if input_video_probe is not None else {}
    if numeric_payload_checker is not None:
        input_probe_options["numeric_payload_checker"] = numeric_payload_checker
    preflight = validate_dataset(source, deep=True, ffprobe_timeout_seconds=ffprobe_timeout_seconds,
                                 **input_probe_options)
    if not preflight.ok:
        raise ValueError("input Core conformance failed; repair upstream before publication: "
                         + "; ".join(preflight.errors[:10]))
    results, diagnostics = evaluate(reader, config)
    if not results:
        raise ValueError("no supported target Streams; input hand is optional, but this operator requires it")
    version_digest = _code_version(module) if code_version is None else code_version
    configuration_digest = json_digest(config)
    namespace = f"wmdata:{reader.dataset['dataset_id']}:{reader.dataset['dataset_version']}"
    stage.mkdir(parents=True)
    additions = {name: [] for name in ("streams", "provenance", "files", "extents")}
    int_ids = bool(reader.files) and all(type(f["file_id"]) is int for f in reader.files)
    next_id = max((f["file_id"] for f in reader.files), default=0) + 1 if int_ids else 0
    schema = pa.schema([("timestamp_ns", pa.int64()), *[(name, pa.string()) for name in contract["label_fields"]]])
    for ordinal, result in enumerate(results):
        token = hashlib.sha256((method_id + result.target["stream_id"] + version).encode()).hexdigest()[:24]
        stream_id, provenance_id = "quality-" + token, "quality-prov-" + token
        file_id = next_id + ordinal if int_ids else "quality-file-" + token
        target = result.target
        path = "data/quality/" + contract["schema_id"].split("/")[-1].split("@")[0] + "/" + token + ".parquet"
        additions["streams"].append({**target, "side": None, "stream_id": stream_id, "modality": contract["modality"],
                                     "schema_id": contract["schema_id"], "provenance_id": provenance_id})
        refs = [{"kind": "wmdata_stream", "namespace": namespace, "object_id": sid, "checksum": None}
                for sid in dict.fromkeys([target["stream_id"], *result.support_ids])]
        additions["provenance"].append({"provenance_id": provenance_id, "origin": "derived", "method_id": method_id,
                                        "code_version": version_digest, "config_digest": configuration_digest,
                                        "source_refs": [*refs, *result.external_refs]})
        if result.rows:
            destination = stage / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist(result.rows, schema=schema), destination,
                           row_group_size=len(result.rows))
            additions["files"].append({"file_id": file_id, "relative_path": path, "storage_type": "parquet",
                                       "content_type": contract["storage"]["content_type"], "format_version": "parquet_aligned_v1",
                                       "byte_size": destination.stat().st_size, "checksum": digest(destination)})
            additions["extents"].append({"stream_id": stream_id, "file_id": file_id, "logical_sample_start": 0,
                                         "logical_sample_count": len(result.rows), "row_group_id": 0, "row_offset_in_group": None,
                                         "video_timestamp_ns": None, "video_frame_pts": None})
    write_dataset_version(source, stage, version, **additions)
    _register(stage, contract)
    validation_options = {"video_probe": output_video_probe} if output_video_probe is not None else {}
    if payload_proof is not None:
        validation_options["payload_proof"] = payload_proof
    if reader_factory is not None:
        validation_options["reader_factory"] = reader_factory
    if numeric_payload_checker is not None:
        validation_options["numeric_payload_checker"] = numeric_payload_checker
    report = validate_result(source, stage, contract, method_id,
                             ffprobe_timeout_seconds=ffprobe_timeout_seconds,
                             **validation_options)
    if precommit_validate is not None:
        precommit_validate(source, stage, config)
    write_diagnostics = write_json if diagnostics_writer is None else diagnostics_writer
    write_diagnostics(work / "diagnostics.json", diagnostics)
    receipt = {"method_id": method_id, "code_version": version_digest, "config_digest": configuration_digest,
               "dataset_version": version, "source": str(source), "output": str(output), "validation": report}
    write_json(work / "operator_receipt.json", receipt)
    stage.rename(output)
    return receipt


def run_cli(produce: Callable, argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=produce.__doc__)
    for name in ("input", "output", "work-dir", "config"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--dataset-version", required=True)
    args = parser.parse_args(argv)
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("config must be an object")
        result = produce(args.input, args.output, args.dataset_version, args.work_dir, config)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, "error: " + str(exc) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def validate_cli(contract: dict, method_id: str) -> int:
    parser = argparse.ArgumentParser(description="Validate quality output against its preserved input")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffprobe-timeout-seconds", type=float,
                        default=DEFAULT_FFPROBE_TIMEOUT_SECONDS)
    args = parser.parse_args()
    try:
        report = validate_result(args.input.resolve(), args.output.resolve(), contract, method_id,
                                 ffprobe_timeout_seconds=args.ffprobe_timeout_seconds)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, "error: " + str(exc) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0
