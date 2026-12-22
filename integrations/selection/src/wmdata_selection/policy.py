"""Independent selection policies; never modify a Dataset or infer bindings."""
import bisect
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

LABELS = ("true", "false", "unknown")
ENGINE_VERSION = "0.1.0"


def engine_identity():
    h = hashlib.sha256()
    for path in sorted(Path(__file__).parent.rglob("*")):
        if path.is_file() and path.suffix in (".py", ".json"):
            h.update((path.relative_to(Path(__file__).parent).as_posix() + "\0").encode())
            h.update(path.read_bytes())
    return {"name": "wmdata-selection", "version": ENGINE_VERSION, "source_sha256": h.hexdigest()}


def integer(value, name):
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def keys(obj, required, optional=()):
    if not isinstance(obj, dict) or set(obj) - set(required) - set(optional) or set(required) - set(obj):
        raise ValueError(f"expected fields {required}, optional {optional}")


def unique(rows, key):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate {key}")
    return result


class Package:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        self.read_paths = {}
        self.dataset = self.json("dataset.json")
        if self.dataset.get("wmdata_version") != "1.0" or "metadata_path" in self.dataset:
            raise ValueError("selection supports WMData 1.0 with fixed meta/ paths only")
        for name, key in (("streams", "stream_id"), ("files", "file_id"),
                          ("provenance", "provenance_id"), ("trajectories", "trajectory_index")):
            setattr(self, name, unique(pq.read_table(self.path(f"meta/{name}.parquet")).to_pylist(), key))
        self.extents = pq.read_table(self.path("meta/extents.parquet")).to_pylist()
        self.registry = self.json("extensions/registry.json") if (self.root / "extensions/registry.json").exists() else {"schemas": []}
        self.central_contracts = {}
        if self.registry.get("schemas") and self.registry.get("registry_format") != "wmdata_dataset_local_registry@v1":
            raise ValueError("unsupported local registry format")
        self.contracts = unique(self.registry["schemas"], "schema_id")
        self.cache = {}

    def path(self, relative):
        relative = Path(relative)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe package path")
        path = (self.root / relative).resolve(strict=True)
        if not path.is_relative_to(self.root):
            raise ValueError("package path escapes root")
        if path not in self.read_paths:
            self.read_paths[path] = digest(path)
        return path

    def json(self, relative):
        return json.loads(self.path(relative).read_text())

    def observations(self, sid, *, timestamps_only=False):
        cache_key = (sid, timestamps_only)
        if cache_key in self.cache:
            return self.cache[cache_key]
        stream = self.streams[sid]
        extents = sorted((e for e in self.extents if e["stream_id"] == sid), key=lambda e: e["logical_sample_start"])
        rows = []
        for extent in extents:
            if extent["logical_sample_start"] != len(rows):
                raise ValueError("noncontiguous or overlapping extents")
            file = self.files[extent["file_id"]]
            if stream["schema_id"] == "rgb/frames@v1":
                if file["storage_type"] != "video" or file.get("content_type") != "rgb_video":
                    raise ValueError("RGB extent must reference video")
                # RGB times are canonical metadata, not inferred video PTS.
                values = [{"timestamp_ns": t} for t in extent["video_timestamp_ns"]]
            else:
                if file["storage_type"] != "parquet":
                    raise ValueError("quality labels require Parquet")
                source = pq.ParquetFile(self.path(file["relative_path"]))
                if source.schema_arrow.field("timestamp_ns").type != pa.int64():
                    raise ValueError("timestamp_ns must be int64")
                values = source.read_row_group(extent["row_group_id"], columns=["timestamp_ns"] if timestamps_only else None).to_pylist()
            if len(values) != extent["logical_sample_count"]:
                raise ValueError("extent sample count mismatch")
            rows.extend(values)
        if len(rows) != stream["sample_count"]:
            raise ValueError("stream sample count mismatch")
        times = [integer(r["timestamp_ns"], "timestamp_ns") for r in rows]
        if any(a >= b for a, b in zip(times, times[1:])):
            raise ValueError("timestamps must strictly increase")
        self.cache[cache_key] = rows
        return rows

    def binding(self, binding):
        keys(binding, ("stream_id", "field", "target_stream_id", "alignment"), ("support_stream_ids", "side"))
        stream = self.streams[binding["stream_id"]]
        target = self.streams[binding["target_stream_id"]]
        if stream["trajectory_index"] != target["trajectory_index"]:
            raise ValueError("quality and target trajectory mismatch")
        central = {"quality/motion_blur@v2": "motion_blur_v2.json", "quality/rgb_exception@v1": "rgb_exception_v1.json"}
        if stream["schema_id"] in central:
            path = Path(__file__).parent / "contracts" / central[stream["schema_id"]]
            contract = json.loads(path.read_text())
            self.central_contracts[stream["schema_id"]] = digest(path)
            contract["label_fields"] = [f["name"] for f in contract["fields"] if set(f.get("allowed_values", [])) == set(LABELS)]
            contract["target_schemas"] = ["rgb/frames@v1"]
        else:
            if stream["schema_id"] not in self.contracts:
                raise ValueError("unsupported quality schema: no registered local contract")
            entry = self.contracts[stream["schema_id"]]
            contract = self.json(Path("extensions") / entry["contract_path"])
            if entry["modality"] != stream["modality"]:
                raise ValueError("local registry modality mismatch")
        if (contract["schema_id"] != stream["schema_id"] or contract["modality"] != stream["modality"]
                or binding["field"] not in contract["label_fields"]):
            raise ValueError("quality contract/field mismatch")
        if target["schema_id"] not in contract["target_schemas"]:
            raise ValueError("unsupported quality target schema")
        provenance = self.provenance[stream["provenance_id"]]
        origin = provenance.get("origin")
        if origin != "derived":
            raise ValueError("quality provenance origin must be derived")
        required = ("method_id", "code_version", "config_digest")
        if any(not isinstance(provenance.get(k), str) or not provenance[k] for k in required):
            raise ValueError("incomplete quality provenance method/code/config identity")
        refs = provenance["source_refs"]
        namespace = f"wmdata:{self.dataset['dataset_id']}:{self.dataset['dataset_version']}"
        if not refs or any(refs[0].get(k) != v for k, v in
                           {"kind": "wmdata_stream", "namespace": namespace, "object_id": target["stream_id"]}.items()):
            raise ValueError("first provenance reference must be the explicit target")
        for ref in refs:
            if ref.get("kind") != "wmdata_stream":
                continue
            if ref.get("namespace") != namespace or ref.get("object_id") not in self.streams:
                raise ValueError("unresolved quality input reference")
            support = self.streams[ref["object_id"]]
            if support["trajectory_index"] != target["trajectory_index"]:
                raise ValueError("quality support trajectory mismatch")
            if target["modality"] == "hand" and support["modality"] == "hand" and support.get("side") != target.get("side"):
                raise ValueError("quality paired hand support side mismatch")
            if target["modality"] == "rgb" and support["modality"] in ("camera_pose", "camera_calibration"):
                if support.get("camera_frame_id") != target.get("camera_frame_id"):
                    raise ValueError("quality support camera mismatch")
                if support["modality"] == "camera_calibration" and support.get("pixel_domain_id") != target.get("pixel_domain_id"):
                    raise ValueError("quality support pixel domain mismatch")
        if target["modality"] == "rgb" and any(stream.get(k) != target.get(k) for k in ("camera_frame_id", "pixel_domain_id")):
            raise ValueError("quality target camera/pixel mismatch")
        actual_supports = [r["object_id"] for r in refs[1:] if r.get("kind") == "wmdata_stream"]
        if "support_stream_ids" in binding:
            assertions = binding["support_stream_ids"]
            if not isinstance(assertions, list) or any(not isinstance(s, str) for s in assertions) or len(set(assertions)) != len(assertions) or set(assertions) != set(actual_supports):
                raise ValueError("explicit support Stream assertion mismatch")
        if "side" in binding:
            side = binding["side"]
            if side not in ("left", "right"):
                raise ValueError("side assertion must be left or right")
            hands = [target] if target["modality"] == "hand" else [self.streams[s] for s in actual_supports if self.streams[s]["modality"] == "hand"]
            if not hands or any(hand.get("side") != side for hand in hands):
                raise ValueError("explicit hand side assertion mismatch")
        alignment = binding["alignment"]
        keys(alignment, ("method",), ("tolerance_ns",))
        if alignment["method"] == "exact":
            if "tolerance_ns" in alignment:
                raise ValueError("exact alignment does not accept tolerance")
        elif alignment["method"] == "nearest":
            if target["modality"] != "hand":
                raise ValueError("nearest alignment is only for native hand labels to RGB")
            if integer(alignment.get("tolerance_ns"), "tolerance_ns") < 0:
                raise ValueError("negative alignment tolerance")
        else:
            raise ValueError("alignment must be exact or nearest")
        storage = contract["storage"]
        expected_columns = {"timestamp_ns", *contract["label_fields"]}
        for extent in (e for e in self.extents if e["stream_id"] == stream["stream_id"]):
            file = self.files[extent["file_id"]]
            if any(file.get(k) != storage.get(k) for k in ("content_type", "storage_type", "format_version")):
                raise ValueError("quality File storage contract mismatch")
            schema = pq.ParquetFile(self.path(file["relative_path"])).schema_arrow
            if set(schema.names) != expected_columns or len(schema.names) != len(expected_columns):
                raise ValueError("quality payload column contract mismatch")
            if schema.field("timestamp_ns").type != pa.int64() or any(schema.field(f).type != pa.string() for f in contract["label_fields"]):
                raise ValueError("quality payload dtype contract mismatch")
        rows = self.observations(stream["stream_id"])
        native_rows = self.observations(target["stream_id"], timestamps_only=True)
        if (stream.get("timestamp_origin") is None or stream.get("timestamp_origin") != target.get("timestamp_origin") or
                stream["sample_count"] != target["sample_count"] or
                [r["timestamp_ns"] for r in rows] != [r["timestamp_ns"] for r in native_rows]):
            raise ValueError("quality must retain exact native target timestamps, origin and count")
        if any(row.get(field) not in LABELS for row in rows for field in contract["label_fields"]):
            raise ValueError("invalid label; malformed rows cannot be skipped")
        if target["modality"] == "hand" and target.get("side") not in ("left", "right"):
            raise ValueError("hand target must have explicit side")
        return stream, target, rows


def validate_expression(expr, aliases):
    if not isinstance(expr, dict) or len(expr) != 1:
        raise ValueError("expression needs one operator")
    op, value = next(iter(expr.items()))
    if op in ("all", "any"):
        if not isinstance(value, list) or not value:
            raise ValueError("all/any requires nonempty list")
        for child in value:
            validate_expression(child, aliases)
    elif op == "not":
        validate_expression(value, aliases)
    elif op == "equals":
        keys(value, ("binding", "value"))
        if value["binding"] not in aliases or value["value"] not in LABELS:
            raise ValueError("unknown binding or invalid equals value")
    else:
        raise ValueError("unsupported expression operator")


def evaluate(expr, labels):
    op, value = next(iter(expr.items()))
    if op == "equals":
        label = labels[value["binding"]]
        return None if label == "unknown" and value["value"] != "unknown" else label == value["value"]
    if op == "not":
        result = evaluate(value, labels)
        return None if result is None else not result
    values = [evaluate(e, labels) for e in value]
    if op == "all":
        return False if False in values else None if None in values else True
    return True if True in values else None if None in values else False


def align(rows, field, timestamp, spec, times=None):
    times = [r["timestamp_ns"] for r in rows] if times is None else times
    index = bisect.bisect_left(times, timestamp)
    if index < len(times) and times[index] == timestamp:
        return rows[index][field]
    if spec["method"] == "exact" or not times:
        return "unknown"
    candidates = [i for i in (index - 1, index) if 0 <= i < len(times)]
    chosen = min(candidates, key=lambda i: (abs(times[i] - timestamp), times[i]))
    return rows[chosen][field] if abs(times[chosen] - timestamp) <= spec["tolerance_ns"] else "unknown"


def aggregate(values, spec):
    if not values:
        return None
    if spec["method"] == "any":
        return True if True in values else None if None in values else False
    if spec["method"] == "all":
        return False if False in values else None if None in values else True
    lower = sum(v is True for v in values) / len(values)
    upper = sum(v is not False for v in values) / len(values)
    return True if lower >= spec["threshold"] else False if upper < spec["threshold"] else None


def union_duration(windows):
    groups = {}
    for w in windows:
        groups.setdefault((w["trajectory_index"], w["rgb_stream_id"]), []).append((w["start_ns"], w["end_ns"]))
    total = 0
    for ranges in groups.values():
        end = None
        for a, b in sorted(ranges):
            total += b - max(a, end if end is not None else a) if end is None or b > end else 0
            end = max(b, end if end is not None else b)
    return total


def select(dataset, windows, policy):
    """Return a separate immutable-input selection report (no file writes)."""
    keys(policy, ("bindings", "rules"), ("unknown",))
    if policy.get("unknown", "separate") not in ("separate", "keep", "exclude"):
        raise ValueError("invalid unknown policy")
    if not isinstance(policy["bindings"], dict) or not policy["bindings"] or not isinstance(policy["rules"], list) or not policy["rules"]:
        raise ValueError("nonempty bindings and rules required")
    if any(not isinstance(a, str) or not a for a in policy["bindings"]):
        raise ValueError("binding aliases must be nonempty strings")
    package = Package(dataset)
    bindings = {a: package.binding(b) for a, b in policy["bindings"].items()}
    binding_times = {a: [row["timestamp_ns"] for row in rows] for a, (_, _, rows) in bindings.items()}
    unique(policy["rules"], "id")
    for rule in policy["rules"]:
        keys(rule, ("id", "expression", "aggregation"))
        if not isinstance(rule["id"], str) or not rule["id"]:
            raise ValueError("rule ID must be a nonempty string")
        validate_expression(rule["expression"], bindings)
        aggregation = rule["aggregation"]
        keys(aggregation, ("method",), ("threshold",))
        if aggregation["method"] == "fraction":
            threshold = aggregation.get("threshold")
            if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
                raise ValueError("fraction threshold must be in [0,1]")
        elif aggregation["method"] not in ("any", "all") or "threshold" in aggregation:
            raise ValueError("invalid aggregation")
    if not isinstance(windows, list) or not windows:
        raise ValueError("windows must be a nonempty list")
    unique(windows, "id")
    results = []
    for w in windows:
        keys(w, ("id", "trajectory_index", "rgb_stream_id", "start_ns", "end_ns"))
        if not isinstance(w["id"], str) or not w["id"]:
            raise ValueError("window ID must be a nonempty string")
        integer(w["trajectory_index"], "trajectory_index")
        start, end = integer(w["start_ns"], "start_ns"), integer(w["end_ns"], "end_ns")
        rgb = package.streams[w["rgb_stream_id"]]
        if (start < 0 or end < 0 or start >= end or w["trajectory_index"] not in package.trajectories or
                rgb["trajectory_index"] != w["trajectory_index"] or rgb["schema_id"] != "rgb/frames@v1"):
            raise ValueError("invalid window RGB binding or range")
        for stream, target, _ in bindings.values():
            if stream["trajectory_index"] != w["trajectory_index"]:
                raise ValueError("binding cannot bridge trajectories; run separate policy per trajectory")
            if target["modality"] == "rgb" and target["stream_id"] != rgb["stream_id"]:
                raise ValueError("RGB target mismatch")
            if stream.get("camera_frame_id") is not None and stream["camera_frame_id"] != rgb.get("camera_frame_id"):
                raise ValueError("quality camera mismatch")
            if stream.get("pixel_domain_id") is not None and stream["pixel_domain_id"] != rgb.get("pixel_domain_id"):
                raise ValueError("quality pixel domain mismatch")
        frames = [r["timestamp_ns"] for r in package.observations(rgb["stream_id"]) if start <= r["timestamp_ns"] < end]
        labels = [{a: align(rows, policy["bindings"][a]["field"], t, policy["bindings"][a]["alignment"], binding_times[a])
                   for a, (_, _, rows) in bindings.items()} for t in frames]
        rule_results = {r["id"]: aggregate([evaluate(r["expression"], frame) for frame in labels], r["aggregation"]) for r in policy["rules"]}
        state = "exclude" if True in rule_results.values() else "unknown" if None in rule_results.values() else "keep"
        decision = policy.get("unknown", "separate") if state == "unknown" else state
        if decision == "separate":
            decision = "unknown"
        results.append({**w, "frame_count": len(frames), "predicate_decision": state, "decision": decision,
                        "rules": {k: "unknown" if v is None else str(v).lower() for k, v in rule_results.items()}})
    ids = {state: [r["id"] for r in results if r["decision"] == state] for state in ("keep", "exclude", "unknown")}
    counts = {r["id"]: {state: sum(w["rules"][r["id"]] == state for w in results) for state in LABELS} for r in policy["rules"]}
    overlap = [{"rules": [a["id"], b["id"]], "windows": sum(w["rules"][a["id"]] == w["rules"][b["id"]] == "true" for w in results)}
               for i, a in enumerate(policy["rules"]) for b in policy["rules"][i+1:]]
    if any(digest(path) != expected for path, expected in package.read_paths.items()):
        raise ValueError("Dataset inputs changed during selection")
    return {"format": "wmdata_selection@v1", "engine": engine_identity(), "dataset": package.dataset, "policy": policy,
            "source_sha256": {str(p.relative_to(package.root)): package.read_paths[p] for p in sorted(package.read_paths)},
            "central_contract_sha256": package.central_contracts,
            "resolved_bindings": {a: {"quality_stream": s, "target_stream": t,
                                       "quality_provenance": package.provenance[s["provenance_id"]],
                                       "target_provenance": package.provenance[t["provenance_id"]]}
                                  for a, (s, t, _) in bindings.items()},
            "indices": ids, "windows": results, "rule_counts": counts, "rule_overlap": overlap,
            "duration": {"unit": "ns", "basis": "requested half-open intervals, union per trajectory and RGB stream; views may overlap",
                         "window_sum_ns": sum(w["end_ns"] - w["start_ns"] for w in windows),
                         "union_per_rgb_ns": union_duration(windows)}}
