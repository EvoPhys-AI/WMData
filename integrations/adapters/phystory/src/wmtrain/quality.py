"""Preserve immutable quality evidence and validate explicit Policy bindings."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import json
import shutil

import numpy as np
import pyarrow as pa


LABEL_CODES = {"unknown": -1, "false": 0, "true": 1}
META_KEYS = {"trajectories": "trajectory_index", "streams": "stream_id",
             "files": "file_id", "provenance": "provenance_id"}


def _path(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Dataset member path must be relative")
    return root / relative


@lru_cache(maxsize=1)
def _central_contracts():
    from wmdata_standard.contracts import registered_schemas
    return registered_schemas()["schemas"]


def _contracts(package):
    if package.quality_contracts is None:
        contracts = dict(_central_contracts())
        path = package.quality_registry_path
        if path.is_file():
            registry = json.loads(path.read_text())
            if registry["registry_format"] != "wmdata_dataset_local_registry@v1":
                raise ValueError("Unsupported Dataset-local registry")
            for entry in registry["schemas"]:
                contract = json.loads(_path(package.root / "extensions", entry["contract_path"]).read_text())
                if contract["schema_id"] != entry["schema_id"] or contract["modality"] != entry["modality"]:
                    raise ValueError("Dataset-local registry contract identity differs")
                contracts[entry["schema_id"]] = contract
        package.quality_contracts = contracts
    return package.quality_contracts


def _metadata_rows(package, directory):
    if directory == package.meta_root:
        return {name: {row[key]: row for row in getattr(package, name)} for name, key in META_KEYS.items()}, package.extents
    from wmtrain.model.preprocess.wmdata_reader import read_metadata_table
    tables = {name: {row[key]: row for row in read_metadata_table(directory / (name + '.parquet')).to_pylist()}
              for name, key in META_KEYS.items()}
    return tables, read_metadata_table(directory / 'extents.parquet').to_pylist()


def _reference_version(package, namespace, stream_id):
    """Resolve an immutable historical reference only through verified append metadata."""
    current = package.dataset['dataset_version']
    current_namespace = f"wmdata:{package.dataset['dataset_id']}:{current}"
    if namespace == current_namespace:
        return
    prefix = f"wmdata:{package.dataset['dataset_id']}:"
    composed = ('adapter_format' in package.dataset
                and package.dataset['adapter_format'] == 'wmtrain_composed_package_v1')
    if (package.dataset['wmdata_version'] != '1.1' and not composed) or not namespace.startswith(prefix):
        raise ValueError('Quality reference has an unproven Dataset namespace')
    wanted = namespace[len(prefix):]
    if wanted in package.quality_lineage:
        package.quality_lineage[wanted]['tables']['streams'][stream_id]
        return
    branch_manifest = package.root / 'quality_branch_references.json'
    if branch_manifest.is_file():
        branches = json.loads(branch_manifest.read_text())
        if branches['format'] != 'wmtrain_composed_branch_references_v1':
            raise ValueError('Unsupported composed branch reference format')
        if namespace in branches['branches']:
            directory = _path(package.root, branches['branches'][namespace])
            tables, extents = _metadata_rows(package, directory)
            current_tables, current_extents = _metadata_rows(package, package.meta_root)
            for name in META_KEYS:
                if any(identity not in current_tables[name] or current_tables[name][identity] != row
                       for identity, row in tables[name].items()):
                    raise ValueError('Composed branch changed inherited ' + name)
            inherited = [row for row in current_extents if row['stream_id'] in tables['streams']]
            order = lambda row: (row['stream_id'], row['logical_sample_start'])
            if sorted(inherited, key=order) != sorted(extents, key=order):
                raise ValueError('Composed branch changed inherited Extents')
            dataset = json.loads((directory / 'dataset.json').read_text())
            if dataset['dataset_id'] != package.dataset['dataset_id'] or dataset['dataset_version'] != wanted:
                raise ValueError('Composed branch Dataset identity differs')
            tables['streams'][stream_id]
            package.quality_lineage[wanted] = {'directory': directory, 'dataset': dataset,
                                              'tables': tables, 'extents': extents}
            return
    if composed:
        raise ValueError('Quality reference has no verified composition branch')
    directory = package.meta_root
    child_tables, child_extents = _metadata_rows(package, directory)
    seen = {current}
    while current != wanted:
        descriptor = json.loads((directory / 'version.json').read_text())
        parent = descriptor['parent_version']
        if descriptor['change_type'] != 'append' or parent is None or parent in seen:
            raise ValueError('Quality reference has no verified append parent chain')
        if len(Path(parent).parts) != 1 or parent == '..':
            raise ValueError('Invalid parent metadata version')
        parent_directory = directory.parent / parent
        dataset = json.loads((parent_directory / 'dataset.json').read_text())
        if dataset['dataset_id'] != package.dataset['dataset_id'] or dataset['dataset_version'] != parent:
            raise ValueError('Parent metadata Dataset identity/version differs')
        tables, extents = _metadata_rows(package, parent_directory)
        for name in META_KEYS:
            if any(identity not in child_tables[name] or child_tables[name][identity] != row
                   for identity, row in tables[name].items()):
                raise ValueError('Append parent metadata changed inherited ' + name)
        inherited = [row for row in child_extents if row['stream_id'] in tables['streams']]
        order = lambda row: (row['stream_id'], row['logical_sample_start'])
        if sorted(inherited, key=order) != sorted(extents, key=order):
            raise ValueError('Append parent metadata changed inherited Extents')
        package.quality_lineage[parent] = {'directory': parent_directory, 'dataset': dataset,
                                          'tables': tables, 'extents': extents}
        seen.add(parent)
        current, directory, child_tables, child_extents = parent, parent_directory, tables, extents
    package.quality_lineage[wanted]['tables']['streams'][stream_id]


def _label_fields(contract):
    if "label_fields" in contract:
        return contract["label_fields"]
    return [field["name"] for field in contract["fields"]
            if "allowed_values" in field and set(field["allowed_values"]) == set(LABEL_CODES)]


def _quality_streams(package):
    contracts = _contracts(package)
    result = []
    for stream in package.streams:
        schema = stream["schema_id"]
        if schema in contracts and _label_fields(contracts[schema]):
            result.append(stream)
        elif stream["modality"] == "quality" or stream["modality"].endswith(".quality"):
            raise ValueError("Quality Stream has no label contract: " + schema)
    return result


def _native_timestamps(package, stream):
    sidecar = package.quality_sidecar
    if sidecar is not None and stream["stream_id"] in sidecar["native_target_timestamps"]:
        path = _path(package.root, sidecar["native_target_timestamps"][stream["stream_id"]])
        times = np.load(path, allow_pickle=False)
        if times.dtype != np.dtype("int64") or len(times) != stream["sample_count"]:
            raise ValueError("Saved native target timestamp contract differs")
        return times
    return package.stream_timestamps(stream)


def snapshot_quality(package, destination, *, copy_workers=4):
    """Save all quality payloads once; no inherited RGB or hand payload copy."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    requests = []
    copied = set()

    def copy(path, relative):
        relative = Path(relative)
        if relative in copied:
            return
        requests.append((path, relative))
        copied.add(relative)

    copy(package.root / "dataset.json", "dataset.json")
    branch_manifest = package.root / 'quality_branch_references.json'
    if branch_manifest.is_file():
        copy(branch_manifest, 'quality_branch_references.json')
    for name in ("trajectories", "streams", "files", "extents", "provenance"):
        path = package.meta_root / (name + ".parquet")
        copy(path, path.relative_to(package.root))
    for name in ('dataset.json', 'registry.json', 'version.json'):
        path = package.meta_root / name
        if path.is_file():
            copy(path, path.relative_to(package.root))
    extensions = package.root / "extensions"
    if extensions.is_dir():
        for path in sorted(extensions.rglob("*")):
            if path.is_file():
                copy(path, path.relative_to(package.root))
    streams = _quality_streams(package)
    file_ids = {extent["file_id"] for stream in streams
                for extent in package.extents_by_stream[stream["stream_id"]]}
    for file_id in sorted(file_ids, key=str):
        file = package.files_by_id[file_id]
        if file["storage_type"] != "parquet":
            raise ValueError("Quality payloads must be Parquet")
        copy(_path(package.root, file["relative_path"]), file["relative_path"])
    target_ids = []
    for stream in streams:
        provenance = package.provenance_by_id[stream["provenance_id"]]
        refs = provenance["source_refs"]
        if not refs or refs[0]["kind"] != "wmdata_stream":
            raise ValueError("Quality has no native target reference")
        for ref in refs:
            if ref['kind'] == 'wmdata_stream':
                _reference_version(package, ref['namespace'], ref['object_id'])
        target_ids.append(refs[0]["object_id"])
    for version in package.quality_lineage.values():
        directory = version['directory']
        for name in (*[table + '.parquet' for table in (*META_KEYS, 'extents')],
                     'dataset.json', 'registry.json', 'version.json'):
            path = directory / name
            if path.is_file():
                copy(path, path.relative_to(package.root))

    def copy_member(request):
        source, relative = request
        target = _path(destination, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        return {"path": relative.as_posix(), "size": target.stat().st_size}

    if copy_workers == 1:
        members = [copy_member(request) for request in requests]
    else:
        with ThreadPoolExecutor(max_workers=copy_workers) as pool:
            members = list(pool.map(copy_member, requests))
    timestamps = {}
    for index, sid in enumerate(sorted(set(target_ids))):
        stream = package.streams_by_id[sid]
        relative = Path("native_timestamps") / f"target_{index:04d}.npy"
        path = destination / relative
        path.parent.mkdir(exist_ok=True)
        np.save(path, _native_timestamps(package, stream), allow_pickle=False)
        timestamps[sid] = relative.as_posix()
        members.append({"path": relative.as_posix(), "size": path.stat().st_size})
    manifest = {"format": "wmtrain_quality_snapshot_v1", "source_root": str(package.root),
        "source_dataset": package.dataset, "independent_wmdata_package": False,
        "quality_stream_ids": [stream["stream_id"] for stream in streams],
        "native_target_timestamps": timestamps, "members": members,
        "verified_reference_versions": list(package.quality_lineage),
        "label_fields": {stream["stream_id"]: _label_fields(_contracts(package)[stream["schema_id"]])
                         for stream in streams},
        "scope": "All original quality payload bytes, contracts, provenance and native timestamps; source RGB/hand payloads are not copied."}
    with (destination / "quality_manifest.json").open("x") as output:
        json.dump(manifest, output, indent=2)
        output.write("\n")
    return manifest


def read_bindings(package, bindings, trajectory_index, rgb_stream_id):
    """Read each native label once, never guess source/side/camera or align here."""
    rgb = package.streams_by_id[rgb_stream_id]
    if rgb["schema_id"] != "rgb/frames@v1" or rgb["trajectory_index"] != trajectory_index:
        raise ValueError("Policy RGB/trajectory scope differs")
    contracts = _contracts(package)
    result = {}
    for alias, binding in bindings.items():
        stream = package.streams_by_id[binding["stream_id"]]
        target = package.streams_by_id[binding["target_stream_id"]]
        if stream["trajectory_index"] != trajectory_index or target["trajectory_index"] != trajectory_index:
            raise ValueError("Quality binding crosses trajectories")
        contract = contracts[stream["schema_id"]]
        fields = _label_fields(contract)
        if binding["field"] not in fields or contract["modality"] != stream["modality"]:
            raise ValueError("Quality contract/label field differs")
        if stream["schema_id"] in ("quality/motion_blur@v2", "quality/rgb_exception@v1"):
            targets = ["rgb/frames@v1"]
        else:
            targets = contract["target_schemas"]
        if target["schema_id"] not in targets:
            raise ValueError("Unsupported quality target schema")
        provenance = package.provenance_by_id[stream["provenance_id"]]
        if provenance["origin"] != "derived" or any(not provenance[name] for name in ("method_id", "code_version", "config_digest")):
            raise ValueError("Quality requires explicit derived method/code/config identity")
        refs = provenance["source_refs"]
        if not refs or any(refs[0][name] != value for name, value in
                           (("kind", "wmdata_stream"), ("object_id", target["stream_id"]))):
            raise ValueError("Quality first provenance reference is not its declared target")
        _reference_version(package, refs[0]['namespace'], target['stream_id'])
        supports = []
        for ref in refs[1:]:
            if ref["kind"] != "wmdata_stream":
                continue
            _reference_version(package, ref['namespace'], ref['object_id'])
            support = package.streams_by_id[ref["object_id"]]
            if support["trajectory_index"] != trajectory_index:
                raise ValueError("Quality support crosses trajectories")
            supports.append(support)
            if target["modality"] == "hand" and support["modality"] == "hand" and support["side"] != target["side"]:
                raise ValueError("Quality support hand side differs")
            if target["modality"] == "rgb" and support["modality"] in ("camera_pose", "camera_calibration"):
                if support["camera_frame_id"] != rgb["camera_frame_id"]:
                    raise ValueError("Quality support camera differs")
                if support["modality"] == "camera_calibration" and support["pixel_domain_id"] != rgb["pixel_domain_id"]:
                    raise ValueError("Quality support pixel domain differs")
        if "support_stream_ids" in binding and set(binding["support_stream_ids"]) != {s["stream_id"] for s in supports}:
            raise ValueError("Quality support Stream assertion differs")
        hand_inputs = ([target] if target["modality"] == "hand" else []) + [s for s in supports if s["modality"] == "hand"]
        if "side" in binding and (not hand_inputs or any(s["side"] != binding["side"] for s in hand_inputs)):
            raise ValueError("Quality side assertion differs")
        alignment = binding["alignment"]
        if target["modality"] == "rgb":
            if target["stream_id"] != rgb_stream_id or any(stream[name] != rgb[name] for name in ("camera_frame_id", "pixel_domain_id")):
                raise ValueError("Quality RGB/camera/pixel binding differs")
            if alignment != {"method": "exact"}:
                raise ValueError("RGB quality requires exact alignment")
        elif alignment["method"] == "nearest":
            if target["modality"] != "hand" or type(alignment["tolerance_ns"]) is not int or alignment["tolerance_ns"] < 0:
                raise ValueError("Nearest alignment requires native hand labels and nonnegative tolerance")
        elif alignment != {"method": "exact"}:
            raise ValueError("Unsupported quality alignment")
        table = package.stream_table(stream)
        expected = {"timestamp_ns", *fields}
        if set(table.column_names) != expected or table.schema.field("timestamp_ns").type != pa.int64():
            raise ValueError("Quality payload columns/timestamp dtype differ")
        for name in fields:
            if table.schema.field(name).type != pa.string() or any(value not in LABEL_CODES for value in table[name].to_pylist()):
                raise ValueError("Quality labels must be true/false/unknown strings")
        for extent in package.extents_by_stream[stream["stream_id"]]:
            file = package.files_by_id[extent["file_id"]]
            if any(file[name] != contract["storage"][name] for name in ("content_type", "storage_type", "format_version")):
                raise ValueError("Quality File storage contract differs")
        times = package.stream_timestamps(stream)
        target_times = _native_timestamps(package, target)
        if (stream["timestamp_origin"] != target["timestamp_origin"]
                or stream["timestamp_origin"] is None or not np.array_equal(times, target_times)):
            raise ValueError("Quality must retain exact native target timestamps/origin/count")
        result[alias] = {"timestamps_ns": times,
            "labels": np.asarray([LABEL_CODES[value] for value in table[binding["field"]].to_pylist()], dtype=np.int8),
            "alignment": dict(alignment), "source_stream_id": stream["stream_id"],
            "target_stream_id": target["stream_id"], "schema_id": stream["schema_id"],
            "trajectory_index": trajectory_index, "rgb_stream_id": rgb_stream_id}
    return result
