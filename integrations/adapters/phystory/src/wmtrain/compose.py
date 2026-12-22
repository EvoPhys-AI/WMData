"""Build a private adapter work view from immutable, same-source annotation deltas."""
import json
from pathlib import Path
import shutil
import tarfile

import pyarrow as pa
import pyarrow.parquet as pq

from .model.preprocess.wmdata_reader import WMDataPackage, read_metadata_table

TABLES = ("trajectories", "streams", "provenance", "files", "extents")
KEYS = {"trajectories": ("trajectory_index",), "streams": ("stream_id",),
        "provenance": ("provenance_id",), "files": ("file_id",),
        "extents": ("stream_id", "logical_sample_start")}
FORMAT = "wmtrain_composed_package_v1"


def tables(root):
    package = WMDataPackage(Path(root))
    return {name: read_metadata_table(package.meta_root / (name + ".parquet")).to_pylist()
            for name in TABLES}


def extract(archive, destination):
    destination.mkdir(parents=True)
    with tarfile.open(archive) as source:
        for member in source:
            if member.name == "bundle.json" or member.name.startswith("package/"):
                source.extract(member, destination, filter="data")
    return json.loads((destination / "bundle.json").read_text())


def snapshots(root):
    """Follow only declared append ancestry, checking every inherited metadata row."""
    package = WMDataPackage(root)
    current = tables(root)
    yield package.dataset, current
    if package.dataset["wmdata_version"] != "1.1":
        return
    directory = package.meta_root
    seen = {package.dataset["dataset_version"]}
    while True:
        descriptor = json.loads((directory / "version.json").read_text())
        parent = descriptor["parent_version"]
        if parent is None:
            return
        if descriptor["change_type"] != "append" or parent in seen or Path(parent).name != parent:
            raise ValueError("Delta has no verified append ancestry")
        directory = directory.parent / parent
        header = json.loads((directory / "dataset.json").read_text())
        if header["dataset_id"] != package.dataset["dataset_id"] or header["dataset_version"] != parent:
            raise ValueError("Append ancestor identity differs")
        ancestor = {name: read_metadata_table(directory / (name + ".parquet")).to_pylist()
                    for name in TABLES}
        for name in TABLES:
            by_id = {tuple(row[k] for k in KEYS[name]): row for row in current[name]}
            if any(tuple(row[k] for k in KEYS[name]) not in by_id
                   or by_id[tuple(row[k] for k in KEYS[name])] != row for row in ancestor[name]):
                raise ValueError("Append ancestor metadata changed: " + name)
        inherited = [row for row in current["extents"]
                     if row["stream_id"] in {stream["stream_id"] for stream in ancestor["streams"]}]
        order = lambda row: (row["stream_id"], row["logical_sample_start"])
        if sorted(inherited, key=order) != sorted(ancestor["extents"], key=order):
            raise ValueError("Append ancestor metadata changed: extents")
        seen.add(parent)
        yield header, ancestor
        current = ancestor


def compose(source, deltas, work, version):
    """Return a non-canonical local work view; never mutate or republish the source."""
    source, work = Path(source), Path(work)
    if work.resolve().is_relative_to(source.resolve()):
        raise ValueError("Composition work must remain outside the immutable source Dataset")
    head = json.loads((source / "dataset.json").read_text())
    if not version or version == head["dataset_version"]:
        raise ValueError("A distinct composition version is required")
    work.mkdir(parents=True, exist_ok=False)
    output = work / "composed"
    output.mkdir()
    current = tables(source)
    source_meta = WMDataPackage(source).meta_root
    schemas = {name: read_metadata_table(source_meta / (name + ".parquet")).schema for name in TABLES}
    source_file_ids = {row["file_id"] for row in current["files"]}
    numeric_ids = all(type(identifier) is int for identifier in source_file_ids)
    next_id = max(source_file_ids) + 1 if numeric_ids else None
    source_rows = {name: {tuple(row[k] for k in KEYS[name]): row for row in rows}
                   for name, rows in current.items()}
    by_key = {name: dict(rows) for name, rows in source_rows.items()}
    payload_paths = {row["relative_path"] for row in current["files"]}
    selected, references, registry, snapshots_by_namespace = {}, {}, {}, {}

    def remember(header, values):
        namespace = "wmdata:" + header["dataset_id"] + ":" + header["dataset_version"]
        if namespace in snapshots_by_namespace:
            if snapshots_by_namespace[namespace] != (header, values):
                raise ValueError("Conflicting branch namespace: " + namespace)
        else:
            snapshots_by_namespace[namespace] = (header, values)

    def copy_registry(package):
        if not package.quality_registry_path.is_file():
            return
        value = json.loads(package.quality_registry_path.read_text())
        if value["registry_format"] != "wmdata_dataset_local_registry@v1":
            raise ValueError("Unsupported local Registry")
        for entry in value["schemas"]:
            schema = entry["schema_id"]
            if schema in registry and registry[schema] != entry:
                raise ValueError("Conflicting local schema: " + schema)
            registry[schema] = entry
            relative = Path("extensions") / entry["contract_path"]
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            content = (package.root / relative).read_bytes()
            if target.exists() and target.read_bytes() != content:
                raise ValueError("Conflicting local schema contract: " + str(relative))
            if not target.exists():
                target.write_bytes(content)

    for header, values in snapshots(source):
        remember(header, values)
    copy_registry(WMDataPackage(source))
    for row in current["files"]:
        target = output / row["relative_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / row["relative_path"], target)
    for name, marker in deltas.items():
        if not name or Path(name).name != name or name in (".", "..", "composed"):
            raise ValueError("Delta name must be a non-reserved directory component")
        receipt = json.loads(Path(marker).read_text())
        if Path(receipt["source_root"]).resolve() != source.resolve():
            raise ValueError("Delta refers to another source: " + str(marker))
        archive = Path(receipt["archive"])
        if archive.stat().st_size != receipt["archive_bytes"]:
            raise ValueError("Incomplete delta archive: " + str(archive))
        bundle = extract(archive, work / name)
        if bundle["source_dataset"] != head:
            raise ValueError("Delta source version differs: " + name)
        package = work / name / "package"
        branch = list(snapshots(package))
        if branch[0][0]["dataset_id"] != head["dataset_id"]:
            raise ValueError("Delta Dataset identity differs: " + name)
        if bundle["output_dataset"] != branch[0][0]:
            raise ValueError("Delta output version differs: " + name)
        values = branch[0][1]
        branch_meta = WMDataPackage(package).meta_root
        for table in TABLES:
            schemas[table] = pa.unify_schemas([schemas[table],
                read_metadata_table(branch_meta / (table + ".parquet")).schema], promote_options="permissive")
        inherited_paths = {row["file_id"]: row for row in bundle["source_file_mapping"]}
        for row in values["files"]:
            if row["file_id"] in source_file_ids:
                mapping = inherited_paths[row["file_id"]]
                original = source_rows["files"][(row["file_id"],)]
                if (mapping["source_relative_path"] != original["relative_path"]
                        or mapping["output_relative_path"] != row["relative_path"]):
                    raise ValueError("Delta source File mapping differs: " + name)
        file_map, path_map = {}, {}
        for row in values["files"]:
            old_id = row["file_id"]
            if old_id in source_file_ids:
                continue
            file_map[old_id] = next_id if numeric_ids else "wmtrain/" + name + "/" + str(old_id)
            if numeric_ids:
                next_id += 1
            relative = row["relative_path"]
            path_map[relative] = "data/composed/" + name + "/" + relative if relative in payload_paths else relative
            payload_paths.add(path_map[relative])
        remapped = []
        # Validate the complete ancestry before remapping any inherited file IDs.
        for header, version_tables in branch:
            for row in version_tables["files"]:
                if row["file_id"] in source_file_ids:
                    row["relative_path"] = source_rows["files"][(row["file_id"],)]["relative_path"]
                elif row["file_id"] in file_map:
                    row["file_id"] = file_map[row["file_id"]]
                    row["relative_path"] = path_map[row["relative_path"]]
            for row in version_tables["extents"]:
                if row["file_id"] in file_map:
                    row["file_id"] = file_map[row["file_id"]]
            remember(header, version_tables)
            remapped.append(version_tables)
        values = remapped[0]
        for table in TABLES:
            branch_rows = {tuple(row[k] for k in KEYS[table]): row for row in values[table]}
            if any(key not in branch_rows or branch_rows[key] != row
                   for key, row in source_rows[table].items()):
                raise ValueError("Delta changed source " + table + ": " + name)
        source_streams = {key[0] for key in source_rows["streams"]}
        inherited = [row for row in values["extents"] if row["stream_id"] in source_streams]
        order = lambda row: (row["stream_id"], row["logical_sample_start"])
        if sorted(inherited, key=order) != sorted(source_rows["extents"].values(), key=order):
            raise ValueError("Delta changed source extents: " + name)
        added_streams = []
        for table in TABLES:
            for row in values[table]:
                key = tuple(row[k] for k in KEYS[table])
                if key in by_key[table]:
                    if by_key[table][key] != row:
                        raise ValueError("Conflicting immutable " + table + ": " + str(key))
                    continue
                if table == "trajectories":
                    raise ValueError("Annotation composition cannot introduce trajectories")
                by_key[table][key] = row
                current[table].append(row)
                if table == "streams":
                    added_streams.append(row["stream_id"])
        for original, relative in path_map.items():
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(package / original, target)
        copy_registry(WMDataPackage(package))
        selected[name] = added_streams
    if "wmdata:" + head["dataset_id"] + ":" + version in snapshots_by_namespace:
        raise ValueError("Composition version must be distinct from every source/branch version")
    metadata = output / "meta"
    metadata.mkdir()
    for name, rows in current.items():
        pq.write_table(pa.Table.from_pylist(rows, schema=schemas[name]), metadata / (name + ".parquet"))
    for index, (namespace, (header, values)) in enumerate(snapshots_by_namespace.items()):
        directory = output / "reference_branches" / str(index)
        directory.mkdir(parents=True)
        for name, rows in values.items():
            pq.write_table(pa.Table.from_pylist(rows, schema=schemas[name]), directory / (name + ".parquet"))
        (directory / "dataset.json").write_text(json.dumps(header))
        references[namespace] = str(directory.relative_to(output))
    if registry:
        destination = metadata / "registry.json" if head["wmdata_version"] == "1.1" else output / "extensions/registry.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps({"registry_format": "wmdata_dataset_local_registry@v1", "schemas": list(registry.values())}))
    (output / "dataset.json").write_text(json.dumps({**head, "dataset_version": version,
        "metadata_path": "meta", "adapter_format": FORMAT, "source_dataset": head}))
    (output / "quality_branch_references.json").write_text(json.dumps({
        "format": "wmtrain_composed_branch_references_v1", "branches": references}))
    (work / "COMPOSED.json").write_text(json.dumps({"format": FORMAT, "source": str(source),
        "source_modified": False, "canonical_wmdata_publication": False,
        "package_root": str(output), "selected_added_streams": selected}, indent=2) + "\n")
    return output, selected
