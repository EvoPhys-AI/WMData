"""Publish a locally completed training job with rebased paths and final markers."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import time


def publish_job(source, destination, workers):
    import torch
    from wmtrain.common import read_json, remap_paths, write_json

    started = time.monotonic()
    source, destination = Path(source), Path(destination)
    mapping = {str(source): str(destination)}
    for path in source.glob("latents/*/samples/*.pt"):
        samples = torch.load(path, map_location="cpu", weights_only=False)
        torch.save(remap_paths(samples, mapping), path)
    files = [path for path in source.rglob("*") if path.is_file()]
    for path in files:
        if path.suffix == ".json":
            original = read_json(path)
            value = remap_paths(original, mapping)
            if value != original:
                write_json(path, value)
    # Member sizes must describe the rebased JSON and sample metadata, not staging bytes.
    receipts = [(path, path.parent) for path in source.glob("prepared/quality/*/quality_manifest.json")]
    receipts += [(path, source / "latents") for path in source.glob("latents/*/complete/*.json")]
    receipts.append((source / "BATCH_JOB_COMPLETE.json", source))
    for path, base in receipts:
        receipt = read_json(path)
        for member in receipt["members"]:
            member["size"] = (base / member["path"]).stat().st_size
        write_json(path, receipt)

    final_markers = {source / "BATCH_JOB_COMPLETE.json", source / "policy_views/POLICY_GROUPS_COMPLETE.json",
                     source / "latents/ENCODE_COMPLETE.json"}
    final_markers.update(source.glob("latents/*/complete/*.json"))
    markers = [path for path in files if path in final_markers]
    payloads = [path for path in files if path not in final_markers]
    directories = [path.relative_to(source) for path in source.rglob("*") if path.is_dir()]
    destination.mkdir(parents=True, exist_ok=False)

    def mkdir(path):
        (destination / path).mkdir()

    def copy(path):
        target = destination / path.relative_to(source)
        with path.open("rb") as inp, target.open("xb") as out:
            shutil.copyfileobj(inp, out, 1024 * 1024)
        size = path.stat().st_size
        if target.stat().st_size != size:
            raise ValueError("Incomplete published member: " + str(target))
        return size

    with ThreadPoolExecutor(workers) as pool:
        for depth in sorted({len(path.parts) for path in directories}):
            list(pool.map(mkdir, [path for path in directories if len(path.parts) == depth]))
        sizes = list(pool.map(copy, payloads))
        sizes.extend(pool.map(copy, [path for path in markers if path.name not in
                                    ("BATCH_JOB_COMPLETE.json", "POLICY_GROUPS_COMPLETE.json")]))
    sizes.append(copy(source / "BATCH_JOB_COMPLETE.json"))
    sizes.append(copy(source / "policy_views/POLICY_GROUPS_COMPLETE.json"))
    return {"files": len(files), "bytes": sum(sizes), "elapsed_seconds": time.monotonic() - started}
