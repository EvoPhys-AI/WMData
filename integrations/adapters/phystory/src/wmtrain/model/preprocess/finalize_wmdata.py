#!/usr/bin/env python3
"""Build one trainable index for each output-resolution bucket."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wmtrain.model.preprocess.wmdata_common import DEFAULT_MEMORY_BINS, MEMORY_FPS, MODEL_FPS, atomic_json_dump, training_contract


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def finalize_variant(variant_root: Path) -> dict:
    sequences = []
    samples = []
    for path in sorted((variant_root / "fragments").glob("*.json")):
        fragment = json.loads(path.read_text(encoding="utf-8"))
        if fragment["format"] != "evophys_training_sequence_fragment_v2":
            raise ValueError(f"Unsupported fragment format in {path}: {fragment['format']}")
        sequences.append({
            "sequence_id": fragment["sequence_id"],
            "trajectory_id": fragment["trajectory_id"],
            "rgb_stream_id": fragment["rgb_stream_id"],
            "sample_count": fragment["sample_count"],
            "model_frame_count": fragment["model_frame_count"],
            "memory_frame_count": fragment["memory_frame_count"],
            "complete_history_retained": fragment["complete_history_retained"],
            "resolution": fragment["resolution"],
            "elapsed_seconds": fragment["elapsed_seconds"],
        })
        samples.extend(fragment["samples"])
    sample_ids = [sample["sample_id"] for sample in samples]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError(f"Duplicate sample IDs under {variant_root}")
    width, height = (int(value) for value in variant_root.name.split("x", 1))
    index = {
        "format": "sample_pt_v2",
        "sample_count": len(samples),
        "metadata": {
            "adapter_format": "evophys_wmdata_indexed_training_v2",
            "memory_storage": "trajectory_prefix_indices",
            "target_storage": "indices",
            "model_fps": MODEL_FPS,
            "memory_fps": MEMORY_FPS,
            "default_memory_bins": list(DEFAULT_MEMORY_BINS),
            "indexed_cache_root": str((variant_root / "cache" / "trajectories").resolve()),
            "complete_history_retained": True,
            "resolution": [width, height],
            "training_contract": training_contract(),
        },
        "trajectories": sequences,
        "samples": samples,
    }
    atomic_json_dump(index, variant_root / "index.json")
    return {
        "root": str(variant_root.resolve()),
        "resolution": [width, height],
        "sequence_count": len(sequences),
        "sample_count": len(samples),
    }


def main() -> None:
    args = parse_args()
    variants = []
    for variant_root in sorted(args.output_root.glob("*x*")):
        if variant_root.is_dir() and (variant_root / "fragments").is_dir():
            variants.append(finalize_variant(variant_root))
    manifest = {
        "format": "evophys_wmdata_training_dataset_collection_v2",
        "variant_count": len(variants),
        "variants": variants,
    }
    atomic_json_dump(manifest, args.output_root / "dataset_collection.json")
    print(manifest)


if __name__ == "__main__":
    main()
