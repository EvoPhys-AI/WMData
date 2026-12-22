"""Explicit video backend for complete Core deep validation; CPU is unchanged."""
from __future__ import annotations

import argparse
from importlib.util import find_spec
import json
from pathlib import Path


def validate_deep(root, video_backend="ffprobe", device=0):
    """Return (Core report, video evidence stats); CPU stats are None.

    NVDEC creates a fresh independent child on the caller's owned logical GPU.
    All numeric, metadata and video conformance rules remain in stock Core.
    """
    from wmdata_standard import validate_dataset

    if video_backend == "ffprobe":
        return validate_dataset(root, deep=True), None
    if video_backend != "nvdec":
        raise ValueError("video_backend must be ffprobe or nvdec")
    for dependency in ("av", "cupy"):
        if find_spec(dependency) is None:
            raise ModuleNotFoundError(
                f"NVDEC backend requires {dependency}; install wmdata-operator-support[nvdec]"
            )
    from wmdata_operator_support.nvdec import VideoEvidence

    with VideoEvidence(device=device) as evidence:
        evidence.begin_package()
        evidence.register_package(root)
        report = validate_dataset(root, deep=True, video_probe=evidence.probe)
        stats = evidence.end_package()
    return report, stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--video-backend", choices=("ffprobe", "nvdec"), default="ffprobe")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report, stats = validate_deep(args.root, args.video_backend, args.device)
    result = {"video_backend": args.video_backend, "core": report.to_dict(), "video_evidence": stats}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
