"""Run pose gating, original visual detection, and WMData publication."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import run


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in {"prepare", "detect", "integrate"}:
        return run.main(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    source, output, work = (p.resolve() for p in (args.input, args.output, args.work_dir))
    for a, b in ((source, output), (source, work), (output, work)):
        if a == b or a.is_relative_to(b) or b.is_relative_to(a):
            parser.error("input, output and work-dir must be disjoint")
    if not args.config.is_file():
        parser.error("config does not exist")
    candidates, report = work / "pose_candidates.json", work / "detector_report.json"
    run.prepare(source, candidates)
    _, items = run.load_candidates(source, candidates)
    has_candidates = any(item["candidates"] for item in items)
    if has_candidates:
        detector = Path(__file__).resolve().parents[1] / "video_preprocess"
        run.detect(source, candidates, detector, args.config.resolve(), report)
    result = run.integrate(source, candidates, report if has_candidates else None,
                           output, args.dataset_version, work / "import")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0
