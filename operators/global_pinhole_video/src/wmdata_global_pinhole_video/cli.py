"""Append a calibrated global pinhole video to one WMData Dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default=None)
    if "--input-root" in argv:
        from .run import main as legacy_main
        return legacy_main(argv)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    if not isinstance(config, dict) or set(config) - {"focal", "crf", "backend"}:
        parser.error("config supports focal, crf and backend only")
    from .run import export_dataset
    code = hashlib.sha256(b"".join(
        Path(p).read_bytes() for p in
        (Path(__file__), Path(__file__).with_name("run.py"),
         Path(__file__).with_name("remap.py"), Path(__file__).with_name("geometry.py"))
    )).hexdigest()
    result = export_dataset(args.input, args.output, args.work_dir,
                            dataset_version=args.dataset_version,
                            code_version="sha256:" + code,
                            focal=config.get("focal", 480.0), crf=config.get("crf", 18),
                            backend=args.backend or config.get("backend", "cpu"))
    print(json.dumps(result, ensure_ascii=False))
    return 0
