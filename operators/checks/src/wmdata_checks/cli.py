"""CLI for independent checks; optional inference/GPU tools are not imported by help."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Independent WMData checks and single-version batch publication")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List checks, fields, dependencies and supported backends")
    run = commands.add_parser("run", help="Run a selected check or pipeline configuration")
    for key in ("input", "output", "work-dir", "config"):
        run.add_argument("--" + key, type=Path, required=key != "config")
    run.add_argument("--dataset-version", required=True)
    run.add_argument("--operator", action="append", help="Select a check; repeat to batch multiple checks")
    run.add_argument("--backend", choices=("cpu", "cuda"), help="Execution backend; overrides the configuration backend")
    check = commands.add_parser("validate", help="Recompute and verify a published atomic batch")
    check.add_argument("input", type=Path)
    check.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            from .catalog import describe
            result = describe()
        elif args.command == "run":
            from .publication import produce
            config = json.loads(args.config.read_text()) if args.config else {}
            if not isinstance(config, dict):
                raise ValueError("config must be an object")
            if args.operator:
                if "operators" in config and config["operators"] != args.operator:
                    raise ValueError("--operator conflicts with configured operators")
                config["operators"] = args.operator
            if args.backend:
                config["backend"] = args.backend
            result = produce(args.input, args.output, args.dataset_version, args.work_dir, config)
        else:
            from .publication import validate
            result = validate(args.input, args.output)
    except (ValueError, OSError, KeyError, TypeError, ImportError, RuntimeError) as exc:
        parser.exit(1, "error: " + str(exc) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
