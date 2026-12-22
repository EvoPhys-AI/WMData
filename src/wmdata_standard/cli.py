"""Command-line entry point for WMData reference validation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .validator import DEFAULT_FFPROBE_TIMEOUT_SECONDS, validate_dataset


def _positive_finite_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        raise argparse.ArgumentTypeError(
            "must be a positive finite number"
        ) from None
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return seconds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wmdata-validate",
        description="Validate a published EvoPhys WMData Specification 1.3.0 / Core 1.0 dataset root.",
    )
    parser.add_argument("root", type=Path, help="Published WMData dataset root")
    parser.add_argument(
        "--deep",
        action="store_true",
        help="Recompute object integrity and inspect Parquet/video payload contracts",
    )
    parser.add_argument(
        "--ffprobe-timeout-seconds",
        type=_positive_finite_seconds,
        default=DEFAULT_FFPROBE_TIMEOUT_SECONDS,
        metavar="SECONDS",
        help=(
            "Maximum ffprobe runtime per video during deep validation "
            f"(default: {DEFAULT_FFPROBE_TIMEOUT_SECONDS:g})"
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit a machine-readable JSON report",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = validate_dataset(
        args.root,
        deep=args.deep,
        ffprobe_timeout_seconds=args.ffprobe_timeout_seconds,
    )
    if args.as_json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"WMData validation: {report.validation_status}")
        print(f"root: {report.root}")
        print(f"level: {report.level}")
        for error in report.errors:
            print(f"ERROR: {error}")
        for warning in report.warnings:
            print(f"WARN: {warning}")
        if report.stats:
            print("stats: " + ", ".join(f"{key}={value}" for key, value in report.stats.items()))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
