"""CLI entry point for WMData four-layer benchmark decontamination."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .registry import (
    DecontaminationRegistry,
    audit_wmdata_package,
    load_candidate_embeddings,
    load_eval_embeddings,
)


def _parse_manifest_spec(spec: str) -> tuple[str, Path]:
    if "=" in spec:
        name, raw_path = spec.split("=", 1)
        return name.strip(), Path(raw_path).expanduser().resolve()
    path = Path(spec).expanduser().resolve()
    return path.stem, path


def _add_perceptual_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--eval-embeddings",
        type=Path,
        help="Path to Layer 4 benchmark DINOv2 embeddings (.npy, .npz, .json, .jsonl, or .parquet).",
    )
    subparser.add_argument(
        "--candidate-embeddings",
        type=Path,
        help="Path to Layer 4 candidate DINOv2 embeddings (.npy, .npz with ids+embeddings, .json, .jsonl, or .parquet).",
    )
    subparser.add_argument(
        "--cosine-threshold",
        type=float,
        default=0.96,
        help="Layer 4 DINOv2 cosine similarity exclusion threshold in (0, 1] (default: 0.96).",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wmdata-decontaminate",
        description="Session-level and perceptual benchmark decontamination for WMData packages.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build-registry", help="Compile benchmark manifests into exclusion_keys.parquet")
    build.add_argument(
        "--benchmark",
        action="append",
        required=True,
        help="Benchmark manifest path or NAME=PATH (JSON, JSONL, CSV, or Parquet); repeatable.",
    )
    build.add_argument("--aliases", type=Path, help="Optional alias graph JSON file.")
    build.add_argument(
        "--session-window-seconds",
        type=int,
        default=0,
        help="Capture-time session window radius in seconds.",
    )
    _add_perceptual_args(build)
    build.add_argument("--output", type=Path, required=True, help="Output exclusion_keys.parquet path.")

    audit = sub.add_parser("audit-package", help="Audit a WMData package against benchmark manifests")
    audit.add_argument("--dataset", type=Path, required=True, help="Path to WMData package root.")
    audit.add_argument(
        "--benchmark",
        action="append",
        default=None,
        help="Benchmark manifest path or NAME=PATH (JSON, JSONL, CSV, or Parquet); repeatable.",
    )
    audit.add_argument(
        "--registry",
        type=Path,
        default=None,
        help="Pre-compiled exclusion_keys.parquet (or registry directory) produced by build-registry.",
    )
    audit.add_argument("--aliases", type=Path, help="Optional alias graph JSON file.")
    audit.add_argument(
        "--session-window-seconds",
        type=int,
        default=1800,
        help="Capture-time session window radius in seconds (default: 1800).",
    )
    audit.add_argument(
        "--allow-incomplete-session-metadata",
        action="store_true",
        help="Allow trajectories missing all session/recording metadata instead of discarding fail-closed.",
    )
    _add_perceptual_args(audit)
    audit.add_argument("--work-dir", type=Path, required=True, help="Scratch directory for Parquet anti-join tables.")
    audit.add_argument("--output", type=Path, help="Optional JSON audit report path.")

    args = parser.parse_args(argv)
    if args.command == "audit-package" and not args.benchmark and args.registry is None:
        parser.error("audit-package requires at least one --benchmark or --registry")

    if (args.eval_embeddings is None) != (args.candidate_embeddings is None):
        parser.error("--eval-embeddings and --candidate-embeddings must be provided together (fail-closed)")

    registry = DecontaminationRegistry(session_window_seconds=args.session_window_seconds)
    if getattr(args, "registry", None) is not None:
        registry.load_parquet(args.registry.expanduser().resolve())
    for spec in args.benchmark or ():
        name, mpath = _parse_manifest_spec(spec)
        registry.load_benchmark_manifest(mpath, benchmark_name=name)
    if args.aliases is not None:
        registry.load_alias_table(args.aliases.expanduser().resolve())

    eval_embs = None
    cand_ids = None
    cand_embs = None
    if args.eval_embeddings is not None and args.candidate_embeddings is not None:
        eval_embs = load_eval_embeddings(args.eval_embeddings)
        cand_ids, cand_embs = load_candidate_embeddings(args.candidate_embeddings)

    if args.command == "build-registry":
        if eval_embs is not None and cand_embs is not None:
            if cand_ids is None:
                raise ValueError(
                    "build-registry with --candidate-embeddings requires explicit candidate IDs (.npz with ids+embeddings, .json, .jsonl, or .parquet)"
                )
            registry.exclude_perceptual_near_duplicates(
                cand_ids,
                cand_embs,
                eval_embs,
                cosine_threshold=args.cosine_threshold,
            )
        out = registry.write_parquet(args.output.expanduser().resolve())
        print(
            json.dumps(
                {
                    "exclusion_parquet": str(out),
                    "total_keys": len(registry.excluded_key_set),
                    "benchmark_epochs": len(registry._benchmark_epochs),
                }
            )
        )
        return 0

    report = audit_wmdata_package(
        args.dataset,
        registry,
        work_dir=args.work_dir.expanduser().resolve(),
        require_session_metadata=not args.allow_incomplete_session_metadata,
        eval_embeddings=eval_embs,
        candidate_embeddings=cand_embs,
        candidate_embedding_ids=cand_ids,
        cosine_threshold=args.cosine_threshold,
    )
    if args.output is not None:
        out_path = args.output.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not report["excluded_matches"] else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
