#!/usr/bin/env python3
"""Run selected annotation operators; preserve each completed WMData version."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OPERATORS = {"checks", "motion_blur", "global_pinhole_video"}


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_digest(operator: str) -> str:
    directory = ROOT / "operators" / operator
    sources = [directory / "run.py"] if (directory / "run.py").is_file() else []
    for name in ("src", "scripts"):
        sources.extend(path for path in (directory / name).rglob("*")
                       if path.is_file() and path.suffix in {".py", ".json", ".cu"})
    digest = hashlib.sha256()
    for path in sorted(sources):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def write_once(path: Path, value: dict[str, Any]) -> None:
    content = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"run evidence conflicts: {path}; use a new work-dir")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x") as handle:
        handle.write(content)
    temporary.rename(path)


def plan(source: Path, output: Path, work: Path, version: str, config: Path) -> list[dict]:
    source, output, work, config = (p.expanduser().resolve() for p in (source, output, work, config))
    for a, b in ((source, output), (source, work), (output, work)):
        if a == b or a.is_relative_to(b) or b.is_relative_to(a):
            raise ValueError("input, output and work-dir must be disjoint")
    manifest = read_object(source / "dataset.json")
    if not version.strip() or version == manifest["dataset_version"]:
        raise ValueError("a new dataset-version is required")
    document = read_object(config)
    if set(document) != {"steps"}:
        raise ValueError("pipeline config must contain only steps")
    steps = document["steps"]
    if not isinstance(steps, list) or not steps:
        raise ValueError("steps must be a nonempty list")
    result, current = [], source
    for index, step in enumerate(steps, 1):
        if not isinstance(step, dict) or set(step) - {"operator", "config", "python"}:
            raise ValueError("each step supports operator, config and optional python")
        operator = step.get("operator")
        if operator not in OPERATORS:
            raise ValueError(f"unsupported operator: {operator!r}")
        path = Path(step["config"]).expanduser()
        parameters = (config.parent / path).resolve() if not path.is_absolute() else path.resolve()
        if not parameters.is_file():
            raise ValueError(f"missing operator config: {parameters}")
        step_name = f"{index:02d}-{operator}"
        target = output if index == len(steps) else work / "datasets" / step_name
        step_version = version if index == len(steps) else f"{version}.step{index}"
        interpreter = step.get("python", sys.executable)
        if not isinstance(interpreter, str) or not interpreter:
            raise ValueError("python must be an executable path or command")
        entrypoint = (["-m", "wmdata_checks.cli", "run"] if operator == "checks"
                      else [str(ROOT / "operators" / operator / "run.py")])
        command = [
            str(Path(interpreter).expanduser()) if "/" in interpreter else interpreter,
            *entrypoint,
            "--input", str(current), "--output", str(target),
            "--dataset-version", step_version,
            "--work-dir", str(work / "runs" / step_name), "--config", str(parameters),
        ]
        result.append({"step": step_name, "operator": operator, "input": str(current),
                       "output": str(target), "dataset_version": step_version,
                       "config_sha256": checksum(parameters), "code_sha256": code_digest(operator),
                       "command": command})
        current = target
    return result


def metadata_digest(dataset: Path) -> str:
    digest = hashlib.sha256()
    for path in [dataset / "dataset.json", *sorted((dataset / "meta").glob("*.parquet")),
                 *sorted((dataset / "extensions").rglob("*.json"))]:
        digest.update(path.relative_to(dataset).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def execute(steps: list[dict], work: Path) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "src"))
    from wmdata_standard import validate_dataset

    work = work.expanduser().resolve()
    contract = {"format_version": 1, "steps": steps,
                "input_metadata_sha256": metadata_digest(Path(steps[0]["input"]))}
    write_once(work / "contract.json", contract)
    completed = []
    for step in steps:
        receipt = work / "completed" / (step["step"] + ".json")
        target = Path(step["output"])
        if receipt.exists():
            saved = read_object(receipt)
            if saved["step"] != step or saved["output_metadata_sha256"] != metadata_digest(target):
                raise ValueError(f"completed output changed: {target}")
            report = validate_dataset(target)
            if not report.ok:
                raise ValueError("completed output is invalid: " + "; ".join(report.errors[:8]))
            completed.append({"step": step["step"], "output": str(target), "reused": True})
            continue
        log = work / "logs" / (step["step"] + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        print(json.dumps({"step": step["step"], "status": "running"}, ensure_ascii=False), flush=True)
        with log.open("a") as handle:
            run = subprocess.run(step["command"], stdout=handle, stderr=subprocess.STDOUT)
        if run.returncode:
            raise RuntimeError(f"{step['step']} failed (exit {run.returncode}); see {log}")
        manifest = read_object(target / "dataset.json")
        source_manifest = read_object(Path(step["input"]) / "dataset.json")
        if (manifest["dataset_version"] != step["dataset_version"]
                or manifest["dataset_id"] != source_manifest["dataset_id"]):
            raise ValueError(f"operator published an unexpected Dataset identity: {target}")
        report = validate_dataset(target)
        if not report.ok:
            raise ValueError("operator output is invalid: " + "; ".join(report.errors[:8]))
        write_once(receipt, {"step": step, "output_metadata_sha256": metadata_digest(target)})
        completed.append({"step": step["step"], "output": str(target), "reused": False})
    result = {"format_version": 1, "output": steps[-1]["output"], "steps": completed}
    # Resume can change only the descriptive reused fields.
    final = work / "complete.json"
    if not final.exists():
        write_once(final, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="print commands without writing or processing")
    args = parser.parse_args(argv)
    try:
        steps = plan(args.input, args.output, args.work_dir, args.dataset_version, args.config)
        result = {"steps": steps} if args.dry_run else execute(steps, args.work_dir)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
