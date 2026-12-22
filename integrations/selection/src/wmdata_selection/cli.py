"""Command-line interface for read-only policy evaluation."""
import argparse
import json
from pathlib import Path

from .policy import digest, select


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("dataset", "windows", "policy", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        source = args.dataset.resolve(strict=True)
        output = args.output.resolve()
        if output.is_relative_to(source) or output.exists() or output in (args.windows.resolve(), args.policy.resolve()):
            raise ValueError("output must be new and outside Dataset and input manifests")
        input_hashes = {"windows": digest(args.windows), "policy": digest(args.policy)}
        report = select(source, json.loads(args.windows.read_text()), json.loads(args.policy.read_text()))
        if input_hashes != {"windows": digest(args.windows), "policy": digest(args.policy)}:
            raise ValueError("input manifests changed during selection")
        report["input_sha256"] = input_hashes
        encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
        # Exclusive creation also closes the overwrite race after validation.
        with output.open("x") as target:
            target.write(encoded)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f"selection error: {exc}\n")
    print(f"Selection written to {output}")
