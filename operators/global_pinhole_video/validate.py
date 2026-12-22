#!/usr/bin/env python3
"""Run standard conformance checks; not a separate global-view quality score."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from wmdata_standard.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
