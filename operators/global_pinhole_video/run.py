#!/usr/bin/env python3
"""Checkout entry point; implementation lives in src/."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE.parents[1] / "src"))
from wmdata_global_pinhole_video.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
