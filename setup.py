"""Package the append-only Central Registry without hard-coded modalities."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from setuptools import setup


ROOT = Path(__file__).parent
REGISTRY_ROOT = ROOT / "registry"


def registry_data_files() -> list[tuple[str, list[str]]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    index = json.loads((REGISTRY_ROOT / "index.json").read_text(encoding="utf-8"))
    contract_paths: list[Path] = []
    for entry in index["schemas"]:
        relative = Path(entry["contract_path"])
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not relative.parts
            or relative.parts[0] != "schemas"
            or relative.suffix.lower() != ".json"
        ):
            raise ValueError(f"unsafe Central Registry contract_path: {relative}")
        contract_paths.append(REGISTRY_ROOT / relative)
    paths = [
        REGISTRY_ROOT / "index.json",
        REGISTRY_ROOT / "README.md",
        REGISTRY_ROOT / "CHANGELOG.md",
        *sorted(contract_paths),
    ]
    for path in paths:
        relative_parent = path.parent.relative_to(REGISTRY_ROOT)
        destination = Path("share/wmdata_standard/registry") / relative_parent
        grouped[destination.as_posix()].append(path.relative_to(ROOT).as_posix())
    return sorted(grouped.items())


setup(data_files=registry_data_files())
