"""Logical check results before Dataset publication."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class CheckResult:
    operator_id: str
    target: dict
    rows: list[dict]
    support_ids: list[str] = field(default_factory=list)
    instance_id: str = ""
