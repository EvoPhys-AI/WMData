from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .candidates import normalize_relative_path


class ScoreReportIndex:
    """Validated lookup for per-video records in a score report."""

    def __init__(self, report: Mapping[str, Any]) -> None:
        videos = report.get("videos")
        if not isinstance(videos, list):
            raise ValueError("score report must contain a videos list")
        self._by_path: dict[str, Mapping[str, Any]] = {}
        for record in videos:
            if not isinstance(record, Mapping):
                raise ValueError("each score video record must be a mapping")
            raw_path = record.get("relative_path")
            if not isinstance(raw_path, str) or not raw_path:
                raise ValueError("each score video record needs relative_path")
            path = normalize_relative_path(raw_path)
            if path in self._by_path:
                raise ValueError(f"duplicate score relative_path: {path}")
            self._by_path[path] = record

    def by_relative_path(self, value: str) -> Mapping[str, Any]:
        path = normalize_relative_path(value)
        try:
            return self._by_path[path]
        except KeyError as error:
            raise KeyError(f"score record not found for relative path: {path}") from error
