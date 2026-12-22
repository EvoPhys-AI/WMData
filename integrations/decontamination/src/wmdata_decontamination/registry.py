"""Fail-closed four-layer benchmark decontamination registry and anti-join engine.

Implements session-level and perceptual benchmark decontamination across:
  - Layer 1: Exact recording/trajectory identifiers, held-out split flags, and
             incomplete session-metadata rejection.
  - Layer 2: Capture-time session windows (timestamps & configurable time-window
             overlap), UUIDs, cryptographic hashes, and normalized stems.
  - Layer 3: Bidirectional transitive alias closure across renamed takes.
  - Layer 4: DINOv2 CLS embedding perceptual near-duplicate screening.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterable, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

try:
    import duckdb  # type: ignore
except ImportError:  # pragma: no cover - covered via SQLite/PyArrow fallback
    duckdb = None


class ExclusionLayer(str, Enum):
    OFFICIAL_SPLIT_OR_METADATA = "layer1_split_or_incomplete_metadata"
    BENCHMARK_ID_OR_SESSION = "layer2_identifier_or_session_window"
    TRANSITIVE_ALIAS = "layer3_transitive_alias"
    PERCEPTUAL_NEAR_DUP = "layer4_perceptual_near_duplicate"


@dataclass(frozen=True)
class ExclusionRecord:
    key_normalized: str
    key_type: str
    layer: str
    source_name: str
    raw_value: str

    def to_dict(self) -> dict[str, str]:
        return {
            "key_normalized": self.key_normalized,
            "key_type": self.key_type,
            "layer": self.layer,
            "source_name": self.source_name,
            "raw_value": self.raw_value,
        }


@dataclass(frozen=True)
class TrajectoryCandidate:
    candidate_id: str
    recording_id: str
    session_id: str = ""
    canonical_id: str = ""
    source_path: str = ""
    capture_timestamp_utc: str = ""
    is_held_out_split: bool = False
    extra_identifiers: tuple[str, ...] = field(default_factory=tuple)
    extra_paths: tuple[str, ...] = field(default_factory=tuple)
    candidate_id_aliases: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "extra_identifiers",
            tuple(str(x).strip() for x in (self.extra_identifiers or ()) if str(x).strip()),
        )
        object.__setattr__(
            self,
            "extra_paths",
            tuple(str(x).strip() for x in (self.extra_paths or ()) if str(x).strip()),
        )
        object.__setattr__(
            self,
            "candidate_id_aliases",
            tuple(str(x).strip() for x in (self.candidate_id_aliases or ()) if str(x).strip()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "recording_id": self.recording_id,
            "session_id": self.session_id,
            "canonical_id": self.canonical_id or self.recording_id,
            "source_path": self.source_path,
            "capture_timestamp_utc": self.capture_timestamp_utc,
            "is_held_out_split": bool(self.is_held_out_split),
        }


EXCLUSION_KEYS_ARROW_SCHEMA = pa.schema(
    [
        ("key_normalized", pa.string()),
        ("key_type", pa.string()),
        ("layer", pa.string()),
        ("source_name", pa.string()),
        ("raw_value", pa.string()),
    ]
)

BENCHMARK_EPOCHS_ARROW_SCHEMA = pa.schema(
    [
        ("epoch_seconds", pa.float64()),
        ("source_name", pa.string()),
    ]
)

CANDIDATES_ARROW_SCHEMA = pa.schema(
    [
        ("candidate_id", pa.string()),
        ("recording_id", pa.string()),
        ("session_id", pa.string()),
        ("canonical_id", pa.string()),
        ("source_path", pa.string()),
        ("capture_timestamp_utc", pa.string()),
        ("is_held_out_split", pa.bool_()),
    ]
)

CANDIDATE_KEYS_ARROW_SCHEMA = pa.schema(
    [
        ("candidate_id", pa.string()),
        ("key_normalized", pa.string()),
    ]
)

_METADATA_EPOCHS_KEY = b"wmdata_benchmark_epochs_json"
_METADATA_WINDOW_KEY = b"wmdata_session_window_seconds"

_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_BARE_HEX_RE = re.compile(r"(?:^|[^0-9a-z])([0-9a-f]{16,})(?=$|[^0-9a-z])")
_SESSION_TAG_RE = re.compile(
    r"(?:session|capture|xr|bench)[-_]?(\d{4})-?(\d{2})-?(\d{2})(?:__|_|-)(\d{6})_([a-z0-9-]+)"
)
_DT_HEX_RE = re.compile(r"(?<![0-9])(20\d{6})[t_-](\d{6})_([0-9a-f]{6,})")
_DT_PLAIN_RE = re.compile(
    r"(?<![0-9])(20\d{6})[t_-](\d{6})(?:\.(\d{1,9}))?(?:(z)|([+-]\d{2}):?(\d{2}))?(?=$|[^0-9])"
)
_ISO_TS_RE = re.compile(
    r"(?<![0-9])(19\d{2}|20\d{2}|21\d{2})-(\d{2})-(\d{2})[t ](\d{2}):(\d{2}):(\d{2})"
    r"(?:\.(\d{1,9}))?(?:(z)|([+-]\d{2}):?(\d{2}))?(?=$|[^0-9])"
)
_URI_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.-]*://")
_INT_STR_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_STR_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")

GENERIC_STEMS = frozenset(
    {
        "rgb",
        "video",
        "left",
        "right",
        "left_camera",
        "right_camera",
        "head_camera",
        "front_camera",
        "top_camera",
        "wrist_camera",
        "t00000-left",
        "t00000-right",
        "data",
        "history",
        "future",
        "evaluation",
        "prediction",
        "prediction_gt",
        "rgb_prefix",
        "anchor",
    }
)

_GENERIC_MODALITY_DIRS = GENERIC_STEMS | frozenset(
    {
        "videos",
        "frames",
        "images",
        "clips",
        "streams",
        "color",
        "depth",
        "pose",
        "hand",
        "audio",
        "captions",
        "quality",
        "camera_pose",
        "camera_calibration",
        "global-pinhole",
        "calibration",
    }
)

_GENERIC_PATH_SEGMENTS = _GENERIC_MODALITY_DIRS | frozenset(
    {
        "raw",
        "train",
        "val",
        "valid",
        "test",
        "split",
        "splits",
        "bench",
        "benchmark",
        "benchmarks",
        "dataset",
        "datasets",
        "corpus",
        "corpora",
        "archive",
        "storage",
        "bucket",
        "mnt",
        "tmp",
        "var",
        "opt",
        "home",
        "users",
        "documents",
        "work",
        "output",
        "outputs",
        "input",
        "inputs",
        "source",
        "sources",
        "meta",
        "extents",
        "files",
        "provenance",
        "trajectories",
        "pinhole",
        "double_sphere",
        "fisheye",
        "fisheye4",
        "fisheye624",
        "radtan",
        "landmarks",
        "joint_poses",
        "wrist_pose",
        "mano",
    }
)

_DEDICATED_TS_EXACT_FIELDS = frozenset(
    {
        "capture_timestamp_utc",
        "timestamp",
        "timestamp_utc",
        "timestamp_s",
        "timestamp_ms",
        "timestamp_ns",
        "capture_time",
        "captured_at",
        "start_time",
        "start_timestamp",
    }
)


def _is_timestamp_field_name(name: str) -> bool:
    low = str(name or "").strip().lower()
    if not low:
        return False
    return (
        low in _DEDICATED_TS_EXACT_FIELDS
        or low.startswith("epoch")
        or low.endswith("_epoch")
        or low.endswith("_timestamp_utc")
    )


def _candidate_cid_key(candidate_id: str) -> str:
    cid = str(candidate_id or "").strip().lower()
    if not cid:
        raise ValueError("candidate_id must be non-empty")
    return f"cid|{cid}"


def _build_tz(z_flag: str | None, tz_h: str | None, tz_m: str | None) -> timezone:
    if z_flag or not tz_h:
        return timezone.utc
    sign = -1 if tz_h.startswith("-") else 1
    hours = abs(int(tz_h))
    minutes = int(tz_m or "0")
    if hours > 23 or minutes > 59:
        raise ValueError("invalid timezone offset")
    return timezone(timedelta(minutes=sign * (hours * 60 + minutes)))


def _frac_to_seconds_and_micros(frac: str | None) -> tuple[float, int]:
    if not frac:
        return 0.0, 0
    sec_frac = int(frac) / (10 ** len(frac))
    micros = int(frac[:6].ljust(6, "0"))
    return sec_frac, micros


def _parse_datetime_matches(raw_text: str) -> list[tuple[datetime, float]]:
    """Extract `(utc_datetime, epoch_seconds)` pairs from compact or ISO-8601 strings."""
    text = str(raw_text or "").strip().lower()
    if not text:
        return []
    results: list[tuple[datetime, float]] = []

    for m in _DT_PLAIN_RE.finditer(text):
        ymd, hms, frac, z_flag, tz_h, tz_m = m.groups()
        try:
            tz = _build_tz(z_flag, tz_h, tz_m)
            sec_frac, micros = _frac_to_seconds_and_micros(frac)
            base_dt = datetime.strptime(ymd + hms, "%Y%m%d%H%M%S").replace(tzinfo=tz)
            utc_dt = base_dt.astimezone(timezone.utc)
            epoch_val = base_dt.timestamp() + sec_frac
            results.append((utc_dt.replace(microsecond=micros), epoch_val))
        except ValueError:
            pass

    for m in _ISO_TS_RE.finditer(text):
        yr, mo, dy, hr, mn, sc, frac, z_flag, tz_h, tz_m = m.groups()
        try:
            tz_suffix = "Z" if z_flag else (f"{tz_h}:{tz_m}" if tz_h and tz_m else "+00:00")
            frac_part = f".{frac[:6].ljust(6, '0')}" if frac else ""
            iso_norm = f"{yr}-{mo}-{dy}T{hr}:{mn}:{sc}{frac_part}{tz_suffix}"
            dt = datetime.fromisoformat(iso_norm).astimezone(timezone.utc)
            sec_frac, _ = _frac_to_seconds_and_micros(frac)
            base_no_frac = dt.replace(microsecond=0)
            # Recompute exact fractional seconds when >6 digits were supplied
            if frac and len(frac) > 6:
                iso_sec = f"{yr}-{mo}-{dy}T{hr}:{mn}:{sc}{tz_suffix}"
                epoch_val = datetime.fromisoformat(iso_sec).astimezone(timezone.utc).timestamp() + sec_frac
            else:
                epoch_val = dt.timestamp()
            results.append((base_no_frac if not frac else dt, epoch_val))
        except ValueError:
            pass

    return results


def _parse_numeric_unix_epoch(raw_value: Any) -> float | None:
    """Parse Unix epoch in seconds (1e9..4e9), ms (1e12..4e12), or ns (1e18..4e18)."""
    if isinstance(raw_value, bool) or raw_value is None:
        return None
    if isinstance(raw_value, int):
        ival = raw_value
        if 1_000_000_000 <= ival <= 4_000_000_000:
            return float(ival)
        if 1_000_000_000_000 <= ival <= 4_000_000_000_000:
            return (ival // 1_000) + (ival % 1_000) / 1e3
        if 1_000_000_000_000_000_000 <= ival <= 4_000_000_000_000_000_000:
            return (ival // 1_000_000_000) + (ival % 1_000_000_000) / 1e9
        return None
    if isinstance(raw_value, float):
        if not math.isfinite(raw_value):
            return None
        if 1e9 <= raw_value <= 4e9:
            return float(raw_value)
        if 1e12 <= raw_value <= 4e12:
            return float(raw_value) / 1e3
        if 1e18 <= raw_value <= 4e18:
            return float(raw_value) / 1e9
        return None
    if isinstance(raw_value, str):
        s = raw_value.strip()
        if not s:
            return None
        if _INT_STR_RE.match(s):
            return _parse_numeric_unix_epoch(int(s))
        if _FLOAT_STR_RE.match(s):
            try:
                return _parse_numeric_unix_epoch(float(s))
            except ValueError:
                return None
    return None


def _normalize_epoch_number(epoch_sec: float) -> int | float:
    return int(epoch_sec) if float(epoch_sec).is_integer() else float(epoch_sec)


def _parse_capture_epoch_seconds(
    raw_value: Any,
    *,
    allow_unix_epoch: bool = False,
) -> list[int | float]:
    """Extract UTC epoch timestamps (seconds) from compact/ISO-8601 strings or Unix epochs."""
    if raw_value is None or isinstance(raw_value, bool):
        return []
    if isinstance(raw_value, (int, float)):
        ep = _parse_numeric_unix_epoch(raw_value)
        return [_normalize_epoch_number(ep)] if ep is not None else []

    text = str(raw_value).strip()
    if not text:
        return []

    epochs: list[int | float] = []
    if allow_unix_epoch:
        ep = _parse_numeric_unix_epoch(text)
        if ep is not None:
            epochs.append(_normalize_epoch_number(ep))
            return epochs

    for _, ep_val in _parse_datetime_matches(text):
        norm_ep = _normalize_epoch_number(ep_val)
        if norm_ep not in epochs:
            epochs.append(norm_ep)
    return epochs


def _split_path_segments(low_path: str) -> list[str]:
    had_scheme = bool(_URI_SCHEME_RE.match(low_path))
    stripped = _URI_SCHEME_RE.sub("", low_path)
    parts = [p for p in re.split(r"[/\\]+", stripped) if p and p not in (".", "..")]
    # For URI paths (e.g. s3://my-bucket/ep_01/left_camera.mp4), drop the bucket/host authority.
    if had_scheme and len(parts) >= 2:
        parts = parts[1:]
    return parts


def _extract_regex_tokens(low: str) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()

    for m in _BARE_HEX_RE.finditer(low):
        h = m.group(1)
        out.add(("hash", f"hash|{h}"))
        out.add(("raw_hex", h))
        out.add(("hex16", h[:16]))

    for m in _UUID_RE.finditer(low):
        u = m.group(0)
        out.add(("uuid", f"uuid|{u}"))
        out.add(("raw_uuid", u))
        out.add(("hex16", u[:16]))
        compact = u.replace("-", "")
        out.add(("hash", f"hash|{compact}"))
        out.add(("hex16", compact[:16]))

    for m in _SESSION_TAG_RE.finditer(low):
        ymd = f"{m.group(1)}{m.group(2)}{m.group(3)}"
        hms = m.group(4)
        tag = m.group(5)
        out.add(("session_tag", f"session|{ymd}|{hms}|{tag}"))
        out.add(("dt", f"dt|{ymd}|{hms}"))

    for m in _DT_HEX_RE.finditer(low):
        try:
            datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
            out.add(("dt", f"dt|{m.group(1)}|{m.group(2)}"))
        except ValueError:
            pass

    for utc_dt, _ in _parse_datetime_matches(low):
        out.add(("dt", f"dt|{utc_dt:%Y%m%d}|{utc_dt:%H%M%S}"))

    return out


def _extract_path_identity_keys(raw_path: str) -> set[tuple[str, str]]:
    """Extract safe episode/identifier keys from a file path without generic filename poisoning."""
    text = str(raw_path or "").strip()
    if not text:
        return set()
    low = text.lower()
    out = _extract_regex_tokens(low)
    parts = _split_path_segments(low)
    if not parts:
        return out

    filename = parts[-1]
    file_stem = Path(filename).stem
    has_specific_segment = False

    if file_stem and len(file_stem) >= 6 and file_stem not in _GENERIC_PATH_SEGMENTS:
        out.add(("stem", file_stem))
        has_specific_segment = True
    else:
        # Generic filename (e.g. left_camera.mp4, rgb.mp4, video.mp4, pinhole.parquet):
        # inspect only the innermost non-modality parent directory so dataset-root dirs
        # (like /datasets/holoassist/...) do not wipe out unrelated episodes.
        for parent_seg in reversed(parts[:-1]):
            seg_stem = Path(parent_seg).stem
            if parent_seg in _GENERIC_MODALITY_DIRS or seg_stem in _GENERIC_MODALITY_DIRS:
                continue
            if len(parent_seg) >= 6 and parent_seg not in _GENERIC_PATH_SEGMENTS:
                out.add(("stem", parent_seg))
                out.update(_extract_regex_tokens(parent_seg))
                has_specific_segment = True
            break

    if has_specific_segment and len(low) >= 6:
        out.add(("exact", low))

    return out


def extract_identity_keys(raw_text: str) -> set[tuple[str, str]]:
    """Extract normalized `(key_type, key_normalized)` pairs from an identifier or path."""
    text = str(raw_text or "").strip()
    if not text:
        return set()
    low = text.lower()
    if "/" in low or "\\" in low:
        return _extract_path_identity_keys(text)

    out = _extract_regex_tokens(low)
    stem = Path(low).stem
    if len(low) >= 6 and low not in GENERIC_STEMS and stem not in GENERIC_STEMS:
        out.add(("exact", low))
    if stem and len(stem) >= 6 and stem not in GENERIC_STEMS:
        out.add(("stem", stem))
    return out


def deterministic_holdout_split(
    corpus_id: str,
    recording_id: str,
    *,
    holdout_percent: int = 1,
    seed: int = 20260913,
) -> bool:
    """Deterministic recording-level SHA-256 holdout split."""
    if not 0 <= holdout_percent <= 100:
        raise ValueError("holdout_percent must be in [0, 100]")
    digest = hashlib.sha256(f"{seed}:{corpus_id}:{recording_id}".encode("utf-8")).hexdigest()
    return (int(digest[:16], 16) % 100) < holdout_percent


class DecontaminationRegistry:
    """Fail-closed four-layer benchmark exclusion registry."""

    BENCHMARK_EPOCHS_FILE = "benchmark_epochs.parquet"

    def __init__(self, *, session_window_seconds: int = 0) -> None:
        if session_window_seconds < 0:
            raise ValueError("session_window_seconds must be non-negative")
        self.session_window_seconds = int(session_window_seconds)
        self._records: dict[tuple[str, str, str], ExclusionRecord] = {}
        self._alias_graph: dict[str, set[str]] = {}
        self._benchmark_epochs: list[tuple[float, str]] = []

    def _add_benchmark_epoch(self, epoch_sec: int | float, source_name: str) -> None:
        item = (float(epoch_sec), str(source_name))
        if item not in self._benchmark_epochs:
            self._benchmark_epochs.append(item)

    def _add_key(
        self,
        key_normalized: str,
        key_type: str,
        layer: ExclusionLayer | str,
        source_name: str,
        raw_value: str,
    ) -> None:
        k = key_normalized.strip().lower()
        if not k:
            return
        if key_type != "candidate_id" and k in GENERIC_STEMS:
            return
        layer_str = layer.value if isinstance(layer, ExclusionLayer) else str(layer)
        uid = (k, layer_str, source_name)
        if uid not in self._records:
            self._records[uid] = ExclusionRecord(
                key_normalized=k,
                key_type=key_type,
                layer=layer_str,
                source_name=source_name,
                raw_value=raw_value,
            )

    def add_raw_ids(
        self,
        values: Iterable[str],
        *,
        layer: ExclusionLayer | str = ExclusionLayer.BENCHMARK_ID_OR_SESSION,
        source_name: str,
    ) -> int:
        before = len(self._records)
        for val in values:
            s = str(val or "").strip()
            if not s:
                continue
            low = s.lower()
            if "/" in low or "\\" in low:
                self._add_path_values([s], layer=layer, source_name=source_name)
                continue
            if low not in GENERIC_STEMS and Path(low).stem not in GENERIC_STEMS:
                self._add_key(low, "literal", layer, source_name, s)
            for ktype, knorm in extract_identity_keys(s):
                self._add_key(knorm, ktype, layer, source_name, s)
            for epoch in _parse_capture_epoch_seconds(s, allow_unix_epoch=False):
                self._add_benchmark_epoch(epoch, source_name)
        return len(self._records) - before

    def _add_path_values(
        self,
        paths: Iterable[str],
        *,
        layer: ExclusionLayer | str = ExclusionLayer.BENCHMARK_ID_OR_SESSION,
        source_name: str,
    ) -> int:
        before = len(self._records)
        for raw_path in paths:
            s = str(raw_path or "").strip()
            if not s:
                continue
            for ktype, knorm in _extract_path_identity_keys(s):
                self._add_key(knorm, ktype, layer, source_name, s)
            for epoch in _parse_capture_epoch_seconds(s, allow_unix_epoch=False):
                self._add_benchmark_epoch(epoch, source_name)
        return len(self._records) - before

    def _add_timestamp_value(
        self,
        raw_ts: Any,
        *,
        layer: ExclusionLayer | str = ExclusionLayer.BENCHMARK_ID_OR_SESSION,
        source_name: str,
    ) -> int:
        if raw_ts is None or isinstance(raw_ts, bool):
            return 0
        before = len(self._records)
        raw_str = str(raw_ts).strip()
        if not raw_str:
            return 0
        epochs = _parse_capture_epoch_seconds(raw_ts, allow_unix_epoch=True)
        for ep in epochs:
            self._add_benchmark_epoch(ep, source_name)
            try:
                utc_dt = datetime.fromtimestamp(float(ep), tz=timezone.utc)
                self._add_key(
                    f"dt|{utc_dt:%Y%m%d}|{utc_dt:%H%M%S}",
                    "dt",
                    layer,
                    source_name,
                    raw_str,
                )
            except (OverflowError, OSError, ValueError):
                pass
        if isinstance(raw_ts, str):
            for ktype, knorm in _extract_regex_tokens(raw_str.lower()):
                self._add_key(knorm, ktype, layer, source_name, raw_str)
        return len(self._records) - before

    def load_benchmark_manifest(
        self,
        path: str | Path,
        *,
        benchmark_name: str,
        layer: ExclusionLayer = ExclusionLayer.BENCHMARK_ID_OR_SESSION,
    ) -> int:
        """Load a JSON, JSONL, CSV, or pre-compiled Parquet benchmark manifest (fail-closed)."""
        mpath = Path(path)
        if not mpath.is_file():
            raise FileNotFoundError(f"Benchmark exclusion manifest missing (fail-closed): {mpath}")

        suffix = mpath.suffix.lower()
        if suffix == ".parquet":
            return self.load_parquet(mpath)
        if suffix == ".csv":
            return self._load_csv_manifest(mpath, source_name=benchmark_name, layer=layer)

        raw_text = mpath.read_text(encoding="utf-8").strip()
        if not raw_text:
            raise RuntimeError(f"Benchmark exclusion manifest is empty (fail-closed): {mpath}")

        rows: list[Any]
        if suffix == ".jsonl":
            rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        else:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict) and isinstance(parsed.get("registry"), str) and not any(
                k in parsed for k in ("recordings", "excluded_keys", "cases", "samples", "items")
            ):
                ref_path = mpath.parent / parsed["registry"]
                return self.load_benchmark_manifest(
                    ref_path, benchmark_name=f"{benchmark_name}:{ref_path.name}", layer=layer
                )
            if isinstance(parsed, list):
                rows = parsed
            elif isinstance(parsed, dict):
                if isinstance(parsed.get("excluded_keys"), list):
                    rows = parsed["excluded_keys"]
                else:
                    rows = (
                        parsed.get("cases")
                        or parsed.get("samples")
                        or parsed.get("recordings")
                        or parsed.get("items")
                        or [parsed]
                    )
            else:
                raise ValueError(f"Unsupported manifest format in {mpath}")

        # NOTE: Never include generic dataset-family field "source" (e.g. "holoassist", "synthetic")!
        id_fields = (
            "case_id",
            "source_id",
            "recording_id",
            "source_recording_id",
            "parent_recording_id",
            "participant_group_id",
            "session_id",
            "canonical_id",
            "trajectory_id",
            "video_name",
            "clip_id",
            "take_name",
            "take_id",
            "original_name",
            "alias",
        )
        path_fields = (
            "path",
            "video_path",
            "file_path",
            "source_path",
            "source_video",
            "uri",
        )

        extracted_ids: list[str] = []
        extracted_paths: list[str] = []
        before = len(self._records)

        for row in rows:
            if isinstance(row, str):
                s = row.strip()
                if "/" in s or "\\" in s:
                    extracted_paths.append(s)
                else:
                    extracted_ids.append(s)
            elif isinstance(row, dict):
                for key in id_fields:
                    val = row.get(key)
                    if isinstance(val, str) and val.strip():
                        extracted_ids.append(val.strip())
                    elif isinstance(val, list):
                        extracted_ids.extend(
                            str(e).strip() for e in val if isinstance(e, str) and str(e).strip()
                        )
                for pkey in path_fields:
                    pval = row.get(pkey)
                    if isinstance(pval, str) and pval.strip():
                        extracted_paths.append(pval.strip())
                    elif isinstance(pval, list):
                        extracted_paths.extend(
                            str(e).strip() for e in pval if isinstance(e, str) and str(e).strip()
                        )
                for rkey, rval in row.items():
                    if _is_timestamp_field_name(rkey):
                        if isinstance(rval, list):
                            for item in rval:
                                self._add_timestamp_value(item, layer=layer, source_name=benchmark_name)
                        else:
                            self._add_timestamp_value(rval, layer=layer, source_name=benchmark_name)
                for pair in row.get("keys", []):
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        ktype, kval = str(pair[0]).strip().lower(), str(pair[1]).strip().lower()
                        if kval:
                            self._add_key(
                                f"{ktype}|{kval}", ktype, layer, benchmark_name, f"{ktype}|{kval}"
                            )
                            extracted_ids.append(kval)
                    elif isinstance(pair, str) and pair.strip():
                        extracted_ids.append(pair.strip())
                aliases = row.get("aliases")
                canon = row.get("canonical_id") or row.get("recording_id") or row.get("source_id")
                if canon and isinstance(aliases, list):
                    for alias in aliases:
                        if isinstance(alias, str) and alias.strip():
                            self.register_alias(alias, str(canon), source_name=f"{benchmark_name}:aliases")

        self.add_raw_ids(extracted_ids, layer=layer, source_name=benchmark_name)
        self._add_path_values(extracted_paths, layer=layer, source_name=benchmark_name)
        self.propagate_aliases()
        added = len(self._records) - before
        if added == 0:
            raise RuntimeError(f"Benchmark manifest {mpath} yielded zero exclusion keys")
        return added

    def _load_csv_manifest(
        self,
        csv_path: Path,
        *,
        source_name: str,
        layer: ExclusionLayer,
    ) -> int:
        before = len(self._records)
        direct_cols = (
            "Case ID",
            "case_id",
            "recording_id",
            "source_recording_id",
            "parent_recording_id",
            "participant_group_id",
            "session_id",
            "source_id",
            "canonical_id",
            "trajectory_id",
            "take_id",
            "clip_id",
        )
        dir_cols = ("wmdata_dir", "package_dir", "dataset_dir")
        path_cols = ("video_path", "path", "file_path", "source_video", "source_path", "uri")

        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if not row:
                    continue
                for col in direct_cols:
                    val = str(row.get(col) or "").strip()
                    if not val:
                        continue
                    if "/" in val:
                        tail = val.rsplit("/", 1)[-1].strip()
                        if tail and tail.lower() not in GENERIC_STEMS and Path(tail.lower()).stem not in GENERIC_STEMS:
                            self.add_raw_ids([tail], layer=layer, source_name=source_name)
                        self._add_key(val.lower(), "literal", layer, source_name, val)
                        for ktype, knorm in _extract_regex_tokens(val.lower()):
                            self._add_key(knorm, ktype, layer, source_name, val)
                    else:
                        self.add_raw_ids([val], layer=layer, source_name=source_name)
                for col in dir_cols:
                    val = str(row.get(col) or "").strip()
                    if not val:
                        continue
                    tail = Path(val).name.strip()
                    if tail and tail.lower() not in _GENERIC_PATH_SEGMENTS:
                        self.add_raw_ids([tail], layer=layer, source_name=source_name)
                    for ktype, knorm in _extract_regex_tokens(val.lower()):
                        self._add_key(knorm, ktype, layer, source_name, val)
                for col in path_cols:
                    val = str(row.get(col) or "").strip()
                    if not val:
                        continue
                    self._add_path_values([val], layer=layer, source_name=source_name)
                for rkey, rval in row.items():
                    if rkey and _is_timestamp_field_name(rkey) and rval:
                        self._add_timestamp_value(rval, layer=layer, source_name=source_name)

        self.propagate_aliases()
        added = len(self._records) - before
        if added == 0:
            raise RuntimeError(f"CSV benchmark manifest yielded zero exclusion keys: {csv_path}")
        return added

    def register_alias(
        self,
        alias_id: str,
        canonical_id: str,
        *,
        source_name: str = "alias_table",
    ) -> None:
        """Register bidirectional alias equivalence across renamed recordings."""
        a = str(alias_id or "").strip().lower()
        c = str(canonical_id or "").strip().lower()
        if not a or not c:
            return
        self._alias_graph.setdefault(a, set()).add(c)
        self._alias_graph.setdefault(c, set()).add(a)
        self.propagate_aliases()

    def load_alias_table(self, path: str | Path) -> int:
        """Load an alias JSON file (`{alias: canonical}` or list of `{alias, canonical_id}`)."""
        apath = Path(path)
        if not apath.is_file():
            raise FileNotFoundError(f"Alias table missing (fail-closed): {apath}")
        data = json.loads(apath.read_text(encoding="utf-8"))
        before = len(self._records)
        edges: list[tuple[str, str]] = []
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, list):
                    for item in v:
                        edges.append((str(item), str(k)))
                else:
                    edges.append((str(k), str(v)))
        elif isinstance(data, list):
            for row in data:
                if not isinstance(row, dict):
                    continue
                canon = row.get("canonical_id") or row.get("recording_id") or row.get("target")
                alias = row.get("alias") or row.get("alias_id") or row.get("renamed_take")
                if canon and alias:
                    edges.append((str(alias), str(canon)))
                if canon and isinstance(row.get("aliases"), list):
                    for al in row["aliases"]:
                        edges.append((str(al), str(canon)))
        else:
            raise ValueError(f"Unsupported alias table format in {apath}")

        for raw_a, raw_c in edges:
            a = raw_a.strip().lower()
            c = raw_c.strip().lower()
            if a and c:
                self._alias_graph.setdefault(a, set()).add(c)
                self._alias_graph.setdefault(c, set()).add(a)
        self.propagate_aliases()
        return len(self._records) - before

    def _taint_alias_node(self, node: str, *, source_name: str = "alias_closure") -> None:
        if "/" in node or "\\" in node:
            self._add_path_values([node], layer=ExclusionLayer.TRANSITIVE_ALIAS, source_name=source_name)
        else:
            self.add_raw_ids([node], layer=ExclusionLayer.TRANSITIVE_ALIAS, source_name=source_name)

    def propagate_aliases(self) -> int:
        """Compute fixed-point transitive closure across alias edges and shared identity keys."""
        if not self._alias_graph:
            return 0
        before = len(self._records)

        node_match_keys: dict[str, set[str]] = {}
        node_bridge_keys: dict[str, set[str]] = {}
        key_to_nodes: dict[str, set[str]] = {}

        for node in list(self._alias_graph.keys()):
            extracted = extract_identity_keys(node)
            mkeys = {knorm for _, knorm in extracted}
            bkeys = {
                knorm
                for ktype, knorm in extracted
                if ktype != "dt" and knorm not in _GENERIC_PATH_SEGMENTS
            }
            if "/" not in node and "\\" not in node:
                stem = Path(node).stem
                if node not in GENERIC_STEMS and stem not in GENERIC_STEMS:
                    mkeys.add(node)
                    if len(node) >= 6 and node not in _GENERIC_PATH_SEGMENTS:
                        bkeys.add(node)
            node_match_keys[node] = mkeys
            node_bridge_keys[node] = bkeys
            for bk in bkeys:
                key_to_nodes.setdefault(bk, set()).add(node)

        tainted_nodes: set[str] = set()
        while True:
            prev_records = len(self._records)
            prev_tainted = len(tainted_nodes)
            excluded_now = {rec.key_normalized for rec in self._records.values()}

            queue: list[str] = []
            for node, mkeys in node_match_keys.items():
                if node not in tainted_nodes and (mkeys & excluded_now):
                    tainted_nodes.add(node)
                    queue.append(node)

            while queue:
                cur = queue.pop()
                self._taint_alias_node(cur, source_name="alias_closure")
                neighbors = set(self._alias_graph.get(cur, ()))
                for bk in node_bridge_keys.get(cur, ()):
                    neighbors.update(key_to_nodes.get(bk, ()))
                for nxt in neighbors:
                    if nxt not in tainted_nodes:
                        tainted_nodes.add(nxt)
                        queue.append(nxt)

            if len(self._records) == prev_records and len(tainted_nodes) == prev_tainted:
                break

        return len(self._records) - before

    def exclude_perceptual_near_duplicates(
        self,
        candidate_ids: Sequence[str],
        candidate_embeddings: Any,
        eval_embeddings: Any,
        *,
        cosine_threshold: float = 0.96,
        source_name: str = "dinov2_eval_fingerprints",
    ) -> list[str]:
        """Layer 4 fail-closed perceptual near-duplicate screening (DINOv2 CLS cosine >= threshold)."""
        thresh = float(cosine_threshold)
        if not (math.isfinite(thresh) and 0.0 < thresh <= 1.0):
            raise ValueError(f"cosine_threshold must satisfy 0.0 < threshold <= 1.0, got {cosine_threshold!r}")

        ev = np.asarray(eval_embeddings, dtype=np.float64)
        cand = np.asarray(candidate_embeddings, dtype=np.float64)

        if ev.ndim != 2 or ev.shape[0] == 0 or ev.shape[1] == 0:
            raise ValueError(f"eval_embeddings must be a non-empty 2D array (fail-closed), got shape {ev.shape}")
        if not np.isfinite(ev).all():
            raise ValueError("eval_embeddings contains non-finite (NaN/Inf) values")
        ev_norm = np.linalg.norm(ev, axis=1, keepdims=True)
        if np.any(ev_norm <= 1e-12):
            raise ValueError("eval_embeddings contains zero or degenerate L2-norm vector (<= 1e-12)")

        if len(candidate_ids) == 0:
            if cand.size != 0 or (cand.ndim == 2 and cand.shape[1] != ev.shape[1]) or cand.ndim > 2:
                raise ValueError(
                    f"candidate_embeddings shape {cand.shape} incompatible with empty candidate_ids and eval {ev.shape}"
                )
            return []

        if cand.ndim != 2 or cand.shape[1] != ev.shape[1]:
            raise ValueError(f"Embedding shape mismatch: cand={cand.shape}, eval={ev.shape}")
        if len(cand) != len(candidate_ids):
            raise ValueError("candidate_ids length must match candidate_embeddings")
        if not np.isfinite(cand).all():
            raise ValueError("candidate_embeddings contains non-finite (NaN/Inf) values")
        cand_norm = np.linalg.norm(cand, axis=1, keepdims=True)
        if np.any(cand_norm <= 1e-12):
            raise ValueError("candidate_embeddings contains zero or degenerate L2-norm vector (<= 1e-12)")

        cand_n = cand / cand_norm
        ev_n = ev / ev_norm
        max_sim = np.max(cand_n @ ev_n.T, axis=1)

        flagged: list[str] = []
        for cid, sim in zip(candidate_ids, max_sim):
            cid_str = str(cid).strip()
            if not cid_str:
                raise ValueError("candidate_ids must not contain empty identifiers")
            if float(sim) >= thresh:
                flagged.append(cid_str)
                self._add_key(
                    _candidate_cid_key(cid_str),
                    "candidate_id",
                    ExclusionLayer.PERCEPTUAL_NEAR_DUP,
                    source_name,
                    f"{cid_str}|cos={float(sim):.4f}",
                )
        return flagged

    def exclude_overlapping_session_windows(
        self,
        candidates: Sequence[TrajectoryCandidate],
    ) -> list[str]:
        """Flag candidates whose capture timestamp falls within `session_window_seconds` of any benchmark session."""
        if self.session_window_seconds <= 0 or not self._benchmark_epochs:
            return []
        flagged: list[str] = []
        for cand in candidates:
            epochs: list[int | float] = []
            epochs.extend(_parse_capture_epoch_seconds(cand.capture_timestamp_utc, allow_unix_epoch=True))
            for text in (
                cand.session_id,
                cand.recording_id,
                cand.canonical_id,
                cand.source_path,
                *cand.extra_identifiers,
                *cand.extra_paths,
            ):
                epochs.extend(_parse_capture_epoch_seconds(text, allow_unix_epoch=False))
            if not epochs:
                continue
            matched_src: str | None = None
            for ep in epochs:
                for bench_ep, src in self._benchmark_epochs:
                    if abs(float(ep) - float(bench_ep)) <= float(self.session_window_seconds):
                        matched_src = src
                        break
                if matched_src is not None:
                    break
            if matched_src is not None:
                flagged.append(cand.candidate_id)
                self._add_key(
                    _candidate_cid_key(cand.candidate_id),
                    "candidate_id",
                    ExclusionLayer.BENCHMARK_ID_OR_SESSION,
                    matched_src,
                    f"{cand.candidate_id}|window<={self.session_window_seconds}s",
                )
        return flagged

    @property
    def excluded_key_set(self) -> frozenset[str]:
        self.propagate_aliases()
        return frozenset(rec.key_normalized for rec in self._records.values())

    def check_text_excluded(self, *texts: str) -> tuple[bool, set[str]]:
        self.propagate_aliases()
        excl = self.excluded_key_set
        matched: set[str] = set()
        for text in texts:
            if not text:
                continue
            low = str(text).strip().lower()
            if "/" not in low and "\\" not in low and low in excl:
                matched.add(low)
            for _, knorm in extract_identity_keys(text):
                if knorm in excl:
                    matched.add(knorm)
        return bool(matched), matched

    def to_arrow_table(self) -> pa.Table:
        self.propagate_aliases()
        rows = [
            rec.to_dict()
            for rec in sorted(self._records.values(), key=lambda r: (r.key_normalized, r.layer))
        ]
        meta = {
            _METADATA_EPOCHS_KEY: json.dumps(self._benchmark_epochs).encode("utf-8"),
            _METADATA_WINDOW_KEY: str(self.session_window_seconds).encode("utf-8"),
        }
        schema = EXCLUSION_KEYS_ARROW_SCHEMA.with_metadata(meta)
        if not rows:
            return pa.Table.from_pylist([], schema=schema)
        return pa.Table.from_pylist(rows, schema=schema)

    @staticmethod
    def _companion_epochs_path(exclusion_parquet_path: Path) -> Path:
        if exclusion_parquet_path.name == "exclusion_keys.parquet":
            return exclusion_parquet_path.with_name(DecontaminationRegistry.BENCHMARK_EPOCHS_FILE)
        return exclusion_parquet_path.with_name(
            f"{exclusion_parquet_path.stem}.benchmark_epochs.parquet"
        )

    def write_parquet(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(self.to_arrow_table(), out)
        epoch_rows = [
            {"epoch_seconds": float(ep), "source_name": str(src)}
            for ep, src in self._benchmark_epochs
        ]
        epochs_table = pa.Table.from_pylist(epoch_rows, schema=BENCHMARK_EPOCHS_ARROW_SCHEMA)
        pq.write_table(epochs_table, self._companion_epochs_path(out))
        return out

    def load_parquet(self, path: str | Path) -> int:
        """Load a pre-compiled exclusion_keys.parquet and its persisted benchmark epochs."""
        p = Path(path)
        if p.is_dir():
            p = p / "exclusion_keys.parquet"
        if not p.is_file():
            raise FileNotFoundError(f"Exclusion registry parquet missing (fail-closed): {p}")
        table = pq.read_table(p)
        if table.num_rows <= 0:
            raise RuntimeError(f"Exclusion registry parquet is empty (0 rows, fail-closed): {p}")

        before = len(self._records)
        for row in table.to_pylist():
            self._add_key(
                str(row["key_normalized"]),
                str(row["key_type"]),
                str(row["layer"]),
                str(row["source_name"]),
                str(row["raw_value"]),
            )
            kn = str(row["key_normalized"])
            if kn.startswith("dt|"):
                parts = kn.split("|")
                if len(parts) == 3:
                    try:
                        dt = datetime.strptime(parts[1] + parts[2], "%Y%m%d%H%M%S").replace(
                            tzinfo=timezone.utc
                        )
                        self._add_benchmark_epoch(dt.timestamp(), str(row["source_name"]))
                    except ValueError:
                        pass

        # Restore persisted _benchmark_epochs from companion parquet and/or schema metadata
        for ep_candidate in (
            self._companion_epochs_path(p),
            p.parent / self.BENCHMARK_EPOCHS_FILE,
        ):
            if ep_candidate.is_file():
                for erow in pq.read_table(ep_candidate).to_pylist():
                    self._add_benchmark_epoch(float(erow["epoch_seconds"]), str(erow["source_name"]))
                break

        meta = table.schema.metadata or {}
        if _METADATA_EPOCHS_KEY in meta:
            try:
                for ep, src in json.loads(meta[_METADATA_EPOCHS_KEY].decode("utf-8")):
                    self._add_benchmark_epoch(float(ep), str(src))
            except (ValueError, TypeError):
                pass
        if self.session_window_seconds == 0 and _METADATA_WINDOW_KEY in meta:
            try:
                saved_win = int(meta[_METADATA_WINDOW_KEY].decode("utf-8"))
                if saved_win > 0:
                    self.session_window_seconds = saved_win
            except ValueError:
                pass

        return len(self._records) - before

    @classmethod
    def from_parquet(
        cls,
        path: str | Path,
        *,
        session_window_seconds: int = 0,
    ) -> DecontaminationRegistry:
        reg = cls(session_window_seconds=session_window_seconds)
        reg.load_parquet(path)
        if session_window_seconds > 0:
            reg.session_window_seconds = int(session_window_seconds)
        return reg


class DecontaminationTable:
    """Parquet + DuckDB/SQLite declarative anti-join engine for trajectory decontamination."""

    CANDIDATES_FILE = "candidates.parquet"
    CANDIDATE_KEYS_FILE = "candidate_extracted_keys.parquet"
    EXCLUSION_FILE = "exclusion_keys.parquet"

    def __init__(
        self,
        root: str | Path,
        *,
        prefer_duckdb: bool = True,
        require_session_metadata: bool = True,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.use_duckdb = bool(prefer_duckdb and duckdb is not None)
        self.require_session_metadata = bool(require_session_metadata)
        self._cached_candidates: tuple[TrajectoryCandidate, ...] | None = None

    @property
    def backend_name(self) -> str:
        return "duckdb" if self.use_duckdb else "sqlite_pyarrow"

    @property
    def candidates_parquet_path(self) -> Path:
        return self.root / self.CANDIDATES_FILE

    @property
    def candidate_keys_parquet_path(self) -> Path:
        return self.root / self.CANDIDATE_KEYS_FILE

    @property
    def exclusion_parquet_path(self) -> Path:
        return self.root / self.EXCLUSION_FILE

    def _load_candidates_for_window_check(self) -> list[TrajectoryCandidate]:
        if self._cached_candidates is not None:
            return list(self._cached_candidates)
        if not self.candidates_parquet_path.is_file():
            return []
        rows = pq.read_table(self.candidates_parquet_path).to_pylist()
        extra_dt_by_cid: dict[str, list[str]] = {}
        if self.candidate_keys_parquet_path.is_file():
            for krow in pq.read_table(self.candidate_keys_parquet_path).to_pylist():
                kn = str(krow["key_normalized"])
                if kn.startswith("dt|"):
                    parts = kn.split("|")
                    if len(parts) == 3:
                        extra_dt_by_cid.setdefault(str(krow["candidate_id"]), []).append(
                            f"{parts[1]}_{parts[2]}"
                        )
        out: list[TrajectoryCandidate] = []
        for r in rows:
            cid = str(r["candidate_id"])
            out.append(
                TrajectoryCandidate(
                    candidate_id=cid,
                    recording_id=str(r.get("recording_id") or ""),
                    session_id=str(r.get("session_id") or ""),
                    canonical_id=str(r.get("canonical_id") or ""),
                    source_path=str(r.get("source_path") or ""),
                    capture_timestamp_utc=str(r.get("capture_timestamp_utc") or ""),
                    is_held_out_split=bool(r.get("is_held_out_split", False)),
                    extra_identifiers=tuple(extra_dt_by_cid.get(cid, ())),
                )
            )
        return out

    def write_candidates(
        self,
        candidates: Sequence[TrajectoryCandidate],
        *,
        registry: DecontaminationRegistry | None = None,
    ) -> Path:
        self._cached_candidates = tuple(candidates)
        if registry is not None:
            flagged = registry.exclude_overlapping_session_windows(candidates)
            if flagged and self.exclusion_parquet_path.is_file():
                registry.write_parquet(self.exclusion_parquet_path)
        elif self.exclusion_parquet_path.is_file() and pq.read_metadata(self.exclusion_parquet_path).num_rows > 0:
            disk_reg = DecontaminationRegistry.from_parquet(self.exclusion_parquet_path)
            flagged = disk_reg.exclude_overlapping_session_windows(candidates)
            if flagged:
                disk_reg.write_parquet(self.exclusion_parquet_path)

        table = pa.Table.from_pylist(
            [c.to_dict() for c in candidates], schema=CANDIDATES_ARROW_SCHEMA
        )
        pq.write_table(table, self.candidates_parquet_path)

        key_rows: list[dict[str, str]] = []
        for rec in candidates:
            seen: set[str] = {_candidate_cid_key(rec.candidate_id)}
            for alias_cid in rec.candidate_id_aliases:
                seen.add(_candidate_cid_key(alias_cid))

            # Direct identifier fields
            for field_val in (
                rec.candidate_id,
                rec.recording_id,
                rec.session_id,
                rec.canonical_id,
                *rec.extra_identifiers,
            ):
                if not field_val:
                    continue
                s = field_val.strip()
                low = s.lower()
                if "/" in low or "\\" in low:
                    for _, knorm in _extract_path_identity_keys(s):
                        seen.add(knorm)
                else:
                    if low and low not in GENERIC_STEMS and Path(low).stem not in GENERIC_STEMS:
                        seen.add(low)
                    for _, knorm in extract_identity_keys(s):
                        seen.add(knorm)

            # Path fields (never emit bare generic filenames like left_camera.mp4)
            for path_val in (rec.source_path, *rec.extra_paths):
                if not path_val:
                    continue
                for _, knorm in _extract_path_identity_keys(path_val):
                    seen.add(knorm)

            # Dedicated timestamp field (supports ISO-8601 + timezone + Unix s/ms/ns)
            if rec.capture_timestamp_utc:
                ts_str = rec.capture_timestamp_utc.strip()
                for ep in _parse_capture_epoch_seconds(ts_str, allow_unix_epoch=True):
                    try:
                        utc_dt = datetime.fromtimestamp(float(ep), tz=timezone.utc)
                        seen.add(f"dt|{utc_dt:%Y%m%d}|{utc_dt:%H%M%S}")
                    except (OverflowError, OSError, ValueError):
                        pass
                for _, knorm in _extract_regex_tokens(ts_str.lower()):
                    seen.add(knorm)

            for knorm in sorted(seen):
                key_rows.append({"candidate_id": rec.candidate_id, "key_normalized": knorm})

        pq.write_table(
            pa.Table.from_pylist(key_rows, schema=CANDIDATE_KEYS_ARROW_SCHEMA),
            self.candidate_keys_parquet_path,
        )
        return self.candidates_parquet_path

    def write_exclusion_registry(self, registry: DecontaminationRegistry) -> Path:
        if self.candidates_parquet_path.is_file():
            existing_candidates = self._load_candidates_for_window_check()
            if existing_candidates:
                registry.exclude_overlapping_session_windows(existing_candidates)
        return registry.write_parquet(self.exclusion_parquet_path)

    def _require_nonempty_exclusions(self) -> None:
        if not self.candidates_parquet_path.is_file():
            raise FileNotFoundError(f"Candidates parquet missing: {self.candidates_parquet_path}")
        if not self.exclusion_parquet_path.is_file():
            raise FileNotFoundError(
                f"Exclusion registry parquet missing (fail-closed): {self.exclusion_parquet_path}"
            )
        if pq.read_metadata(self.exclusion_parquet_path).num_rows <= 0:
            raise RuntimeError(
                f"Exclusion registry parquet is empty (0 rows, fail-closed): {self.exclusion_parquet_path}"
            )

    def _metadata_filter_sql(self) -> str:
        if not self.require_session_metadata:
            return ""
        return "AND trim(coalesce(c.recording_id, '')) != '' AND trim(coalesce(c.session_id, '')) != ''"

    def query_clean_candidates(self, *, require_exclusion_table: bool = True) -> pa.Table:
        """Return all candidates surviving the four-layer benchmark anti-join."""
        if not self.candidates_parquet_path.is_file():
            raise FileNotFoundError(f"Candidates parquet missing: {self.candidates_parquet_path}")
        if require_exclusion_table:
            self._require_nonempty_exclusions()
        meta_clause = self._metadata_filter_sql()
        sql = f"""
        SELECT c.*
        FROM candidates c
        WHERE c.is_held_out_split = FALSE
          {meta_clause}
          AND NOT EXISTS (
              SELECT 1
              FROM candidate_extracted_keys ck
              JOIN exclusion_keys e ON ck.key_normalized = e.key_normalized
              WHERE ck.candidate_id = c.candidate_id
          )
        ORDER BY c.candidate_id
        """
        return self._query_duckdb(sql) if self.use_duckdb else self._query_sqlite(sql)

    def audit_excluded_candidates(self) -> list[dict[str, Any]]:
        """Return every excluded candidate and the exact layer/key that rejected it."""
        self._require_nonempty_exclusions()
        incomplete_cond = (
            "(trim(coalesce(c.recording_id, '')) = '' OR trim(coalesce(c.session_id, '')) = '')"
            if self.require_session_metadata
            else "FALSE"
        )
        sql = f"""
        SELECT DISTINCT
            c.candidate_id,
            c.recording_id,
            c.session_id,
            c.is_held_out_split,
            CASE
                WHEN e.layer IS NOT NULL THEN e.layer
                WHEN c.is_held_out_split = TRUE THEN '{ExclusionLayer.OFFICIAL_SPLIT_OR_METADATA.value}'
                ELSE '{ExclusionLayer.OFFICIAL_SPLIT_OR_METADATA.value}'
            END AS matched_layer,
            CASE
                WHEN e.key_normalized IS NOT NULL THEN e.key_normalized
                WHEN c.is_held_out_split = TRUE THEN 'is_held_out_split=true'
                ELSE 'incomplete_session_metadata'
            END AS matched_key
        FROM candidates c
        LEFT JOIN candidate_extracted_keys ck ON ck.candidate_id = c.candidate_id
        LEFT JOIN exclusion_keys e ON e.key_normalized = ck.key_normalized
        WHERE c.is_held_out_split = TRUE
           OR {incomplete_cond}
           OR e.key_normalized IS NOT NULL
        ORDER BY c.candidate_id, matched_layer, matched_key
        """
        table = (
            self._query_duckdb(sql)
            if self.use_duckdb
            else self._query_sqlite(sql, output_schema=None)
        )
        return table.to_pylist()

    def _query_duckdb(self, sql: str) -> pa.Table:
        assert duckdb is not None
        con = duckdb.connect(":memory:")
        try:
            con.execute(
                f"CREATE VIEW candidates AS SELECT * FROM read_parquet('{self.candidates_parquet_path.as_posix()}')"
            )
            con.execute(
                f"CREATE VIEW candidate_extracted_keys AS SELECT * FROM read_parquet('{self.candidate_keys_parquet_path.as_posix()}')"
            )
            if self.exclusion_parquet_path.is_file():
                con.execute(
                    f"CREATE VIEW exclusion_keys AS SELECT * FROM read_parquet('{self.exclusion_parquet_path.as_posix()}')"
                )
            else:
                con.register(
                    "exclusion_keys", pa.Table.from_pylist([], schema=EXCLUSION_KEYS_ARROW_SCHEMA)
                )
            return con.execute(sql).fetch_arrow_table()
        finally:
            con.close()

    def _query_sqlite(
        self,
        sql: str,
        output_schema: pa.Schema | None = CANDIDATES_ARROW_SCHEMA,
    ) -> pa.Table:
        import pyarrow.compute as pc

        c_table = pq.read_table(self.candidates_parquet_path)
        e_table = (
            pq.read_table(self.exclusion_parquet_path)
            if self.exclusion_parquet_path.is_file()
            else pa.Table.from_pylist([], schema=EXCLUSION_KEYS_ARROW_SCHEMA)
        )
        ck_raw = pq.read_table(self.candidate_keys_parquet_path)
        if e_table.num_rows > 0 and ck_raw.num_rows > 0:
            ck_table = ck_raw.filter(
                pc.is_in(ck_raw["key_normalized"], value_set=e_table["key_normalized"])
            )
        else:
            ck_table = pa.Table.from_pylist([], schema=CANDIDATE_KEYS_ARROW_SCHEMA)

        con = sqlite3.connect(":memory:")
        con.row_factory = sqlite3.Row
        try:
            self._load_arrow_into_sqlite(con, "candidates", c_table)
            self._load_arrow_into_sqlite(con, "candidate_extracted_keys", ck_table)
            self._load_arrow_into_sqlite(con, "exclusion_keys", e_table)
            con.execute("CREATE INDEX idx_ck_cid ON candidate_extracted_keys(candidate_id)")
            con.execute("CREATE INDEX idx_ck_key ON candidate_extracted_keys(key_normalized)")
            con.execute("CREATE INDEX idx_excl_key ON exclusion_keys(key_normalized)")
            rows = [dict(r) for r in con.execute(sql).fetchall()]
            if output_schema is not None:
                bool_cols = {f.name for f in output_schema if pa.types.is_boolean(f.type)}
                for row in rows:
                    for col in bool_cols:
                        if col in row and row[col] is not None:
                            row[col] = bool(row[col])
                return pa.Table.from_pylist(rows, schema=output_schema)
            return pa.Table.from_pylist(rows)
        finally:
            con.close()

    @staticmethod
    def _load_arrow_into_sqlite(con: sqlite3.Connection, table_name: str, table: pa.Table) -> None:
        col_defs = []
        for field_obj in table.schema:
            t = field_obj.type
            if pa.types.is_integer(t) or pa.types.is_boolean(t):
                sql_t = "INTEGER"
            elif pa.types.is_floating(t):
                sql_t = "REAL"
            else:
                sql_t = "TEXT"
            col_defs.append(f'"{field_obj.name}" {sql_t}')
        con.execute(f'CREATE TABLE "{table_name}" ({", ".join(col_defs)})')
        if table.num_rows == 0:
            return
        cols = table.column_names
        placeholders = ", ".join(["?"] * len(cols))
        py_cols = [table.column(c).to_pylist() for c in cols]
        rows = [
            tuple(int(v) if isinstance(v, bool) else v for v in row)
            for row in zip(*py_cols)
        ]
        quoted_cols = ", ".join('"' + str(c) + '"' for c in cols)
        con.executemany(f'INSERT INTO "{table_name}" ({quoted_cols}) VALUES ({placeholders})', rows)


def load_eval_embeddings(path: str | Path) -> np.ndarray:
    """Load 2D benchmark DINOv2 fingerprint matrix from .npy, .npz, .json, .jsonl, or .parquet."""
    epath = Path(path).expanduser().resolve()
    if not epath.is_file():
        raise FileNotFoundError(f"Eval embeddings file missing (fail-closed): {epath}")
    suffix = epath.suffix.lower()
    if suffix == ".npy":
        arr = np.load(epath, allow_pickle=False)
        return np.asarray(arr, dtype=np.float64)
    if suffix == ".npz":
        with np.load(epath, allow_pickle=False) as archive:
            for key in ("embeddings", "eval_embeddings", "vectors", "features", "dinov2"):
                if key in archive:
                    return np.asarray(archive[key], dtype=np.float64)
            if len(archive.files) == 1:
                return np.asarray(archive[archive.files[0]], dtype=np.float64)
            raise ValueError(f"NPZ eval embeddings missing 'embeddings' array: {epath}")
    if suffix == ".parquet":
        table = pq.read_table(epath)
        for col in ("embedding", "embeddings", "vector", "dinov2", "features"):
            if col in table.column_names:
                return np.asarray(table.column(col).to_pylist(), dtype=np.float64)
        raise ValueError(f"Parquet eval embeddings missing 'embedding' column: {epath}")
    raw = epath.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Eval embeddings file is empty (fail-closed): {epath}")
    if suffix == ".jsonl":
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        vecs = []
        for r in rows:
            if isinstance(r, list):
                vecs.append(r)
            elif isinstance(r, dict):
                v = r.get("embedding") or r.get("vector") or r.get("dinov2")
                if v is None:
                    raise ValueError(f"JSONL row missing 'embedding': {epath}")
                vecs.append(v)
        return np.asarray(vecs, dtype=np.float64)
    parsed = json.loads(raw)
    if isinstance(parsed, dict):
        if "embeddings" in parsed:
            return np.asarray(parsed["embeddings"], dtype=np.float64)
        return np.asarray(list(parsed.values()), dtype=np.float64)
    if isinstance(parsed, list):
        if parsed and isinstance(parsed[0], dict):
            return np.asarray(
                [r.get("embedding") or r.get("vector") or r.get("dinov2") for r in parsed],
                dtype=np.float64,
            )
        return np.asarray(parsed, dtype=np.float64)
    raise ValueError(f"Unsupported eval embeddings format: {epath}")


def load_candidate_embeddings(path: str | Path) -> tuple[list[str] | None, np.ndarray]:
    """Load `(candidate_ids | None, embeddings)` from .npy, .npz, .json, .jsonl, or .parquet."""
    cpath = Path(path).expanduser().resolve()
    if not cpath.is_file():
        raise FileNotFoundError(f"Candidate embeddings file missing (fail-closed): {cpath}")
    suffix = cpath.suffix.lower()
    if suffix == ".npy":
        arr = np.load(cpath, allow_pickle=False)
        return None, np.asarray(arr, dtype=np.float64)
    if suffix == ".npz":
        with np.load(cpath, allow_pickle=False) as archive:
            emb_arr = None
            for key in ("embeddings", "candidate_embeddings", "vectors", "features", "dinov2"):
                if key in archive:
                    emb_arr = np.asarray(archive[key], dtype=np.float64)
                    break
            if emb_arr is None:
                raise ValueError(f"NPZ candidate embeddings missing 'embeddings' array: {cpath}")
            ids_list: list[str] | None = None
            for id_key in ("ids", "candidate_ids", "trajectory_ids", "keys"):
                if id_key in archive:
                    ids_list = [str(x) for x in archive[id_key].tolist()]
                    break
            return ids_list, emb_arr
    if suffix == ".parquet":
        table = pq.read_table(cpath)
        emb_col = next(
            (c for c in ("embedding", "embeddings", "vector", "dinov2", "features") if c in table.column_names),
            None,
        )
        if emb_col is None:
            raise ValueError(f"Parquet candidate embeddings missing 'embedding' column: {cpath}")
        id_col = next(
            (c for c in ("candidate_id", "trajectory_id", "id", "recording_id") if c in table.column_names),
            None,
        )
        ids = [str(x) for x in table.column(id_col).to_pylist()] if id_col else None
        return ids, np.asarray(table.column(emb_col).to_pylist(), dtype=np.float64)

    raw = cpath.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Candidate embeddings file is empty (fail-closed): {cpath}")
    if suffix == ".jsonl":
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        ids_out: list[str] = []
        vecs_out: list[Any] = []
        for r in rows:
            if not isinstance(r, dict):
                raise ValueError(f"JSONL candidate embeddings rows must be objects: {cpath}")
            cid = r.get("candidate_id") or r.get("trajectory_id") or r.get("id")
            vec = r.get("embedding") or r.get("vector") or r.get("dinov2")
            if cid is None or vec is None:
                raise ValueError(f"JSONL candidate embedding row missing id or embedding: {cpath}")
            ids_out.append(str(cid))
            vecs_out.append(vec)
        return ids_out, np.asarray(vecs_out, dtype=np.float64)

    parsed = json.loads(raw)
    if isinstance(parsed, dict):
        if "embeddings" in parsed and ("ids" in parsed or "candidate_ids" in parsed):
            raw_ids = parsed.get("ids") if "ids" in parsed else parsed.get("candidate_ids")
            return [str(x) for x in raw_ids], np.asarray(parsed["embeddings"], dtype=np.float64)
        return [str(k) for k in parsed.keys()], np.asarray(list(parsed.values()), dtype=np.float64)
    if isinstance(parsed, list):
        if parsed and isinstance(parsed[0], dict):
            ids_out = []
            vecs_out = []
            for r in parsed:
                cid = r.get("candidate_id") or r.get("trajectory_id") or r.get("id")
                vec = r.get("embedding") or r.get("vector") or r.get("dinov2")
                if cid is None or vec is None:
                    raise ValueError(f"JSON candidate embedding item missing id or embedding: {cpath}")
                ids_out.append(str(cid))
                vecs_out.append(vec)
            return ids_out, np.asarray(vecs_out, dtype=np.float64)
        return None, np.asarray(parsed, dtype=np.float64)
    raise ValueError(f"Unsupported candidate embeddings format: {cpath}")


def audit_wmdata_package(
    package_root: str | Path,
    registry: DecontaminationRegistry,
    *,
    work_dir: str | Path,
    require_session_metadata: bool = True,
    eval_embeddings: Any | None = None,
    candidate_embeddings: Any | None = None,
    candidate_embedding_ids: Sequence[str] | None = None,
    cosine_threshold: float = 0.96,
) -> dict[str, Any]:
    """Audit all trajectories in a published WMData Core 1.0 package against a benchmark registry."""
    root = Path(package_root).resolve()
    manifest = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    dataset_id = str(manifest["dataset_id"])

    trajectories = sorted(
        pq.read_table(root / "meta/trajectories.parquet").to_pylist(),
        key=lambda r: int(r["trajectory_index"]),
    )
    streams = pq.read_table(root / "meta/streams.parquet").to_pylist()
    provenance = pq.read_table(root / "meta/provenance.parquet").to_pylist()
    extents = pq.read_table(root / "meta/extents.parquet").to_pylist()
    files = pq.read_table(root / "meta/files.parquet").to_pylist()

    provenance_by_id: dict[str, dict[str, Any]] = {
        str(p["provenance_id"]): p for p in provenance if p.get("provenance_id") is not None
    }
    files_by_id: dict[str, dict[str, Any]] = {
        str(f["file_id"]): f for f in files if f.get("file_id") is not None
    }
    streams_by_traj: dict[int, list[dict[str, Any]]] = {}
    for s in streams:
        streams_by_traj.setdefault(int(s["trajectory_index"]), []).append(s)

    extents_by_stream: dict[str, list[dict[str, Any]]] = {}
    for ext in extents:
        extents_by_stream.setdefault(str(ext["stream_id"]), []).append(ext)

    candidates: list[TrajectoryCandidate] = []
    alias_to_candidate_id: dict[str, str] = {}

    for row in trajectories:
        t_idx = int(row["trajectory_index"])
        tid = str(row["trajectory_id"] or "").strip()
        source_rec_id = str(row.get("source_recording_id") or "").strip()
        parent_rec_id = str(row.get("parent_recording_id") or "").strip()
        part_group_id = str(row.get("participant_group_id") or "").strip()
        explicit_sess_id = str(row.get("session_id") or "").strip()

        # Fail-closed session metadata resolution: NEVER substitute dataset_id!
        session_id = parent_rec_id or part_group_id or source_rec_id or explicit_sess_id or ""
        recording_id = source_rec_id or tid
        cand_id = f"{dataset_id}:{t_idx}:{tid}"

        traj_extra_ids: list[str] = []
        for val in (tid, source_rec_id, parent_rec_id, part_group_id, explicit_sess_id):
            if val and val not in traj_extra_ids:
                traj_extra_ids.append(val)

        traj_paths: list[str] = []
        seen_prov_ids: set[str] = set()
        seen_file_ids: set[str] = set()

        for s in streams_by_traj.get(t_idx, ()):
            prov_id = str(s.get("provenance_id") or "")
            if prov_id and prov_id not in seen_prov_ids:
                seen_prov_ids.add(prov_id)
                prov = provenance_by_id.get(prov_id)
                if prov is not None:
                    for ref in prov.get("source_refs") or []:
                        if not isinstance(ref, dict):
                            continue
                        if str(ref.get("kind") or "") == "wmdata_stream":
                            continue
                        for id_k in ("object_id", "recording_id", "source_id", "session_id"):
                            v = str(ref.get(id_k) or "").strip()
                            if not v:
                                continue
                            if "/" in v or "\\" in v:
                                if v not in traj_paths:
                                    traj_paths.append(v)
                            elif v.lower() not in _GENERIC_PATH_SEGMENTS and v not in traj_extra_ids:
                                traj_extra_ids.append(v)
                        for path_k in ("uri", "path", "file_path", "video_path", "source_path"):
                            pv = str(ref.get(path_k) or "").strip()
                            if pv and pv not in traj_paths:
                                traj_paths.append(pv)
                        chk = str(ref.get("checksum") or "").strip()
                        if chk:
                            raw_chk = chk.split(":", 1)[-1] if ":" in chk else chk
                            if len(raw_chk) >= 16 and raw_chk not in traj_extra_ids:
                                traj_extra_ids.append(raw_chk)

            for ext in extents_by_stream.get(str(s["stream_id"]), ()):
                fid = str(ext.get("file_id") or "")
                if fid and fid not in seen_file_ids:
                    seen_file_ids.add(fid)
                    f_row = files_by_id.get(fid)
                    if f_row is not None:
                        rel_path = str(f_row.get("relative_path") or "").strip()
                        if rel_path and rel_path not in traj_paths:
                            traj_paths.append(rel_path)

        capture_ts = ""
        for rkey, rval in row.items():
            if _is_timestamp_field_name(rkey) and rval is not None and str(rval).strip():
                capture_ts = str(rval).strip()
                break

        cid_aliases = tuple(x for x in (tid, source_rec_id, str(t_idx)) if x)
        for al in (cand_id, *cid_aliases):
            alias_to_candidate_id.setdefault(al, cand_id)

        candidates.append(
            TrajectoryCandidate(
                candidate_id=cand_id,
                recording_id=recording_id,
                session_id=session_id,
                canonical_id=tid,
                source_path=traj_paths[0] if traj_paths else "",
                capture_timestamp_utc=capture_ts,
                is_held_out_split=bool(row.get("is_held_out_split", False)),
                extra_identifiers=tuple(traj_extra_ids),
                extra_paths=tuple(traj_paths),
                candidate_id_aliases=cid_aliases,
            )
        )

    if (eval_embeddings is None) != (candidate_embeddings is None):
        raise ValueError(
            "Both eval_embeddings and candidate_embeddings must be provided together (fail-closed)"
        )
    if eval_embeddings is not None and candidate_embeddings is not None:
        cand_arr = np.asarray(candidate_embeddings, dtype=np.float64)
        if candidate_embedding_ids is None:
            if len(cand_arr) != len(candidates):
                raise ValueError(
                    f"Unlabeled candidate_embeddings length ({len(cand_arr)}) must equal package trajectory count ({len(candidates)})"
                )
            resolved_ids = [c.candidate_id for c in candidates]
        else:
            resolved_ids = [
                alias_to_candidate_id.get(str(raw_id).strip(), str(raw_id).strip())
                for raw_id in candidate_embedding_ids
            ]
        registry.exclude_perceptual_near_duplicates(
            resolved_ids,
            cand_arr,
            eval_embeddings,
            cosine_threshold=cosine_threshold,
        )

    engine = DecontaminationTable(work_dir, require_session_metadata=require_session_metadata)
    engine.write_candidates(candidates, registry=registry)
    engine.write_exclusion_registry(registry)
    clean = engine.query_clean_candidates()
    excluded = engine.audit_excluded_candidates()
    return {
        "dataset_id": dataset_id,
        "dataset_version": manifest.get("dataset_version"),
        "total_trajectories": len(candidates),
        "clean_trajectories": clean.num_rows,
        "clean_candidate_ids": clean.column("candidate_id").to_pylist(),
        "excluded_matches": excluded,
    }
