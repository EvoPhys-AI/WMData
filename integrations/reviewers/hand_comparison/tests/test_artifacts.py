from __future__ import annotations

import stat
from pathlib import Path

from wmdata_hand_review.artifacts import atomic_write_json, atomic_write_text


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_atomic_writes_create_world_readable_artifacts(tmp_path: Path) -> None:
    text_path = tmp_path / "index.html"
    json_path = tmp_path / "data.json"

    atomic_write_text(text_path, "报告")
    atomic_write_json(json_path, {"状态": "完成"})

    assert _mode(text_path) == 0o644
    assert _mode(json_path) == 0o644


def test_atomic_writes_preserve_existing_stricter_modes(tmp_path: Path) -> None:
    text_path = tmp_path / "index.html"
    json_path = tmp_path / "data.json"
    text_path.write_text("旧报告", encoding="utf-8")
    json_path.write_text("{}\n", encoding="utf-8")
    text_path.chmod(0o600)
    json_path.chmod(0o640)

    atomic_write_text(text_path, "新报告")
    atomic_write_json(json_path, {"状态": "完成"})

    assert _mode(text_path) == 0o600
    assert _mode(json_path) == 0o640
    assert text_path.read_text(encoding="utf-8") == "新报告"
    assert '"状态": "完成"' in json_path.read_text(encoding="utf-8")
