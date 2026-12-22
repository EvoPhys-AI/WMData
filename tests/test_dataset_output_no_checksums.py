"""Existing payloads must never trigger a hash under the processing policy."""

import os

import pytest

from wmdata_standard.dataset_output import _link_or_copy


def test_existing_payload_without_checksum_pass(tmp_path, monkeypatch):
    source, target = tmp_path / "source", tmp_path / "target"
    source.write_bytes(b"same bytes")
    monkeypatch.setattr(
        "wmdata_standard.dataset_output._checksum",
        lambda *a: pytest.fail("unexpected payload checksum"),
    )
    _link_or_copy(source, target, verify_existing=False)
    assert os.path.samefile(source, target)
    _link_or_copy(source, target, verify_existing=False)
    target.unlink()
    target.write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="conflicting existing payload"):
        _link_or_copy(source, target, verify_existing=False)
