from __future__ import annotations

import hashlib
import json
import os
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.request import url2pathname

import pytest
from wmdata_hand_review.collection import build_collection_report


class _PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hidden_depth = 0
        self.visible: list[str] = []
        self.references: list[str] = []
        self.ids: list[str] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        if tag in {"script", "style"}:
            self.hidden_depth += 1
        for name, value in attrs:
            if value is None:
                continue
            if name in {"alt", "aria-label", "title"}:
                self.visible.append(value)
            if name in {"href", "src"}:
                self.references.append(value)
            if name == "id":
                self.ids.append(value)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"}:
            self.hidden_depth -= 1

    def handle_data(self, data: str) -> None:
        if self.hidden_depth == 0 and data.strip():
            self.visible.append(data.strip())


def _write_manifest(path: Path, items: list[dict], *, version: int = 1) -> None:
    path.write_text(
        json.dumps(
            {
                "format_version": version,
                "title": "十条数据统一评测",
                "items": items,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _assert_local_references_exist(index: Path, parser: _PageParser) -> None:
    for reference in parser.references:
        parsed = urlparse(reference)
        assert not parsed.scheme
        assert not parsed.netloc
        assert not reference.startswith("/")
        if reference.startswith("#"):
            assert reference[1:] in parser.ids
            continue
        target_url = urljoin(index.as_uri(), reference)
        target = Path(url2pathname(urlparse(target_url).path))
        assert target.is_file(), reference


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(value for value in root.rglob("*") if value.is_file()):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def test_collection_report_inlines_ordered_bundles_in_one_chinese_page(
    tmp_path: Path,
    make_review_bundle,
    assert_chinese_only,
) -> None:
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    first_path = "第一条 data #?%"
    second_path = "第二条"
    make_review_bundle(
        reviews / first_path,
        trajectory_id="trajectory-0",
        sample_count=11,
        metric_value=11,
        overlay_path="overlays/片段 #1.mp4",
    )
    make_review_bundle(
        reviews / second_path,
        trajectory_id="trajectory-0",
        sample_count=37,
        metric_value=37,
    )
    manifest = tmp_path / "collection.json"
    _write_manifest(
        manifest,
        [
            {"id": "second", "label": "第二条", "review_path": second_path},
            {"id": "first", "label": "第一条", "review_path": first_path},
        ],
    )
    bundle_digests = {
        path: _tree_digest(reviews / path) for path in (first_path, second_path)
    }

    index = build_collection_report(manifest_path=manifest, output_root=reviews)
    first_page = index.read_bytes()
    first_data = (reviews / "report" / "data.json").read_bytes()
    first_receipt = (reviews / "report" / "receipt.json").read_bytes()
    page = first_page.decode()
    assert page.count("<html") == 1
    assert '<html lang="zh-CN">' in page
    assert "<iframe" not in page
    assert page.index("第二条") < page.index("第一条")
    assert "11.0 mm" in page
    assert "37.0 mm" in page
    assert "24.0 mm" not in page
    assert page.count("轨迹 00000") == 2
    assert "sample-1" not in page
    assert "investigate-high-error" not in page
    assert "data%20%23%3F%25" in page
    assert "可比较帧 / 派生手部 有效" in page
    assert "同时有效" not in page

    parser = _PageParser()
    parser.feed(page)
    assert_chinese_only(
        parser.visible,
        allowed={"trajectory-0", "second", "first"},
    )
    _assert_local_references_exist(index, parser)

    data = json.loads((reviews / "report" / "data.json").read_text(encoding="utf-8"))
    assert [item["id"] for item in data["items"]] == ["second", "first"]
    assert data["item_count"] == 2
    assert data["trajectory_count"] == 2
    assert data["sample_count"] == 48
    assert data["counts"] == {
        "candidate_valid": 48,
        "baseline_aligned": 46,
        "comparable": 46,
    }
    assert data["alignment"]["max_interpolation_gap_ms"] == 25.0
    assert data["items"][0]["counts"]["candidate_valid"] == 37
    assert data["items"][1]["counts"]["comparable"] == 10
    assert data["items"][0]["metrics"]["wrist_distance_mm"]["p50"] == 37
    assert data["items"][1]["metrics"]["wrist_distance_mm"]["p50"] == 11
    assert str(tmp_path) not in json.dumps(data)
    receipt = json.loads(
        (reviews / "report" / "receipt.json").read_text(encoding="utf-8")
    )
    assert receipt["alignment"]["max_nearest_delta_ms"] == 10.0
    assert {
        path: _tree_digest(reviews / path) for path in (first_path, second_path)
    } == bundle_digests

    build_collection_report(manifest_path=manifest, output_root=reviews)
    assert index.read_bytes() == first_page
    assert (reviews / "report" / "data.json").read_bytes() == first_data
    assert (reviews / "report" / "receipt.json").read_bytes() == first_receipt
    assert {
        path: _tree_digest(reviews / path) for path in (first_path, second_path)
    } == bundle_digests


def test_collection_report_handles_ten_bundles_with_duplicate_trajectory_indices(
    tmp_path: Path,
    make_review_bundle,
) -> None:
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    items = []
    for index in range(10):
        item_id = f"item-{index:02d}"
        make_review_bundle(
            reviews / item_id,
            trajectory_id="same-trajectory-id",
            sample_count=index + 1,
            metric_value=index + 1,
        )
        items.append(
            {
                "id": item_id,
                "label": f"数据 {index + 1:02d}",
                "review_path": item_id,
            }
        )
    manifest = tmp_path / "collection.json"
    _write_manifest(manifest, list(reversed(items)))

    index = build_collection_report(manifest_path=manifest, output_root=reviews)
    page = index.read_text(encoding="utf-8")
    parser = _PageParser()
    parser.feed(page)
    assert page.count("class='dataset-card'") == 10
    assert page.count("轨迹 00000") == 10
    assert [value for value in parser.ids if value.startswith("item-")] == [
        item["id"] for item in reversed(items)
    ]
    for item in items:
        prefix = f"../{item['review_path']}/"
        assert f"{prefix}figures/trajectory-00000/motion-orthogonal.svg" in page
        assert f"{prefix}overlays/sample.mp4" in page
    data = json.loads((reviews / "report" / "data.json").read_text(encoding="utf-8"))
    assert data["item_count"] == 10
    assert data["trajectory_count"] == 10
    assert data["sample_count"] == 55
    _assert_local_references_exist(index, parser)


@pytest.mark.parametrize(
    "review_path",
    ["", ".", "../escape", "/absolute", "a//b", "a/./b", "a\\b"],
)
def test_collection_report_rejects_unsafe_review_paths(
    tmp_path: Path,
    review_path: str,
) -> None:
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    manifest = tmp_path / "collection.json"
    _write_manifest(
        manifest,
        [{"id": "item", "label": "数据", "review_path": review_path}],
    )
    with pytest.raises(ValueError):
        build_collection_report(manifest_path=manifest, output_root=reviews)
    assert not (reviews / "report").exists()


def test_collection_report_rejects_duplicates_and_symlink_escapes(
    tmp_path: Path,
    make_review_bundle,
) -> None:
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    bundle = reviews / "bundle"
    make_review_bundle(bundle)
    manifest = tmp_path / "collection.json"
    _write_manifest(
        manifest,
        [
            {"id": "same", "label": "一", "review_path": "bundle"},
            {"id": "same", "label": "二", "review_path": "bundle"},
        ],
    )
    with pytest.raises(ValueError, match="duplicate collection item id"):
        build_collection_report(manifest_path=manifest, output_root=reviews)

    _write_manifest(
        manifest,
        [
            {"id": "first", "label": "一", "review_path": "bundle"},
            {"id": "second", "label": "二", "review_path": "bundle"},
        ],
    )
    with pytest.raises(ValueError, match="duplicate collection review bundle"):
        build_collection_report(manifest_path=manifest, output_root=reviews)

    outside = tmp_path / "outside"
    make_review_bundle(outside)
    link = reviews / "linked"
    os.symlink(outside, link)
    _write_manifest(
        manifest,
        [{"id": "linked", "label": "链接", "review_path": "linked"}],
    )
    with pytest.raises(ValueError, match="escapes"):
        build_collection_report(manifest_path=manifest, output_root=reviews)

    self_link = reviews / "self"
    os.symlink(".", self_link)
    _write_manifest(
        manifest,
        [{"id": "self", "label": "集合根目录", "review_path": "self"}],
    )
    with pytest.raises(ValueError, match="escapes"):
        build_collection_report(manifest_path=manifest, output_root=reviews)


def test_collection_report_rejects_report_and_internal_symlink_escapes(
    tmp_path: Path,
    make_review_bundle,
) -> None:
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    bundle = reviews / "bundle"
    make_review_bundle(bundle)
    manifest = tmp_path / "collection.json"
    _write_manifest(
        manifest,
        [{"id": "bundle", "label": "数据", "review_path": "bundle"}],
    )

    outside_report = tmp_path / "outside-report"
    outside_report.mkdir()
    os.symlink(outside_report, reviews / "report")
    with pytest.raises(ValueError, match="report directory must not be a symlink"):
        build_collection_report(manifest_path=manifest, output_root=reviews)
    (reviews / "report").unlink()

    outside_summary = tmp_path / "outside-summary.json"
    outside_summary.write_text(
        (bundle / "dataset_summary.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (bundle / "dataset_summary.json").unlink()
    os.symlink(outside_summary, bundle / "dataset_summary.json")
    with pytest.raises(ValueError, match="not a complete review bundle"):
        build_collection_report(manifest_path=manifest, output_root=reviews)


def test_collection_report_rejects_reserved_and_manifest_output_paths(
    tmp_path: Path,
) -> None:
    reviews = tmp_path / "reviews"
    report = reviews / "report"
    report.mkdir(parents=True)
    manifest = report / "collection.json"
    _write_manifest(
        manifest,
        [{"id": "report", "label": "数据", "review_path": "Report"}],
    )
    with pytest.raises(ValueError, match="outside the report directory"):
        build_collection_report(manifest_path=manifest, output_root=reviews)

    external_manifest = tmp_path / "collection.json"
    _write_manifest(
        external_manifest,
        [{"id": "report", "label": "数据", "review_path": "Report"}],
    )
    with pytest.raises(ValueError, match="reserved report directory"):
        build_collection_report(manifest_path=external_manifest, output_root=reviews)


def test_collection_report_validates_assets_and_escapes_data_text(
    tmp_path: Path,
    make_review_bundle,
) -> None:
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    bundle = reviews / "bundle"
    make_review_bundle(bundle, trajectory_id="<script>alert(1)</script>")
    manifest = tmp_path / "collection.json"
    _write_manifest(
        manifest,
        [{"id": "bundle", "label": "<恶意标签>", "review_path": "bundle"}],
    )
    index = build_collection_report(manifest_path=manifest, output_root=reviews)
    page = index.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "&lt;恶意标签&gt;" in page

    (bundle / "figures" / "trajectory-00000" / "motion-orthogonal.svg").unlink()
    with pytest.raises(ValueError, match="not a complete review bundle"):
        build_collection_report(manifest_path=manifest, output_root=reviews)


@pytest.mark.parametrize("version,items", [(2, [{"id": "x", "review_path": "x"}]), (1, [])])
def test_collection_report_rejects_bad_manifest_shape(
    tmp_path: Path,
    version: int,
    items: list[dict],
) -> None:
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    manifest = tmp_path / "collection.json"
    _write_manifest(manifest, items, version=version)
    with pytest.raises(ValueError):
        build_collection_report(manifest_path=manifest, output_root=reviews)


def test_collection_report_rejects_unknown_or_non_string_fields(tmp_path: Path) -> None:
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    manifest = tmp_path / "collection.json"
    manifest.write_text(
        json.dumps(
            {
                "format_version": 1,
                "sampling_policy": "random",
                "items": [{"id": "item", "review_path": "item"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsupported fields"):
        build_collection_report(manifest_path=manifest, output_root=reviews)

    manifest.write_text(
        json.dumps(
            {
                "format_version": 1,
                "items": [{"id": 1, "review_path": "item", "label": None}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(TypeError, match="id must be a string"):
        build_collection_report(manifest_path=manifest, output_root=reviews)
