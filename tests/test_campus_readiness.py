"""Offline contract and integration tests; every collection and split is under tmp_path."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest
from PIL import Image

from src import data_pipeline as dp
from tools.campus_pipeline import campus_common as cc
from tools.campus_pipeline import readiness
from tools.campus_pipeline.confirm_batch import confirm_batch


PROJECT = Path(__file__).resolve().parents[1]


def _batch(index):
    return f"204201{1 + index % 8:02d}_PrivatePlace{index % 6}_Batch{index}"


def _image_row(directory, batch_name, seq, *, stem=None, origin="human_manual", reviewed=True):
    """Small unique lossless synthetic image. Digest and import metadata match its bytes."""
    stem = stem or f"private_{seq:04d}"
    images = directory / "fixture_images"
    labels = directory / ("reviewed_labels" if reviewed else "draft_labels")
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(exist_ok=True)
    image, label = images / (stem + ".png"), labels / (stem + ".txt")
    Image.new("RGB", (2, 2), (seq >> 16 & 255, seq >> 8 & 255, seq & 255)).save(image)
    sha = cc.sha256_file(image)
    label.write_text(f"{seq % 4} .5 .5 .2 .2\n", encoding="utf-8")
    return dict(image_id=sha, rel_path=f"{batch_name}/{image.name}",
                image_path=str(image), sha256=sha, label_file=str(label),
                review_status="confirmed" if reviewed else "pending",
                source="campus", source_label_origin=origin,
                group_id=f"campus/{batch_name}", n_boxes=1, verified_empty="0",
                # Controlled synthetic fingerprints for deterministic split-policy tests.
                phash=hashlib.sha256(f"fixture/{seq}".encode()).hexdigest()[:16])


def _manifest(folder, rows):
    path = folder / "campus_confirmed.csv"
    dp.write_manifest(path, rows)
    report = dict(total_rows=len(rows), confirmed_rows=len(rows), pending_rows=0,
                  rejected_rows=0, verified_empty_rows=sum(r["verified_empty"] == "1" for r in rows))
    path.with_suffix(".import_report.json").write_text(json.dumps(report), encoding="utf-8")
    return path


def _fixture(root, batch_num, seqs):
    name = _batch(batch_num)
    folder = root / name
    rows = [_image_row(folder, name, n) for n in seqs]
    return folder, rows, _manifest(folder, rows)


def _snapshot(root):
    return {p.relative_to(root): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
            for p in [root, *root.rglob("*")]}


def _cli(root, *extra):
    return subprocess.run(
        [sys.executable, "-B", "-S", "tools/venv_py_boot.py", "-m",
         "tools.campus_pipeline.readiness", "--manifests-root", str(root), *extra],
        cwd=PROJECT, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        capture_output=True, encoding="utf-8", timeout=60,
    )


def test_module_empty_missing_and_readonly(tmp_path):
    root = tmp_path / "PrivateManifestRoot"
    root.mkdir()
    before = _snapshot(tmp_path)
    out = _cli(root, "--json")
    assert out.returncode == 3 and not out.stderr
    data = json.loads(out.stdout)
    assert data["status"] == "BELOW_MINIMUM" and data["automatic_release"] is False
    assert [data["coverage"][k]["gap"] for k in readiness.DIMENSIONS] == [800, 15, 8, 6]
    assert data["audit_errors"] == {} and set(data["boxes_by_unique_image"].values()) == {0}
    assert data["unrepresented_classes"] == cc.CLASSES
    missing = _cli(root / "PRIVATE_DO_NOT_CREATE")
    assert missing.returncode == 2 and not missing.stdout and "未放行" in missing.stderr
    assert "PRIVATE" not in missing.stderr and str(tmp_path) not in missing.stderr
    assert _snapshot(tmp_path) == before


def test_cli_cross_batch_duplicates_stats_hints_and_privacy(tmp_path):
    first, rows_a, _ = _fixture(tmp_path, 0, [0, 1])
    second, rows_b, _ = _fixture(tmp_path, 1, [0, 2])
    assert first != second and rows_a[0]["sha256"] == rows_b[0]["sha256"]
    before = _snapshot(tmp_path)
    proc = _cli(tmp_path)
    assert proc.returncode == 1 and not proc.stderr
    for term in ("数据异常", "已确认记录：4 行", "唯一图片：3 / 最低 800，还差 797",
                 "批次：2 / 最低 15，还差 13", "拍摄日期：2 / 最低 8，还差 6",
                 "地点：2 / 最低 6，还差 4", "可回收物：2 / 1", "跨批重复摘要：1 种",
                 "优先补拍框数最少的类：其他垃圾", "不确认、不切分、不导出"):
        assert term in proc.stdout
    for private in (str(tmp_path), "PrivatePlace", "private_", "204201", rows_a[0]["sha256"], rows_a[0]["phash"]):
        assert private not in proc.stdout
    assert _snapshot(tmp_path) == before


def test_duplicate_conflict_missing_invalid_and_within_batch(tmp_path):
    first, rows_a, _ = _fixture(tmp_path, 0, [0, 1, 2])
    _, rows_b, _ = _fixture(tmp_path, 1, [0])
    rows_a.append(dict(rows_a[0]))
    _manifest(first, rows_a)
    Path(rows_a[1]["label_file"]).unlink()  # tmp_path fixture only
    Path(rows_a[2]["label_file"]).write_text("9 .5 .5 .2 .2", encoding="utf-8")
    Path(rows_b[0]["label_file"]).write_text("3 .5 .5 .2 .2", encoding="utf-8")
    before = _snapshot(tmp_path)
    out = readiness.check_collection(tmp_path)
    assert out["status"] == "DATA_ISSUES" and out["automatic_release"] is False
    assert (out["confirmed_records"], out["declared_unique_images"], out["coverage"]["images"]["count"]) == (5, 3, 0)
    assert (out["duplicate_records"], out["cross_batch_digests"], out["missing_snapshot_labels"]) == (2, 1, 1)
    assert out["audit_errors"] == {"missing_label": 1, "invalid_yolo": 1, "conflicting_duplicate_labels": 1}
    assert sum(out["boxes_by_valid_record"].values()) == 3 and sum(out["boxes_by_unique_image"].values()) == 0
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize(("field", "replacement", "issue"), [
    ("group_id", "", "batch_group_mismatch"),
    ("source_label_origin", "model_prelabel_pending", "invalid_campus_provenance"),
    ("phash", "not-a-hash", "invalid_phash"),
    ("rel_path", "", "missing_rel_path"),
])
def test_split_prerequisites_are_not_confused_with_valid_boxes(tmp_path, field, replacement, issue):
    folder, rows, _ = _fixture(tmp_path, 0, [0])
    rows[0][field] = replacement
    _manifest(folder, rows)
    data = readiness.check_collection(tmp_path)
    assert data["valid_records"] == 1 and data["status"] == "DATA_ISSUES"
    assert data["audit_errors"] == {issue: 1}


def test_at_actual_minima_is_only_a_review_and_each_shortfall_matters(tmp_path):
    # Real thresholds (800 unique, 15 batches, 8 days, 6 sites), no overrides.
    batches = [_fixture(tmp_path, j, range(j, 799, 15)) for j in range(15)]
    before = readiness.check_collection(tmp_path)
    assert before["status"] == "BELOW_MINIMUM" and before["coverage"]["images"]["gap"] == 1
    assert all(before["coverage"][k]["gap"] == 0 for k in ("batches", "dates", "locations"))
    folder, rows, _ = batches[-1]
    rows.append(_image_row(folder, folder.name, 799))
    _manifest(folder, rows)
    at = readiness.check_collection(tmp_path)
    assert at["status"] == "REVIEW_REQUIRED" and at["automatic_release"] is False
    assert {k: x["count"] for k, x in at["coverage"].items()} == {"images": 800, "batches": 15, "dates": 8, "locations": 6}
    assert all(x["gap"] == 0 for x in at["coverage"].values())
    assert list(at["boxes_by_unique_image"].values()) == [200, 200, 200, 200]
    assert not at["unrepresented_classes"]
    snapshot = _snapshot(tmp_path)
    cli = _cli(tmp_path, "--json")
    assert cli.returncode == 0 and not cli.stderr
    assert json.loads(cli.stdout) == at
    assert _snapshot(tmp_path) == snapshot
    # Same 800+ distinct images do not override an outstanding batch/date/location minimum.
    for j in range(4):
        rows.append(_image_row(folder, folder.name, 800 + j))
    _manifest(folder, rows)
    # Take an input subset in a separate temporary root with explicit metadata edits,
    # rather than renaming or reassigning an existing confirmed batch.
    sparse = tmp_path / "sparse"
    _fixture(sparse, 0, range(800))
    s = readiness.check_collection(sparse)
    assert s["status"] == "BELOW_MINIMUM"
    assert [s["coverage"][k]["gap"] for k in readiness.DIMENSIONS] == [0, 14, 7, 5]
    above = readiness.check_collection(tmp_path)
    assert above["status"] == "REVIEW_REQUIRED" and above["coverage"]["images"]["gap"] == 0


def test_temporary_confirmation_to_grouped_split_and_cross_split_leak_evidence(tmp_path):
    roots = cc.resolve_roots(tmp_path)
    manifests, expected_batch = [], {}
    for j in range(5):
        name = _batch(j)
        draft, review = roots["prelabel"] / name, roots["review"] / name
        cc.write_classes_txt(review)
        rows = []
        for i in range(2):
            row = _image_row(draft, name, j * 2 + i, origin="model_prelabel_pending", reviewed=False)
            label = Path(row["label_file"])
            (review / "labels" / label.name).write_bytes(label.read_bytes())
            rows.append(row)
            expected_batch[row["sha256"]] = name
        dp.write_manifest(draft / "review_manifest.csv", rows)
        # Only our fabricated labels are explicitly authorized for fixture confirmation.
        answer = confirm_batch(name, confirmed_by="fixture-reviewer", sandbox_root=tmp_path)
        assert answer["gate_stats"]["eligible"] == answer["gate_stats"]["total"] == 2
        manifests.append(Path(answer["out_manifest"]))

    assert answer["progress"]["unique_image_count"] == 10
    before = _snapshot(roots["base"])
    actual = readiness.check_collection(roots["manifests"])
    assert actual["status"] == "BELOW_MINIMUM" and not actual["audit_errors"]
    assert actual["confirmed_records"] == actual["valid_records"] == actual["coverage"]["images"]["count"] == 10
    assert sum(actual["boxes_by_unique_image"].values()) == 10
    assert _snapshot(roots["base"]) == before
    candidate = tmp_path / "split-fixture" / "candidate.csv"
    dp.split_dataset(manifests, candidate, candidate.parent / "lists", phash_radius=0)
    split_rows = dp.read_manifest(candidate)
    assert len(split_rows) == 10
    grouped = defaultdict(set)
    for row in split_rows:
        grouped[expected_batch[row["sha256"]]].add(row["split"])
    assert len(grouped) == 5 and all(len(s) == 1 for s in grouped.values())
    assert {r["split"] for r in split_rows} == {"train", "val", "test"}
    benign = dp.find_leakage(split_rows)
    assert not benign["cross_split_sha256"] and not benign["cross_split_group_ids"]
    dp.assert_no_leakage(split_rows)
    # A controlled near-pHash pair across two distinct hard groups must be
    # surfaced as a warning, not misreported as exact cross-set SHA leakage.
    near = [dict(row) for row in split_rows]
    a = near[0]
    b = next(r for r in near[1:] if r["split"] != a["split"])
    assert a["sha256"] != b["sha256"] and a["group_id"] != b["group_id"]
    a["phash"], b["phash"] = "0" * 16, "0" * 15 + "1"
    warning = dp.find_leakage(near)
    assert warning["cross_split_near_phash_pairs"] >= 1
    assert not warning["cross_split_sha256"] and not warning["cross_split_group_ids"]
    dp.assert_no_leakage(near)
    # An intentionally bad in-memory candidate; no real split is performed or changed.
    original = split_rows[0]
    copied = dict(original, split="test" if original["split"] != "test" else "train")
    tainted = split_rows + [copied]
    result = dp.find_leakage(tainted)
    assert original["sha256"] in result["cross_split_sha256"]
    assert original["group_id"] in result["cross_split_group_ids"]
    with pytest.raises(AssertionError, match="泄漏"):
        dp.assert_no_leakage(tainted)


def test_empty_manifest_is_an_issue_not_normal_empty_root(tmp_path):
    folder = tmp_path / _batch(0)
    folder.mkdir()
    _manifest(folder, [])
    report = readiness.check_collection(tmp_path)
    assert report["status"] == "DATA_ISSUES"
    assert report["audit_errors"] == {"empty_manifest": 1}
    assert report["coverage"]["batches"]["count"] == 0


def test_invalid_date_metadata_and_empty_label_cannot_fake_coverage(tmp_path):
    batch_name = "20420231_PrivatePlace_Batch1"
    folder = tmp_path / batch_name
    row = _image_row(folder, batch_name, 0)
    Path(row["label_file"]).write_bytes(b"")
    row.update(n_boxes=0, verified_empty="1")
    _manifest(folder, [row])
    report = readiness.check_collection(tmp_path)
    assert report["status"] == "DATA_ISSUES"
    assert report["audit_errors"] == {"invalid_batch_name": 1}
    assert report["coverage"]["images"]["count"] == 1
    assert report["coverage"]["dates"]["count"] == 0
    assert report["unrepresented_classes"] == cc.CLASSES
