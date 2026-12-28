"""WO2 阶段 1 预标注、LabelImg 回写与人工确认门禁单元测试。

全部测试使用 ``tmp_path`` 与内存假预测器，不联网、不加载真实权重、
不使用 subprocess 启动 Python 子进程。
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

import src.prelabel as prelabel
from src.category_map import CLASS_NAMES_EN

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 测试辅助
# ---------------------------------------------------------------------------
def _make_png_bytes(seed: int = 0, shape=(48, 64, 3)) -> bytes:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, shape, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _write_png(path: Path, seed: int = 0, shape=(48, 64, 3), content: bytes | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = content if content is not None else _make_png_bytes(seed=seed, shape=shape)
    path.write_bytes(data)
    return path


def _make_images(
    images_dir: Path, names=("a.png", "b.png"), seed_base: int = 0
) -> list[Path]:
    images_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for i, name in enumerate(names):
        out.append(_write_png(images_dir / name, seed=seed_base + i + 1))
    return out


def _fake_predictor(record: list | None = None, boxes_factory=None):
    """返回固定合法框的假预测器；记录每次收到的参数。"""

    def fake(weights, image_paths, conf=0.25, iou=0.45, imgsz=640, device="cpu", workers=0):
        if record is not None:
            record.append(
                {
                    "weights": weights,
                    "image_paths": list(image_paths),
                    "conf": conf,
                    "iou": iou,
                    "imgsz": imgsz,
                    "device": device,
                    "workers": workers,
                }
            )
        if boxes_factory is not None:
            return boxes_factory(list(image_paths))
        return [[(0, 0.5, 0.5, 0.2, 0.2)] for _ in image_paths]

    return fake


def _make_row(**overrides) -> dict:
    row = {col: "" for col in prelabel.MANIFEST_COLUMNS}
    row.update(
        {
            "image_id": "id0",
            "rel_path": "a.png",
            "image_path": "a.png",
            "source": "campus",
            "source_label_origin": "model_prelabel_human_reviewed",
            "orig_split": "unknown",
            "group_id": "",
            "sha256": "0" * 64,
            "phash": "0" * 16,
            "split": "",
            "label_file": "",
            "n_boxes": "1",
            "review_status": "pending",
            "verified_empty": "0",
            "confirmed_by": "",
            "updated_at": "2024-01-01T00:00:00",
        }
    )
    row.update(overrides)
    return row


def _read_csv_rows(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# 1. 权重缺失在创建输出目录前抛错
# ---------------------------------------------------------------------------
def test_run_missing_weights_raises_before_creating_out(tmp_path):
    images_dir = tmp_path / "images"
    _make_images(images_dir, names=("a.png",))
    out_dir = tmp_path / "out"
    missing_weights = tmp_path / "no_such_weights.pt"

    with pytest.raises(FileNotFoundError) as ei:
        prelabel.run_prelabel(
            images_dir, out_dir, weights=missing_weights, predictor=None
        )
    msg = str(ei.value)
    assert "权重文件不存在" in msg
    assert "不得拿 COCO 预训练 yolov8n.pt 冒充四类预标注模型" in msg
    assert not out_dir.exists()


# ---------------------------------------------------------------------------
# 2. 输出结构、全部 pending、零预测不得 verified_empty=1
# ---------------------------------------------------------------------------
def test_run_outputs_pending_structure_and_zero_pred_not_verified_empty(tmp_path):
    images_dir = tmp_path / "images"
    _make_images(images_dir, names=("a.png", "b.png", "c.png", "d.png"))
    out_dir = tmp_path / "out"

    preds = {
        "a.png": [(0, 0.5, 0.5, 0.2, 0.2), (2, 0.3, 0.3, 0.1, 0.1)],
        # 越界归一化框 cx=0.98,w=0.2 -> 裁剪到 [0,1] 后合法保留
        "b.png": [(1, 0.98, 0.5, 0.2, 0.2)],
        # COCO 80 类下标应被丢弃并计数
        "c.png": [(39, 0.5, 0.5, 0.2, 0.2)],
        "d.png": [],
    }

    def fake(paths):
        return [preds[Path(p).name] for p in paths]

    report = prelabel.run_prelabel(
        images_dir, out_dir, predictor=_fake_predictor(boxes_factory=fake)
    )

    # 标签文件：4 张都存在，第 4 张为空文件
    labels_dir = out_dir / "labels"
    for name in ("a", "b", "c", "d"):
        lp = labels_dir / f"{name}.txt"
        assert lp.is_file(), f"缺少标签文件 {lp}"
    assert (labels_dir / "c.txt").read_text(encoding="utf-8") == ""
    assert (labels_dir / "d.txt").read_text(encoding="utf-8") == ""

    expected_classes = "\n".join(CLASS_NAMES_EN) + "\n"
    assert (out_dir / "classes.txt").read_text(encoding="utf-8") == expected_classes
    assert (labels_dir / "classes.txt").read_text(encoding="utf-8") == expected_classes
    assert (out_dir / "classes.txt").read_text(encoding="utf-8").splitlines() == CLASS_NAMES_EN

    # b 图越界框裁剪后仍为 1 个合法框
    b_lines = (labels_dir / "b.txt").read_text(encoding="utf-8").splitlines()
    assert len(b_lines) == 1
    cls_b, cx_b, cy_b, w_b, h_b = b_lines[0].split()
    assert cls_b == "1"
    assert 0.0 <= float(cx_b) <= 1.0
    assert 0.0 <= float(cy_b) <= 1.0
    assert 0.0 < float(w_b) <= 1.0
    assert 0.0 < float(h_b) <= 1.0

    # Manifest：4 行，列齐全
    manifest_path = out_dir / "review_manifest.csv"
    assert manifest_path.is_file()
    rows = _read_csv_rows(manifest_path)
    assert len(rows) == 4
    assert set(prelabel.MANIFEST_COLUMNS) <= set(rows[0].keys())
    for row in rows:
        assert row["review_status"] == "pending"
        assert row["source_label_origin"] == "model_prelabel_pending"
        assert row["confirmed_by"] == ""
        assert row["split"] == ""
        assert row["image_path"]
        assert row["label_file"]
        assert "staging" not in row["image_path"]
        assert "staging" not in row["label_file"]
        assert Path(row["image_path"]).is_file()
        assert Path(row["label_file"]).is_file()
        assert Path(row["image_path"]).resolve().is_relative_to(out_dir.resolve())
        assert Path(row["label_file"]).resolve().is_relative_to(out_dir.resolve())
        assert row["verified_empty"] == "0"

    # 第 4 张模型零预测图：verified_empty 必须仍为 '0'
    row_d = next(r for r in rows if Path(r["image_path"]).name == "d.png")
    assert row_d["verified_empty"] == "0"
    assert row_d["n_boxes"] == "0"
    assert row_d["review_status"] == "pending"

    # 报告统计
    assert report["output_images_count"] == 4
    assert report["input_images_scanned"] == 4
    assert report["total_pred_boxes"] == 3  # 2 + 1 + 0 + 0
    assert report["dropped_out_of_range_cls"] == 1
    assert report["dropped_invalid_pred_boxes"] == 0
    assert report["pred_boxes_by_class"] == {"0": 1, "1": 1, "2": 1, "3": 0}
    assert report["all_review_status"] == "pending"
    assert report["warnings"]
    assert any("pending" in w for w in report["warnings"])
    assert any("超出 0..3" in w for w in report["warnings"])
    report_json = json.loads((out_dir / "prelabel_report.json").read_text(encoding="utf-8"))
    assert report_json == report

    eligible_rows, stats = prelabel.eligible_for_export(rows)
    assert eligible_rows == []
    assert stats["eligible"] == 0


# ---------------------------------------------------------------------------
# 3. overwrite 保护门禁与 staging 原子保护
# ---------------------------------------------------------------------------
def test_run_overwrite_guards_protect_confirmed_and_orphan_labels(tmp_path):
    images_dir = tmp_path / "images"
    _make_images(images_dir, names=("a.png", "b.png"))
    out_dir = tmp_path / "out"
    fake = _fake_predictor()

    prelabel.run_prelabel(images_dir, out_dir, predictor=fake)

    # 非空且未传 overwrite -> FileExistsError
    with pytest.raises(FileExistsError):
        prelabel.run_prelabel(images_dir, out_dir, predictor=fake)

    # 全 pending 时 overwrite=True 成功
    report = prelabel.run_prelabel(
        images_dir, out_dir, overwrite=True, predictor=fake
    )
    assert report["output_images_count"] == 2

    # predictor 抛异常：旧 out 保持原样
    label_a = out_dir / "labels" / "a.txt"
    manifest_path = out_dir / "review_manifest.csv"
    before_label = label_a.read_bytes()
    before_manifest = manifest_path.read_bytes()

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        prelabel.run_prelabel(
            images_dir, out_dir, overwrite=True, predictor=boom
        )
    assert label_a.read_bytes() == before_label
    assert manifest_path.read_bytes() == before_manifest
    assert not list(tmp_path.glob(".prelabel_staging_*"))

    # 人工确认后再 overwrite=True -> PermissionError，原文件不动
    imp_report = prelabel.import_review(
        review_dir=out_dir,
        manifest_path=manifest_path,
        out_manifest_path=manifest_path,
        mark_confirmed=True,
        confirmed_by="reviewer1",
    )
    assert imp_report["confirmed_rows"] == 2
    confirmed_manifest = manifest_path.read_bytes()
    confirmed_label = label_a.read_bytes()

    with pytest.raises(PermissionError) as ei:
        prelabel.run_prelabel(images_dir, out_dir, overwrite=True, predictor=fake)
    assert str(ei.value) == "目标目录含已人工确认的标注，拒绝覆盖，请改用新目录"
    assert manifest_path.read_bytes() == confirmed_manifest
    assert label_a.read_bytes() == confirmed_label

    # 无 manifest 但 labels 下有游离标签文件 -> PermissionError
    out2 = tmp_path / "out2"
    (out2 / "labels").mkdir(parents=True)
    (out2 / "labels" / "custom_manual.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    with pytest.raises(PermissionError):
        prelabel.run_prelabel(images_dir, out2, overwrite=True, predictor=fake)
    assert (out2 / "labels" / "custom_manual.txt").is_file()


# ---------------------------------------------------------------------------
# 4. 重复 sha256 去重、中文路径与路径守卫
# ---------------------------------------------------------------------------
def test_run_dedup_chinese_path_and_path_guards(tmp_path):
    images_dir = tmp_path / "校园实拍" / "批次一"
    images_dir.mkdir(parents=True)
    same_bytes = _make_png_bytes(seed=7)
    p1 = _write_png(images_dir / "重名一.png", content=same_bytes)
    p2 = _write_png(images_dir / "重名二.png", content=same_bytes)
    out_dir = tmp_path / "out_chinese"

    seen_paths: list[list[str]] = []

    def fake(weights, paths, conf=0.25, iou=0.45, imgsz=640, device="cpu", workers=0):
        seen_paths.append(list(paths))
        return [[(0, 0.5, 0.5, 0.2, 0.2)] for _ in paths]

    report = prelabel.run_prelabel(
        images_dir, out_dir, predictor=fake
    )
    assert len(seen_paths) == 1
    assert len(seen_paths[0]) == 1
    assert Path(seen_paths[0][0]).name == "重名一.png"  # rel_path 排序首见
    rows = _read_csv_rows(out_dir / "review_manifest.csv")
    assert len(rows) == 1
    assert rows[0]["rel_path"] == "重名一.png"
    assert len(report["duplicate_sha256_skipped"]) == 1
    assert report["duplicate_sha256_skipped"][0].endswith("重名二.png")
    assert report["output_images_count"] == 1
    assert report["input_images_scanned"] == 2
    # 复制使用 copy2 保留字节，sha256 一致
    copied = Path(rows[0]["image_path"])
    assert prelabel.sha256_file(copied) == rows[0]["sha256"]

    originals = {p1: p1.read_bytes(), p2: p2.read_bytes()}
    for bad_out in (
        images_dir,
        images_dir / "sub_out",
        images_dir.parent,
    ):
        with pytest.raises(ValueError):
            prelabel.run_prelabel(
                images_dir,
                bad_out,
                overwrite=True,
                predictor=fake,
            )
    for p, content in originals.items():
        assert p.is_file()
        assert p.read_bytes() == content


# ---------------------------------------------------------------------------
# 5. import_review 默认不改变 pending 状态并冻结快照
# ---------------------------------------------------------------------------
def test_import_review_default_keeps_pending_and_freezes_snapshot(tmp_path):
    images_dir = tmp_path / "images"
    _make_images(images_dir, names=("a.png",))
    out_dir = tmp_path / "out"
    prelabel.run_prelabel(images_dir, out_dir, predictor=_fake_predictor())

    label_a = out_dir / "labels" / "a.txt"
    two_lines = "0 0.5 0.5 0.2 0.2\n1 0.4 0.4 0.1 0.1\n"
    label_a.write_text(two_lines, encoding="utf-8")

    out_manifest = tmp_path / "imported.csv"
    report = prelabel.import_review(
        review_dir=out_dir,
        manifest_path=out_dir / "review_manifest.csv",
        out_manifest_path=out_manifest,
        mark_confirmed=False,
    )
    assert report["imported_label_files"] == 1
    assert report["confirmed_rows"] == 0
    assert report["missing_reviewed_label"] == 0

    rows = _read_csv_rows(out_manifest)
    assert len(rows) == 1
    row = rows[0]
    assert row["review_status"] == "pending"
    assert row["source_label_origin"] == "model_prelabel_pending"
    assert row["confirmed_by"] == ""
    assert row["n_boxes"] == "2"
    assert row["verified_empty"] == "0"

    snapshot = Path(row["label_file"])
    assert snapshot.is_file()
    assert snapshot.parent.name == "reviewed_labels"
    assert len(snapshot.read_text(encoding="utf-8").splitlines()) == 2
    # 用户原始 LabelImg 文件不被修改
    assert label_a.read_text(encoding="utf-8") == two_lines

    eligible_rows, stats = prelabel.eligible_for_export(rows)
    assert eligible_rows == []
    assert stats["eligible"] == 0


# ---------------------------------------------------------------------------
# 6. mark-confirmed 快照不可变与缺 txt 保持 pending
# ---------------------------------------------------------------------------
def test_import_review_mark_confirmed_snapshot_immutable_and_missing_txt(tmp_path):
    images_dir = tmp_path / "images"
    _make_images(images_dir, names=("a.png", "b.png"))
    out_dir = tmp_path / "out"
    prelabel.run_prelabel(images_dir, out_dir, predictor=_fake_predictor())

    label_a = out_dir / "labels" / "a.txt"
    two_lines = "0 0.5 0.5 0.2 0.2\n2 0.3 0.3 0.1 0.1\n"
    label_a.write_text(two_lines, encoding="utf-8")
    label_b = out_dir / "labels" / "b.txt"
    assert label_b.is_file()
    label_b.unlink()  # 模拟漏审：第 2 图缺 txt

    out_manifest = tmp_path / "m1.csv"
    report = prelabel.import_review(
        review_dir=out_dir,
        manifest_path=out_dir / "review_manifest.csv",
        out_manifest_path=out_manifest,
        mark_confirmed=True,
        confirmed_by="alice",
    )
    assert report["imported_label_files"] == 1
    assert report["missing_reviewed_label"] == 1
    assert report["confirmed_rows"] == 1
    assert report["pending_rows"] == 1

    rows = _read_csv_rows(out_manifest)
    row_a = next(r for r in rows if Path(r["image_path"]).stem == "a")
    row_b = next(r for r in rows if Path(r["image_path"]).stem == "b")

    assert row_a["review_status"] == "confirmed"
    assert row_a["source_label_origin"] == "model_prelabel_human_reviewed"
    assert row_a["confirmed_by"] == "alice"
    assert row_a["verified_empty"] == "0"
    assert row_a["n_boxes"] == "2"
    snapshot_a = Path(row_a["label_file"])
    assert snapshot_a.parent.name == "reviewed_labels"
    assert len(snapshot_a.read_text(encoding="utf-8").splitlines()) == 2

    assert row_b["review_status"] == "pending"
    assert row_b["source_label_origin"] == "model_prelabel_pending"
    assert row_b["confirmed_by"] == ""
    assert Path(row_b["label_file"]) == label_b

    # 再次修改 LabelImg 目录里的 a.txt 为 0 行，快照不受影响
    label_a.write_text("", encoding="utf-8")
    assert len(snapshot_a.read_text(encoding="utf-8").splitlines()) == 2

    eligible_rows, stats = prelabel.eligible_for_export(rows)
    assert len(eligible_rows) == 1
    assert eligible_rows[0]["image_id"] == row_a["image_id"]
    assert stats["eligible"] == 1
    assert stats["rejected_not_confirmed"] == 1


# ---------------------------------------------------------------------------
# 7. 空 txt 表示人工确认背景；缺 txt 不得误标为确认背景
# ---------------------------------------------------------------------------
def test_import_review_empty_txt_verified_background(tmp_path):
    images_dir = tmp_path / "images"
    _make_images(images_dir, names=("a.png", "b.png"))
    out_dir = tmp_path / "out"
    prelabel.run_prelabel(images_dir, out_dir, predictor=_fake_predictor())

    (out_dir / "labels" / "a.txt").write_text("", encoding="utf-8")
    (out_dir / "labels" / "b.txt").unlink()

    out_manifest = tmp_path / "m_empty.csv"
    prelabel.import_review(
        review_dir=out_dir,
        manifest_path=out_dir / "review_manifest.csv",
        out_manifest_path=out_manifest,
        mark_confirmed=True,
        confirmed_by="bob",
    )
    rows = _read_csv_rows(out_manifest)
    row_a = next(r for r in rows if Path(r["image_path"]).stem == "a")
    row_b = next(r for r in rows if Path(r["image_path"]).stem == "b")

    assert row_a["review_status"] == "confirmed"
    assert row_a["source_label_origin"] == "model_prelabel_human_reviewed"
    assert row_a["verified_empty"] == "1"
    assert row_a["n_boxes"] == "0"
    snapshot_a = Path(row_a["label_file"])
    assert snapshot_a.parent.name == "reviewed_labels"
    assert snapshot_a.read_text(encoding="utf-8") == ""

    assert row_b["review_status"] == "pending"
    assert row_b["verified_empty"] == "0"
    assert row_b["source_label_origin"] == "model_prelabel_pending"

    eligible_rows, stats = prelabel.eligible_for_export(rows)
    assert [r["image_id"] for r in eligible_rows] == [row_a["image_id"]]
    assert stats["eligible"] == 1
    assert stats["rejected_not_confirmed"] == 1

    # 再次修改 LabelImg 目录中的空 txt 后，快照内容仍保持不变
    (out_dir / "labels" / "a.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    assert snapshot_a.read_text(encoding="utf-8") == ""


# ---------------------------------------------------------------------------
# 7b. 未经显式确认绝不把 verified_empty 升级为 '1'
# ---------------------------------------------------------------------------
def test_import_review_unconfirmed_zero_pred_keeps_verified_empty_zero(tmp_path):
    images_dir = tmp_path / "images"
    _make_images(images_dir, names=("empty.png",))
    out_dir = tmp_path / "out"
    run_report = prelabel.run_prelabel(
        images_dir,
        out_dir,
        predictor=_fake_predictor(boxes_factory=lambda paths: [[] for _ in paths]),
    )
    assert run_report["total_pred_boxes"] == 0

    labels_empty = out_dir / "labels" / "empty.txt"
    assert labels_empty.is_file()
    assert labels_empty.read_text(encoding="utf-8") == ""

    rows_run = _read_csv_rows(out_dir / "review_manifest.csv")
    assert rows_run[0]["review_status"] == "pending"
    assert rows_run[0]["source_label_origin"] == "model_prelabel_pending"
    assert rows_run[0]["verified_empty"] == "0"

    # mark_confirmed=False：空 txt 存在且导入快照，但不得升级 verified_empty
    m_pending = tmp_path / "m_pending.csv"
    report_pending = prelabel.import_review(
        review_dir=out_dir,
        manifest_path=out_dir / "review_manifest.csv",
        out_manifest_path=m_pending,
        mark_confirmed=False,
    )
    assert report_pending["imported_label_files"] == 1
    rows_pending = _read_csv_rows(m_pending)
    row_p = rows_pending[0]
    assert row_p["review_status"] == "pending"
    assert row_p["source_label_origin"] == "model_prelabel_pending"
    assert row_p["confirmed_by"] == ""
    assert row_p["verified_empty"] == "0"
    assert row_p["n_boxes"] == "0"
    assert Path(row_p["label_file"]).resolve() != labels_empty.resolve()
    assert Path(row_p["label_file"]).parent.name == "reviewed_labels"
    assert Path(row_p["label_file"]).read_text(encoding="utf-8") == ""
    eligible_p, stats_p = prelabel.eligible_for_export(rows_pending)
    assert eligible_p == []
    assert stats_p["rejected_not_confirmed"] == 1

    # mark_confirmed=True：人工留空 txt -> 确认背景
    m_confirmed = tmp_path / "m_confirmed.csv"
    prelabel.import_review(
        review_dir=out_dir,
        manifest_path=out_dir / "review_manifest.csv",
        out_manifest_path=m_confirmed,
        mark_confirmed=True,
        confirmed_by="reviewer",
    )
    rows_confirmed = _read_csv_rows(m_confirmed)
    row_c = rows_confirmed[0]
    assert row_c["review_status"] == "confirmed"
    assert row_c["source_label_origin"] == "model_prelabel_human_reviewed"
    assert row_c["confirmed_by"] == "reviewer"
    assert row_c["verified_empty"] == "1"
    assert row_c["n_boxes"] == "0"
    snapshot_c = Path(row_c["label_file"])
    assert snapshot_c.parent.name == "reviewed_labels"
    assert snapshot_c.read_text(encoding="utf-8") == ""

    # 修改原始修框目录 txt 后快照不变
    labels_empty.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    assert snapshot_c.read_text(encoding="utf-8") == ""


# ---------------------------------------------------------------------------
# 7c. 校园拍摄批次硬分组 group_id 推断与 import_review 保留
# ---------------------------------------------------------------------------
def test_group_id_inference_and_import_review_preserves_group_id(tmp_path):
    images_dir = tmp_path / "campus_raw"
    _make_images(images_dir / "批次A" / "images", names=("a.png",), seed_base=0)
    _make_images(
        images_dir / "批次A" / "sub" / "images", names=("b.png",), seed_base=10
    )
    _write_png(images_dir / "loose.png", seed=29)
    out_dir = tmp_path / "out_group"

    prelabel.run_prelabel(
        images_dir, out_dir, source_tag="校园", predictor=_fake_predictor()
    )
    rows = _read_csv_rows(out_dir / "review_manifest.csv")
    by_rel = {r["rel_path"]: r for r in rows}
    assert by_rel["批次A/images/a.png"]["group_id"] == "校园/批次A"
    assert by_rel["批次A/sub/images/b.png"]["group_id"] == "校园/批次A/sub"
    # 图片直接散落在泛化根目录 campus_raw 下 -> 不强行并组
    assert by_rel["loose.png"]["group_id"] == ""

    # import_review(mark_confirmed=True) 后 group_id 保持不变
    (out_dir / "labels" / "a.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    imported = tmp_path / "m_group.csv"
    prelabel.import_review(
        review_dir=out_dir,
        manifest_path=out_dir / "review_manifest.csv",
        out_manifest_path=imported,
        mark_confirmed=True,
        confirmed_by="reviewer",
    )
    rows2 = _read_csv_rows(imported)
    by_rel2 = {r["rel_path"]: r for r in rows2}
    for rel_path in ("批次A/images/a.png", "批次A/sub/images/b.png", "loose.png"):
        assert by_rel2[rel_path]["group_id"] == by_rel[rel_path]["group_id"]
    assert by_rel2["批次A/images/a.png"]["group_id"] == "校园/批次A"
    assert by_rel2["批次A/sub/images/b.png"]["group_id"] == "校园/批次A/sub"
    assert by_rel2["loose.png"]["group_id"] == ""

    # --images-dir 直接指向单个批次文件夹 -> 用输入根目录名作为批次键
    single_dir = tmp_path / "20270110_食堂_午餐"
    _make_images(single_dir, names=("only.png",))
    out_single = tmp_path / "out_single"
    prelabel.run_prelabel(
        single_dir, out_single, source_tag="campus", predictor=_fake_predictor()
    )
    rows_single = _read_csv_rows(out_single / "review_manifest.csv")
    assert rows_single[0]["group_id"] == "campus/20270110_食堂_午餐"


# ---------------------------------------------------------------------------
# 7d. orig_split 精确父目录名匹配（绝不做子串匹配）
# ---------------------------------------------------------------------------
def test_orig_split_exact_parent_names_no_substring_false_positive(tmp_path):
    # 祖先目录名含 test_ 也不能误判（旧实现会在系统临时祖先目录里子串命中）
    batch_dir = tmp_path / "pytest-test_xxx0" / "campus_batch"
    _make_images(batch_dir, names=("a.png",))
    out_unknown = tmp_path / "out_unknown"
    prelabel.run_prelabel(
        batch_dir, out_unknown, predictor=_fake_predictor()
    )
    rows_unknown = _read_csv_rows(out_unknown / "review_manifest.csv")
    assert rows_unknown[0]["orig_split"] == "unknown"
    assert (
        prelabel._infer_orig_split(batch_dir / "a.png", root_dir=batch_dir)
        == "unknown"
    )
    assert prelabel._infer_orig_split(batch_dir / "a.png") == "unknown"

    input_root = tmp_path / "split_root"
    _make_images(input_root / "val", names=("val.png",), seed_base=0)
    _make_images(input_root / "train", names=("train.png",), seed_base=10)
    _make_images(input_root / "test", names=("test.png",), seed_base=20)
    _make_images(input_root / "valid", names=("valid.png",), seed_base=30)
    out_splits = tmp_path / "out_splits"
    prelabel.run_prelabel(
        input_root, out_splits, predictor=_fake_predictor()
    )
    rows_splits = _read_csv_rows(out_splits / "review_manifest.csv")
    split_by_rel = {r["rel_path"]: r["orig_split"] for r in rows_splits}
    assert split_by_rel["val/val.png"] == "val"
    assert split_by_rel["valid/valid.png"] == "val"
    assert split_by_rel["train/train.png"] == "train"
    assert split_by_rel["test/test.png"] == "test"


# ---------------------------------------------------------------------------
# 8. classes.txt 错位强校验与非法标签行拒绝（含行号）
# ---------------------------------------------------------------------------
def test_import_review_rejects_wrong_classes_txt_and_bad_label_lines(tmp_path):
    images_dir = tmp_path / "images"
    _make_images(images_dir, names=("a.png",))
    out_dir = tmp_path / "out"
    prelabel.run_prelabel(images_dir, out_dir, predictor=_fake_predictor())

    manifest_path = out_dir / "review_manifest.csv"
    original_manifest = manifest_path.read_bytes()
    out_manifest = tmp_path / "out_bad.csv"

    # 顺序错 -> ValueError
    wrong_order = "\n".join(["hazardous", "recyclable", "kitchen", "other"]) + "\n"
    (out_dir / "labels" / "classes.txt").write_text(wrong_order, encoding="utf-8")
    with pytest.raises(ValueError) as ei:
        prelabel.import_review(out_dir, manifest_path, out_manifest, mark_confirmed=True)
    msg = str(ei.value)
    assert "hazardous" in msg
    assert str(list(CLASS_NAMES_EN)) in msg
    assert manifest_path.read_bytes() == original_manifest

    # 恢复 labels/classes.txt，改坏根目录 classes.txt（COCO 80 类前缀）
    correct_classes = "\n".join(CLASS_NAMES_EN) + "\n"
    (out_dir / "labels" / "classes.txt").write_text(correct_classes, encoding="utf-8")
    coco_like = "\n".join(["person", "bicycle", "car", "motorcycle"]) + "\n"
    (out_dir / "classes.txt").write_text(coco_like, encoding="utf-8")
    with pytest.raises(ValueError) as ei:
        prelabel.import_review(out_dir, manifest_path, out_manifest, mark_confirmed=True)
    msg = str(ei.value)
    assert "person" in msg
    assert manifest_path.read_bytes() == original_manifest

    # 恢复根 classes.txt，测试非法标签行（第 2 行报错消息含行号）
    (out_dir / "classes.txt").write_text(correct_classes, encoding="utf-8")
    label_a = out_dir / "labels" / "a.txt"
    bad_lines = [
        "5 0.5 0.5 0.2 0.2\n",
        "-1 0.5 0.5 0.2 0.2\n",
        "0 0.5 0.5 0.2\n",  # 少一列
        "0 3.5 0.5 0.2 0.2\n",  # cx 越界
        "0 0.5 0.5 0 0.2\n",  # w=0
    ]
    for bad_line in bad_lines:
        label_a.write_text("0 0.5 0.5 0.2 0.2\n" + bad_line, encoding="utf-8")
        with pytest.raises(ValueError) as ei:
            prelabel.import_review(
                out_dir, manifest_path, out_manifest, mark_confirmed=True
            )
        assert ":2:" in str(ei.value), f"错误消息应含行号 2: {ei.value}"
        assert manifest_path.read_bytes() == original_manifest


# ---------------------------------------------------------------------------
# 9. 增量导入、保持既有状态与 unmatched 报告
# ---------------------------------------------------------------------------
def test_import_review_incremental_and_unmatched_report(tmp_path):
    images_dir = tmp_path / "images"
    _make_images(images_dir, names=("a.png", "b.png"))
    out_dir = tmp_path / "out"
    prelabel.run_prelabel(images_dir, out_dir, predictor=_fake_predictor())

    label_a = out_dir / "labels" / "a.txt"
    label_b = out_dir / "labels" / "b.txt"
    label_a.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    label_b.unlink()  # b 第一轮缺审，保持 pending

    m1 = tmp_path / "m1.csv"
    r1 = prelabel.import_review(
        review_dir=out_dir,
        manifest_path=out_dir / "review_manifest.csv",
        out_manifest_path=m1,
        mark_confirmed=True,
        confirmed_by="carol",
    )
    assert r1["confirmed_rows"] == 1
    assert r1["pending_rows"] == 1

    # 新增游离标签文件并修改第一张图标签
    (out_dir / "labels" / "unknown_extra.txt").write_text(
        "1 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    label_a.write_text(
        "0 0.5 0.5 0.2 0.2\n3 0.25 0.25 0.1 0.1\n", encoding="utf-8"
    )

    m2 = tmp_path / "m2.csv"
    r2 = prelabel.import_review(
        review_dir=out_dir,
        manifest_path=m1,
        out_manifest_path=m2,
        mark_confirmed=False,
    )
    assert r2["total_rows"] == 2
    assert r2["imported_label_files"] == 1
    assert r2["confirmed_rows"] == 1
    assert r2["pending_rows"] == 1
    assert r2["missing_reviewed_label"] == 1
    assert "labels/unknown_extra.txt" in r2["unmatched_label_files"]
    assert all("\\" not in u for u in r2["unmatched_label_files"])

    rows2 = _read_csv_rows(m2)
    assert len(rows2) == 2
    row_a = next(r for r in rows2 if Path(r["image_path"]).stem == "a")
    row_b = next(r for r in rows2 if Path(r["image_path"]).stem == "b")
    assert row_a["review_status"] == "confirmed"
    assert row_a["source_label_origin"] == "model_prelabel_human_reviewed"
    assert row_a["confirmed_by"] == "carol"
    assert row_a["n_boxes"] == "2"
    assert len(Path(row_a["label_file"]).read_text(encoding="utf-8").splitlines()) == 2
    assert row_b["review_status"] == "pending"
    assert row_b["source_label_origin"] == "model_prelabel_pending"
    assert row_b["confirmed_by"] == ""

    # 报告文件落盘
    assert (tmp_path / "m2.import_report.json").is_file()


# ---------------------------------------------------------------------------
# 10. 进程内 CLI 子命令与 monkeypatch 预测器
# ---------------------------------------------------------------------------
def test_main_in_process_subcommands_and_monkeypatch_predict(tmp_path, monkeypatch, capsys):
    images_dir = tmp_path / "images"
    _make_images(images_dir, names=("a.png", "b.png"))
    out_dir = tmp_path / "out"
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"fake weights file")

    calls: list[dict] = []
    fake = _fake_predictor(record=calls)
    monkeypatch.setattr(prelabel, "predict_with_yolo", fake)

    rc = prelabel.main(
        [
            "run",
            "--images-dir",
            str(images_dir),
            "--out",
            str(out_dir),
            "--weights",
            str(weights),
            "--conf",
            "0.3",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert len(calls) == 1
    call = calls[0]
    assert call["weights"] == str(weights)
    assert call["conf"] == 0.3
    assert call["iou"] == 0.45
    assert call["imgsz"] == 640
    assert call["device"] == "cpu"
    assert call["workers"] == 0
    assert len(call["image_paths"]) == 2

    captured = capsys.readouterr().out
    assert f"PRELABEL_OUT={out_dir.resolve()}" in captured
    manifest_from_run = out_dir / "review_manifest.csv"
    assert manifest_from_run.is_file()
    assert (out_dir / "prelabel_report.json").is_file()

    reviewed = tmp_path / "reviewed.csv"
    rc = prelabel.main(
        [
            "import-review",
            "--review-dir",
            str(out_dir),
            "--manifest",
            str(manifest_from_run),
            "--out-manifest",
            str(reviewed),
            "--mark-confirmed",
            "--confirmed-by",
            "ci",
        ]
    )
    assert rc == 0
    assert (tmp_path / "reviewed.import_report.json").is_file()

    gate_report = tmp_path / "gate.json"
    rc = prelabel.main(
        [
            "check-gate",
            "--manifest",
            str(reviewed),
            "--out-report",
            str(gate_report),
        ]
    )
    assert rc == 0
    gate = json.loads(gate_report.read_text(encoding="utf-8"))
    assert gate["total"] == 2
    assert gate["eligible"] == 2
    assert gate["rejected_not_confirmed"] == 0


# ---------------------------------------------------------------------------
# 11. 手工篡改 CSV 不能绕过门禁
# ---------------------------------------------------------------------------
def test_eligible_for_export_blocks_manual_csv_tamper(tmp_path):
    valid_label = tmp_path / "valid.txt"
    valid_label.write_text(
        "0 0.5 0.5 0.2 0.2\n1 0.25 0.25 0.1 0.1\n", encoding="utf-8"
    )
    missing_label = tmp_path / "no_such_label.txt"
    invalid_label = tmp_path / "invalid.txt"
    invalid_label.write_text("5 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    row_a = _make_row(
        image_id="A",
        review_status="confirmed",
        source_label_origin="model_prelabel_human_reviewed",
        label_file=str(valid_label),
        n_boxes="2",
    )
    row_b = _make_row(
        image_id="B",
        review_status="confirmed",
        source_label_origin="model_prelabel_pending",
        label_file=str(valid_label),
    )
    row_c = _make_row(
        image_id="C",
        review_status="pending",
        source_label_origin="human_manual",
        label_file=str(valid_label),
    )
    row_d = _make_row(
        image_id="D",
        review_status="confirmed",
        source_label_origin="huawei_gt_mapped",
        split="test",
        label_file=str(valid_label),
    )
    row_e = _make_row(
        image_id="E",
        review_status="confirmed",
        source_label_origin="human_manual",
        label_file=str(missing_label),
    )

    rows = [row_a, row_b, row_c, row_d, row_e]
    eligible_rows, stats = prelabel.eligible_for_export(rows)

    assert [r["image_id"] for r in eligible_rows] == ["A"]
    assert stats["total"] == 5
    assert stats["eligible"] == 1
    assert stats["rejected_not_confirmed"] == 1
    assert stats["rejected_label_origin"] == 1
    assert stats["rejected_huawei_non_train"] == 1
    assert stats["rejected_missing_label"] == 1
    assert stats["rejected_invalid_label"] == 0
    rejected_sum = (
        stats["rejected_not_confirmed"]
        + stats["rejected_label_origin"]
        + stats["rejected_huawei_non_train"]
        + stats["rejected_missing_label"]
        + stats["rejected_invalid_label"]
    )
    assert rejected_sum + stats["eligible"] == stats["total"]

    row_f = _make_row(
        image_id="F",
        review_status="confirmed",
        source_label_origin="human_manual",
        label_file=str(invalid_label),
    )
    eligible_f, stats_f = prelabel.eligible_for_export([row_f])
    assert eligible_f == []
    assert stats_f["rejected_invalid_label"] == 1
    assert stats_f["total"] == 1


# ---------------------------------------------------------------------------
# 12. 可选真实 YOLO 冒烟（默认跳过）
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    os.environ.get("GS_RUN_YOLO_SMOKE") != "1", reason="optional real yolo smoke"
)
def test_optional_real_yolo_smoke(tmp_path):
    img_path = _write_png(tmp_path / "smoke.png", seed=3, shape=(240, 320, 3))
    weights = REPO_ROOT / "weights" / "yolov8n.pt"
    assert weights.is_file()
    result = prelabel.predict_with_yolo(
        str(weights), [str(img_path)], conf=0.25, device="cpu", workers=0
    )
    assert isinstance(result, list)
    assert len(result) == 1
    assert isinstance(result[0], list)
    for box in result[0]:
        assert isinstance(box, tuple)
        assert len(box) == 5
