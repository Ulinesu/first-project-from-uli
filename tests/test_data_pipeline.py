"""WO1 数据流水线单元测试：全合成小图、tmp_path IO、不联网、不训练。"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.data_pipeline import (
    MANIFEST_COLUMNS,
    assert_mapping_approved,
    assert_no_leakage,
    audit_dataset,
    clean_boxes_xyxy,
    compute_groups,
    compute_phash,
    convert_dataset,
    export_dataset,
    find_leakage,
    hamming,
    infer_batch_group_id,
    load_mapping,
    load_source_names,
    main,
    read_manifest,
    resolve_voc_xml,
    split_dataset,
    validate_mapping,
    write_dataset_stats,
    write_manifest,
)
from src.detector import imread_unicode, imwrite_unicode

REPO_ROOT = Path(__file__).resolve().parent.parent
MAPPING_PATH = REPO_ROOT / "configs" / "mapping_43_to_4.json"
DATA_YAML = REPO_ROOT / "configs" / "data.yaml"


# ---------------------------------------------------------------------------
# 合成数据辅助
# ---------------------------------------------------------------------------
def make_image(seed: int, *, width: int = 80, height: int = 60) -> np.ndarray:
    """生成有非平凡纹理/色块的 BGR uint8 图，不同 seed 的哈希/纹理不同。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[..., 0] = ((xx * 255) // max(1, width - 1) + seed * 17) % 256
    img[..., 1] = ((yy * 255) // max(1, height - 1) + seed * 29) % 256
    img[..., 2] = ((xx + yy) * 3 + seed * 43) % 256
    # 随机矩形块 + 固定噪声
    for _ in range(4):
        x0 = int(rng.integers(0, width - 8))
        y0 = int(rng.integers(0, height - 8))
        w = int(rng.integers(4, 18))
        h = int(rng.integers(4, 14))
        color = tuple(int(v) for v in rng.integers(0, 256, size=3))
        img[y0 : min(height, y0 + h), x0 : min(width, x0 + w)] = color
    noise = rng.integers(-12, 13, size=(height, width, 3))
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def save_image(path: Path, seed: int = 0, *, image: np.ndarray | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = make_image(seed) if image is None else image
    assert imwrite_unicode(path, arr)


def write_label(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(line.rstrip("\n") + "\n" for line in lines)
    path.write_text(text, encoding="utf-8")


def write_names_yaml(path: Path, names: list[str], *, nc: int | None = None) -> None:
    data = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "nc": len(names) if nc is None else nc,
        "names": names,
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _mapping_entries() -> list[dict]:
    return load_mapping(MAPPING_PATH)["entries"]


def _approved_mapping_copy(tmp_path: Path) -> Path:
    m = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
    m["review_status"] = "approved"
    p = tmp_path / "mapping_approved.json"
    p.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def _make_public4_tree(root: Path) -> None:
    img_dir = root / "images"
    lbl_dir = root / "labels"
    src_img = img_dir / "x1.png"
    save_image(src_img, 11)
    write_label(lbl_dir / "x1.txt", ["0 0.45 0.5 0.3 0.3"])


def _make_manifest_rows(
    root: Path,
    n: int,
    *,
    source: str = "public4",
    origin: str = "public_gt",
    review_status: str = "confirmed",
    extra_box: bool = True,
) -> list[dict]:
    """生成 n 张不同纹理图及标签 + 17 列 manifest 行（split/group 留空）。"""
    img_dir = root / "images" / "all"
    lbl_dir = root / "labels" / "all"
    rows = []
    for i in range(n):
        p = img_dir / f"img_{i:04d}.png"
        save_image(p, 1000 + i)
        cls = i % 4
        lines = [f"{cls} 0.35 0.35 0.25 0.25"]
        if extra_box:
            lines.append(f"{(cls + 1) % 4} 0.68 0.68 0.22 0.22")
        lab = lbl_dir / f"img_{i:04d}.txt"
        write_label(lab, lines)
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        ph = compute_phash(p)
        rows.append(
            {
                "image_id": sha,
                "rel_path": f"images/all/{p.name}",
                "image_path": str(p.resolve()),
                "source": source,
                "source_label_origin": origin,
                "orig_split": "unknown",
                "group_id": "",
                "sha256": sha,
                "phash": ph,
                "split": "",
                "label_file": str(lab.resolve()),
                "n_boxes": len(lines),
                "review_status": review_status,
                "verified_empty": "0",
                "confirmed_by": "test",
                "updated_at": "2026-01-01T00:00:00",
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 1. 映射 schema 与关键条目
# ---------------------------------------------------------------------------
def test_mapping_file_schema_valid_and_review_status_draft():
    m = load_mapping(MAPPING_PATH)
    validate_mapping(m)
    assert len(m["entries"]) == 44
    decisions = Counter(e["decision"] for e in m["entries"])
    assert decisions == {"D": 29, "C": 14, "X": 1}
    assert sorted(e["source_id"] for e in m["entries"]) == list(range(44))
    assert m["review_status"] in ("draft_pending_review", "approved")
    assert m["schema_version"] == 1
    assert m["target_classes"] == ["recyclable", "hazardous", "kitchen", "other"]

    by_id = {e["source_id"]: e for e in m["entries"]}
    assert by_id[9]["source_name_zh"] == "大骨頭"
    assert by_id[9]["decision"] == "D" and by_id[9]["target_id"] == 3
    assert by_id[39]["source_name_zh"] == "陶瓷器皿"
    assert by_id[39]["decision"] == "D" and by_id[39]["target_id"] == 3
    assert by_id[43]["source_name_zh"] == "魚骨"
    assert by_id[43]["decision"] == "D" and by_id[43]["target_id"] == 2
    assert by_id[33]["source_name_zh"] == "過期藥物"
    assert by_id[33]["decision"] == "D" and by_id[33]["target_id"] == 1
    assert by_id[2]["source_name_zh"] == "充電寶"
    assert by_id[2]["decision"] == "C" and by_id[2]["candidate_target_ids"] == [1]
    assert by_id[5]["source_name_zh"] == "垃圾桶"
    assert by_id[5]["decision"] == "X"
    assert by_id[24]["source_name_en"] == "Baffle"
    assert by_id[24]["decision"] == "C" and by_id[24]["enable"] is False

    assert_mapping_approved({**m, "review_status": "approved"})
    with pytest.raises(PermissionError, match="review_status 必须为 approved"):
        assert_mapping_approved({**m, "review_status": "draft_pending_review"})


# ---------------------------------------------------------------------------
# 2. 未审核映射门禁（且不得写出任何训练图片）
# ---------------------------------------------------------------------------
def test_mapping_gate_unapproved_raises_permission_error(tmp_path: Path):
    src = tmp_path / "src"
    save_image(src / "images" / "train" / "a.png", 1)
    write_label(src / "labels" / "train" / "a.txt", ["0 0.5 0.5 0.4 0.4"])
    names = [e["source_name_en"] for e in _mapping_entries()]
    names_path = tmp_path / "trash.names"
    names_path.write_text("\n".join(names) + "\n", encoding="utf-8")

    draft = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
    draft["review_status"] = "draft_pending_review"
    draft_path = tmp_path / "mapping_draft.json"
    draft_path.write_text(json.dumps(draft, ensure_ascii=False), encoding="utf-8")

    out = tmp_path / "out_clean"
    with pytest.raises(PermissionError):
        convert_dataset(
            src,
            out,
            source_kind="huawei43",
            mapping_path=draft_path,
            source_names_path=names_path,
        )
    # 门禁发生在任何写入前：既没有输出图，也没有创建该输出目录
    assert not out.exists()
    assert not (out / "images").exists()
    assert not (out / "labels").exists()


# ---------------------------------------------------------------------------
# 3. 按名称映射而非按位置；未知名称必须报错
# ---------------------------------------------------------------------------
def test_convert_by_name_not_position_and_unknown_name_fails(tmp_path: Path):
    mapping_path = _approved_mapping_copy(tmp_path)
    all_names = [e["source_name_en"] for e in _mapping_entries()]
    # 用部分类别构造小源：Book Paper(1)->0, Leftovers(3)->2, Plastic Toys(7)->0, Expired Medicine(33)->1
    chosen_ids = [1, 3, 7, 33]
    base_names = [all_names[i] for i in chosen_ids]

    def build_src(name: str, names: list[str], lines: list[str]) -> Path:
        root = tmp_path / name
        save_image(root / "images" / "train" / "s.png", 77)
        write_label(root / "labels" / "train" / "s.txt", lines)
        write_names_yaml(root / "data.yaml", names)
        return root

    src1 = build_src(
        "src_base",
        base_names,
        [
            "0 0.25 0.25 0.2 0.2",  # Book Paper -> 0
            "1 0.5 0.5 0.2 0.2",  # Leftovers -> 2
            "2 0.75 0.75 0.2 0.2",  # Plastic Toys -> 0
            "3 0.5 0.25 0.2 0.2",  # Expired Medicine -> 1
        ],
    )
    # 打乱 names 顺序，并同步重映射标签首列下标
    shuffled = [base_names[2], base_names[0], base_names[3], base_names[1]]
    remap = {base_names.index(n): shuffled.index(n) for n in shuffled}
    src2 = build_src(
        "src_shuffled",
        shuffled,
        [
            f"{remap[0]} 0.25 0.25 0.2 0.2",
            f"{remap[1]} 0.5 0.5 0.2 0.2",
            f"{remap[2]} 0.75 0.75 0.2 0.2",
            f"{remap[3]} 0.5 0.25 0.2 0.2",
        ],
    )

    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    r1 = convert_dataset(
        src1,
        out1,
        source_kind="huawei43",
        mapping_path=mapping_path,
        source_names_path=src1 / "data.yaml",
    )
    r2 = convert_dataset(
        src2,
        out2,
        source_kind="huawei43",
        mapping_path=mapping_path,
        source_names_path=src2 / "data.yaml",
    )
    assert r1["output_total_boxes"] == 4
    assert r1["output_boxes_per_class"] == r2["output_boxes_per_class"]
    assert r1["converted_by_D"] == r2["converted_by_D"] == 4
    assert r1["output_boxes_per_class"] == {"0": 2, "1": 1, "2": 1, "3": 0}
    rows1 = read_manifest(out1 / "clean_manifest.csv")
    rows2 = read_manifest(out2 / "clean_manifest.csv")
    assert len(rows1) == len(rows2) == 1
    text1 = Path(rows1[0]["label_file"]).read_text(encoding="utf-8").splitlines()
    text2 = Path(rows2[0]["label_file"]).read_text(encoding="utf-8").splitlines()
    assert Counter(text1) == Counter(text2)

    # 未知英文名 / 未知中文名都应在写出前抛 ValueError
    bad_names = base_names + ["Unknown Trash Class"]
    src_bad = build_src("src_bad", bad_names, ["0 0.5 0.5 0.2 0.2"])
    with pytest.raises(ValueError):
        convert_dataset(
            src_bad,
            tmp_path / "out_bad",
            source_kind="huawei43",
            mapping_path=mapping_path,
            source_names_path=src_bad / "data.yaml",
        )
    zh_bad = list(base_names)
    zh_bad[0] = "未知中文类别名"
    src_bad_zh = build_src("src_bad_zh", zh_bad, ["0 0.5 0.5 0.2 0.2"])
    with pytest.raises(ValueError):
        convert_dataset(
            src_bad_zh,
            tmp_path / "out_bad_zh",
            source_kind="huawei43",
            mapping_path=mapping_path,
            source_names_path=src_bad_zh / "data.yaml",
        )


# ---------------------------------------------------------------------------
# 4. C/X 门禁与 override 规则
# ---------------------------------------------------------------------------
def test_c_and_x_gates_and_override_rules(tmp_path: Path):
    mapping_path = _approved_mapping_copy(tmp_path)
    source_names = [
        "Book Paper",  # 0 D->0
        "Leftovers",  # 1 D->2
        "Disposable Fast Food Box",  # 2 C [0,3]
        "Power Bank",  # 3 C [1]
        "Trash Can",  # 4 X
    ]
    src = tmp_path / "src"
    rel = "images/train/c.png"
    save_image(src / rel, 21)
    write_label(
        src / "labels" / "train" / "c.txt",
        [
            "0 0.2 0.2 0.15 0.15",  # box_index 0 D
            "1 0.4 0.4 0.15 0.15",  # box_index 1 D
            "2 0.6 0.6 0.15 0.15",  # box_index 2 C fast food [0,3]
            "3 0.8 0.8 0.15 0.15",  # box_index 3 C power bank [1]
            "4 0.3 0.7 0.15 0.15",  # box_index 4 X trash can
        ],
    )
    names_path = tmp_path / "names.yaml"
    write_names_yaml(names_path, source_names)

    common = dict(
        source_kind="huawei43",
        mapping_path=mapping_path,
        source_names_path=names_path,
    )

    # 不传 override：只导出 D 类框
    r0 = convert_dataset(src, tmp_path / "out_no_ov", **common)
    assert r0["converted_by_D"] == 2
    assert r0["skipped_pending_C"] == 2
    assert r0["dropped_by_X"] == 1
    assert r0["dropped_by_X_by_source_class"] == {"Trash Can": 1}
    assert r0["output_total_boxes"] == 2
    assert r0["output_boxes_per_class"] == {"0": 1, "1": 0, "2": 1, "3": 0}

    # 合法 override：快餐盒->0、充电宝->1
    ov_ok = tmp_path / "ov_ok.csv"
    ov_ok.write_text(
        "rel_path,box_index,target_id\n"
        f"{rel},2,0\n"
        f"{rel},3,1\n",
        encoding="utf-8-sig",
    )
    r1 = convert_dataset(
        src, tmp_path / "out_ok", override_csv=ov_ok, **common
    )
    assert r1["skipped_pending_C"] == 0
    assert r1["converted_by_C_override"] == 2
    assert r1["dropped_by_X"] == 1
    assert r1["output_total_boxes"] == 4
    assert r1["output_boxes_per_class"] == {"0": 2, "1": 1, "2": 1, "3": 0}

    def run_bad(name: str, body: str, exc_type):
        p = tmp_path / f"{name}.csv"
        p.write_text("rel_path,box_index,target_id\n" + body, encoding="utf-8-sig")
        out = tmp_path / f"out_{name}"
        with pytest.raises(exc_type):
            convert_dataset(src, out, override_csv=p, **common)
        assert not out.exists()

    # 充电宝指定 0 不在候选 [1] 内 -> ValueError
    run_bad("cand", f"{rel},3,0\n", ValueError)
    # X 类给 override -> PermissionError
    run_bad("x_override", f"{rel},4,0\n", PermissionError)
    # D 类改目标 -> ValueError
    run_bad("d_override", f"{rel},0,1\n", ValueError)
    # 重复键 -> ValueError（在加载 override 阶段即抛）
    run_bad("dup", f"{rel},2,0\n{rel},2,3\n", ValueError)


# ---------------------------------------------------------------------------
# 5. 框越界裁剪/剔除、非法框、去重与读回合法性
# ---------------------------------------------------------------------------
def test_box_oob_clip_reject_and_dedup(tmp_path: Path):
    src = tmp_path / "src"
    save_image(src / "images" / "train" / "box.png", 31)
    write_label(
        src / "labels" / "train" / "box.txt",
        [
            # 轻微越界：x1 = (0.01 - 0.015)W = -0.005W，正好 0.5%，应裁剪保留
            "0 0.01 0.5 0.03 0.2",
            # 严重越界：w=2.0，左侧越界 50%，应剔除
            "1 0.5 0.5 2.0 0.2",
            # invalid w=0
            "2 0.5 0.5 0.0 0.2",
            # invalid 负 h
            "3 0.5 0.5 0.2 -0.1",
            # 两个完全重复的有效框
            "0 0.5 0.5 0.4 0.4",
            "0 0.5 0.5 0.4 0.4",
        ],
    )
    out = tmp_path / "out"
    r = convert_dataset(src, out, source_kind="public4")
    assert r["clipped_boxes"] == 1
    assert r["dropped_oob_boxes"] >= 1
    assert r["dropped_invalid_boxes"] >= 2
    assert r["duplicate_boxes_removed"] == 1
    assert r["output_total_boxes"] == 2

    rows = read_manifest(out / "clean_manifest.csv")
    assert len(rows) == 1 and rows[0]["n_boxes"] == 2
    lines = Path(rows[0]["label_file"]).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    for line in lines:
        parts = line.split()
        assert len(parts) == 5
        cls = int(parts[0])
        cx, cy, w, h = (float(x) for x in parts[1:])
        assert cls in (0, 1, 2, 3)
        assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0
        assert 0.0 < w <= 1.0 and 0.0 < h <= 1.0

    # 同一清洗逻辑纯函数入口也验证一次
    cleaned = clean_boxes_xyxy(
        [(-0.4, 0.0, 2.0, 20.0), (79.5, 0.0, 80.0, 20.0)],
        [0, 0],
        width=80,
        height=60,
    )
    assert cleaned["clipped_boxes"] == 1
    assert cleaned["dropped_too_small_boxes"] == 1
    assert len(cleaned["boxes"]) == 1


# ---------------------------------------------------------------------------
# 6. 坏图与空标签/keep-empty 的 pending 门禁
# ---------------------------------------------------------------------------
def test_corrupt_and_empty_images_handling(tmp_path: Path):
    src = tmp_path / "src"
    (src / "images").mkdir(parents=True)
    (src / "labels").mkdir(parents=True)
    (src / "images" / "bad.jpg").write_bytes(b"not an image")
    save_image(src / "images" / "empty.png", 41)
    write_label(src / "labels" / "empty.txt", [])

    # audit 不得崩溃，并计入 corrupt
    audit_out = tmp_path / "audit_out"
    ar = audit_dataset(src, audit_out, source_tag="campus")
    assert ar["corrupt_images_count"] == 1
    assert len(ar["corrupt_images"]) == 1
    assert "bad.jpg" in ar["corrupt_images"][0]
    assert ar["total_valid_boxes"] == 0

    # convert --keep-empty，未确认 -> pending + verified_empty=1
    out = tmp_path / "out"
    r = convert_dataset(
        src, out, source_kind="yolo_local", keep_empty=True, source_tag="campus"
    )
    assert r["corrupt_images_skipped"] == 1
    assert r["output_images"] == 1
    rows = read_manifest(out / "clean_manifest.csv")
    assert len(rows) == 1
    assert rows[0]["verified_empty"] == "1"
    assert rows[0]["review_status"] == "pending"
    assert rows[0]["n_boxes"] == 0
    assert Path(rows[0]["label_file"]).read_text(encoding="utf-8") == ""

    # 显式 --confirm-labels 才可将 yolo_local 空图转 confirmed
    out2 = tmp_path / "out_confirmed"
    convert_dataset(
        src,
        out2,
        source_kind="yolo_local",
        keep_empty=True,
        confirm_labels=True,
        source_tag="campus",
    )
    rows2 = read_manifest(out2 / "clean_manifest.csv")
    assert rows2[0]["review_status"] == "confirmed"
    assert rows2[0]["confirmed_by"] == "--confirm-labels"


# ---------------------------------------------------------------------------
# 7. pHash 微簇防链式扩张、组长上限、显式硬合并
# ---------------------------------------------------------------------------
def test_compute_groups_no_chain_explosion_and_size_cap():
    # 排序后为 A, B, C：B 并入 A 簇（leader 仍 A），C 到 leader A 距离 4 -> 新簇
    records = [
        {"sha256": "a" * 64, "phash": "0000000000000000", "group_id": ""},
        {"sha256": "b" * 64, "phash": "0000000000000003", "group_id": ""},
        {"sha256": "c" * 64, "phash": "000000000000000f", "group_id": ""},
    ]
    assert hamming(records[0]["phash"], records[1]["phash"]) == 2
    assert hamming(records[1]["phash"], records[2]["phash"]) == 2
    assert hamming(records[0]["phash"], records[2]["phash"]) == 4
    groups = compute_groups(records, phash_radius=2, max_group_size=20)
    assert groups[0] == groups[1]
    assert groups[2] != groups[0]

    # 30 条两两 hamming<=2，max_group_size=5 -> 每个自动微簇 <=5（共 6 组）
    recs30 = [
        {"sha256": f"{i:064x}", "phash": "ffffffffffffffff", "group_id": ""}
        for i in range(30)
    ]
    g30 = compute_groups(recs30, phash_radius=2, max_group_size=5)
    sizes = Counter(g30)
    assert len(sizes) == 6
    assert max(sizes.values()) <= 5
    assert all(v == 5 for v in sizes.values())

    # 10 条远 hash 但显式同 group_id -> 必须全部同最终组，允许超过 max_group_size
    recs_exp = []
    for i in range(10):
        ph = f"{((i * 0x9E3779B97F4A7C15) & ((1 << 64) - 1)):016x}"
        recs_exp.append(
            {"sha256": f"{1000 + i:064x}", "phash": ph, "group_id": "burst_batch_1"}
        )
    g_exp = compute_groups(recs_exp, phash_radius=2, max_group_size=3)
    assert len(set(g_exp)) == 1
    assert g_exp == [min(r["sha256"] for r in recs_exp)] * 10


# ---------------------------------------------------------------------------
# 8. split 7:2:1 确定性、比例、防泄漏与近 pHash 同组
# ---------------------------------------------------------------------------
def test_split_721_ratios_determinism_and_leakage(tmp_path: Path):
    rows = _make_manifest_rows(tmp_path / "src", 80)
    manifest = tmp_path / "manifest.csv"
    write_manifest(manifest, rows)

    def run_split(tag: str, manifest_path: Path):
        out_manifest = tmp_path / f"{tag}_manifest.csv"
        splits_dir = tmp_path / f"{tag}_splits"
        summary = split_dataset(
            [manifest_path],
            out_manifest,
            splits_dir,
            ratios="0.7,0.2,0.1",
            seed=42,
        )
        return out_manifest, summary

    m1, s1 = run_split("run1", manifest)
    m2, s2 = run_split("run2", manifest)
    # 改变输入行顺序，同 seed 应严格复现每行 split
    shuffled_rows = list(rows)
    shuffled_rows.reverse()
    shuffled_manifest = tmp_path / "manifest_shuffled.csv"
    write_manifest(shuffled_manifest, shuffled_rows)
    m3, s3 = run_split("run3", shuffled_manifest)

    def split_map(path: Path) -> dict[str, str]:
        return {r["rel_path"]: r["split"] for r in read_manifest(path)}

    map1 = split_map(m1)
    assert map1 == split_map(m2) == split_map(m3)
    assert len(map1) == 80

    counts = Counter(map1.values())
    assert counts["train"] > 0 and counts["val"] > 0 and counts["test"] > 0
    assert 0.58 <= counts["train"] / 80 <= 0.82
    assert 0.12 <= counts["val"] / 80 <= 0.28
    assert 0.02 <= counts["test"] / 80 <= 0.18

    out_rows = read_manifest(m1)
    leak = find_leakage(out_rows)
    assert leak["cross_split_sha256"] == []
    assert leak["cross_split_group_ids"] == []
    assert_no_leakage(out_rows)
    assert s1["leakage"]["cross_split_sha256"] == []
    assert s1["leakage"]["cross_split_group_ids"] == []
    assert s1["huawei_in_val_test"] == 0
    assert (tmp_path / "run1_splits" / "split_manifest.csv").is_file()
    for sp in ("train", "val", "test"):
        assert (tmp_path / "run1_splits" / f"{sp}.txt").is_file()
    assert (tmp_path / "run1_splits" / "split_summary.json").is_file()

    # 人为制造同 sha256 跨 split 泄漏
    bad_rows = [dict(r) for r in out_rows[:2]]
    bad_rows[1]["split"] = "val" if bad_rows[0]["split"] == "train" else "train"
    bad_rows[1]["sha256"] = bad_rows[0]["sha256"]
    bad_rows[1]["group_id"] = bad_rows[0]["group_id"]
    leak_sha = find_leakage(bad_rows)
    assert bad_rows[0]["sha256"] in leak_sha["cross_split_sha256"]
    with pytest.raises(AssertionError):
        assert_no_leakage(bad_rows)

    # 人为制造同 group_id 跨 split 泄漏
    bad_group = [dict(r) for r in out_rows[:2]]
    bad_group[1]["group_id"] = bad_group[0]["group_id"] = "g_shared"
    bad_group[1]["split"] = "val" if bad_group[0]["split"] == "train" else "train"
    leak_g = find_leakage(bad_group)
    assert "g_shared" in leak_g["cross_split_group_ids"]
    with pytest.raises(AssertionError):
        assert_no_leakage(bad_group)

    # 6 张 phash 相近 PNG（group_id 为空）应分到同一 split
    near_root = tmp_path / "near"
    near_rows = []
    base = make_image(999)
    for i in range(6):
        img = base.copy()
        # 轻微改变 1 个像素亮度，sha256 不同但 pHash 保持相同/<=2
        img[0, i] = np.clip(img[0, i].astype(np.int16) + (i + 1), 0, 255).astype(np.uint8)
        p = near_root / "images" / f"near_{i}.png"
        save_image(p, image=img)
        lab = near_root / "labels" / f"near_{i}.txt"
        write_label(lab, ["0 0.4 0.4 0.2 0.2"])
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        ph = compute_phash(p)
        near_rows.append(
            {
                "image_id": sha,
                "rel_path": f"images/near_{i}.png",
                "image_path": str(p.resolve()),
                "source": "public4",
                "source_label_origin": "public_gt",
                "orig_split": "unknown",
                "group_id": "",
                "sha256": sha,
                "phash": ph,
                "split": "",
                "label_file": str(lab.resolve()),
                "n_boxes": 1,
                "review_status": "confirmed",
                "verified_empty": "0",
                "confirmed_by": "test",
                "updated_at": "2026-01-01T00:00:00",
            }
        )
    near_manifest = tmp_path / "near_manifest.csv"
    write_manifest(near_manifest, near_rows)
    near_out = tmp_path / "near_out_manifest.csv"
    near_splits = tmp_path / "near_splits"
    ns = split_dataset(
        [near_manifest], near_out, near_splits, ratios="0.7,0.2,0.1", seed=42
    )
    near_out_rows = read_manifest(near_out)
    assert len({r["split"] for r in near_out_rows}) == 1
    assert len({r["group_id"] for r in near_out_rows}) == 1
    assert ns["total_images"] == 6


# ---------------------------------------------------------------------------
# 9. 小样本 split 不崩溃
# ---------------------------------------------------------------------------
def test_small_sample_split_no_crash(tmp_path: Path):
    rows3 = _make_manifest_rows(tmp_path / "src3", 3, extra_box=False)
    m3 = tmp_path / "m3.csv"
    write_manifest(m3, rows3)
    om3 = tmp_path / "om3.csv"
    s3 = split_dataset([m3], om3, tmp_path / "splits3", seed=42)
    r3 = read_manifest(om3)
    counts = Counter(r["split"] for r in r3)
    assert counts == {"train": 1, "val": 1, "test": 1}
    assert s3["small_sample_warning"] is False
    assert s3["non_empty_fix_moves"] >= 0

    rows2 = _make_manifest_rows(tmp_path / "src2", 2, extra_box=False)
    # 强制两个不同组（远 phash），验证 G==2 时 train 非空且给出小样本提示
    rows2[0]["phash"] = "0" * 16
    rows2[1]["phash"] = "f" * 16
    m2 = tmp_path / "m2.csv"
    write_manifest(m2, rows2)
    om2 = tmp_path / "om2.csv"
    s2 = split_dataset([m2], om2, tmp_path / "splits2", seed=42)
    r2 = read_manifest(om2)
    counts2 = Counter(r["split"] for r in r2)
    assert counts2["train"] >= 1
    assert s2["small_sample_warning"] is True
    assert "warnings" in s2


# ---------------------------------------------------------------------------
# 10. 华为只进 train 与训练集配额上限
# ---------------------------------------------------------------------------
def test_huawei_train_only_and_cap(tmp_path: Path):
    root = tmp_path / "mix"
    rows = []
    # 校园 1 图，20 个 class0 框
    campus_img = root / "images" / "campus_0.png"
    save_image(campus_img, 501)
    campus_lab = root / "labels" / "campus_0.txt"
    campus_lines = []
    for i in range(20):
        x = 0.1 + (i % 5) * 0.1
        y = 0.1 + (i // 5) * 0.1
        campus_lines.append(f"0 {x:.3f} {y:.3f} 0.05 0.05")
    write_label(campus_lab, campus_lines)
    sha_c = hashlib.sha256(campus_img.read_bytes()).hexdigest()
    rows.append(
        {
            "image_id": sha_c,
            "rel_path": "images/campus_0.png",
            "image_path": str(campus_img.resolve()),
            "source": "campus",
            "source_label_origin": "human_manual",
            "orig_split": "unknown",
            "group_id": "",
            "sha256": sha_c,
            "phash": compute_phash(campus_img),
            "split": "",
            "label_file": str(campus_lab.resolve()),
            "n_boxes": 20,
            "review_status": "confirmed",
            "verified_empty": "0",
            "confirmed_by": "test",
            "updated_at": "2026-01-01T00:00:00",
        }
    )
    # 华为 25 图，每图 2 个 class0 框，共 50 个
    for i in range(25):
        p = root / "images" / f"hw_{i:02d}.png"
        save_image(p, 600 + i)
        lab = root / "labels" / f"hw_{i:02d}.txt"
        write_label(lab, ["0 0.3 0.3 0.2 0.2", "0 0.7 0.7 0.2 0.2"])
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        rows.append(
            {
                "image_id": sha,
                "rel_path": f"images/hw_{i:02d}.png",
                "image_path": str(p.resolve()),
                "source": "huawei43",
                "source_label_origin": "huawei_gt_mapped",
                "orig_split": "unknown",
                "group_id": "",
                "sha256": sha,
                "phash": compute_phash(p),
                "split": "",
                "label_file": str(lab.resolve()),
                "n_boxes": 2,
                "review_status": "confirmed",
                "verified_empty": "0",
                "confirmed_by": "test",
                "updated_at": "2026-01-01T00:00:00",
            }
        )
    manifest = tmp_path / "manifest.csv"
    write_manifest(manifest, rows)
    out_manifest = tmp_path / "split_manifest.csv"
    summary = split_dataset(
        [manifest],
        out_manifest,
        tmp_path / "splits",
        seed=42,
        huawei_max_train_ratio=0.2,
    )
    out_rows = read_manifest(out_manifest)
    hw_rows = [r for r in out_rows if r["source"] == "huawei43"]
    assert all(r["split"] == "train" for r in hw_rows)
    assert summary["huawei_in_val_test"] == 0
    cap_info = summary["huawei_train_cap_info"]["0"]
    assert cap_info["campus_train_boxes"] == 20
    assert cap_info["cap"] == 4
    assert cap_info["actual_huawei_boxes"] <= 4
    # 重新从标签文件核算实际华为 class0 训练框数
    actual = 0
    for r in hw_rows:
        for line in Path(r["label_file"]).read_text(encoding="utf-8").splitlines():
            toks = line.split()
            if toks and toks[0] == "0":
                actual += 1
    assert actual <= 4
    assert summary["excluded_huawei_over_cap"] > 0

    # 校园某类框数为 0 -> 该类华为框全部挡在输出之外
    root2 = tmp_path / "mix_zero"
    rows2 = []
    # 校园图只有 class0（无 class1）
    ci = root2 / "images" / "campus_0.png"
    save_image(ci, 701)
    cl = root2 / "labels" / "campus_0.txt"
    write_label(cl, ["0 0.5 0.5 0.2 0.2"] * 5)
    sc = hashlib.sha256(ci.read_bytes()).hexdigest()
    rows2.append(
        {
            "image_id": sc,
            "rel_path": "images/campus_0.png",
            "image_path": str(ci.resolve()),
            "source": "campus",
            "source_label_origin": "human_manual",
            "orig_split": "unknown",
            "group_id": "",
            "sha256": sc,
            "phash": compute_phash(ci),
            "split": "",
            "label_file": str(cl.resolve()),
            "n_boxes": 5,
            "review_status": "confirmed",
            "verified_empty": "0",
            "confirmed_by": "test",
            "updated_at": "2026-01-01T00:00:00",
        }
    )
    for i in range(10):
        p = root2 / "images" / f"hw_{i:02d}.png"
        save_image(p, 800 + i)
        lab = root2 / "labels" / f"hw_{i:02d}.txt"
        write_label(lab, ["1 0.5 0.5 0.2 0.2"])
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        rows2.append(
            {
                "image_id": sha,
                "rel_path": f"images/hw_{i:02d}.png",
                "image_path": str(p.resolve()),
                "source": "huawei43",
                "source_label_origin": "huawei_gt_mapped",
                "orig_split": "unknown",
                "group_id": "",
                "sha256": sha,
                "phash": compute_phash(p),
                "split": "",
                "label_file": str(lab.resolve()),
                "n_boxes": 1,
                "review_status": "confirmed",
                "verified_empty": "0",
                "confirmed_by": "test",
                "updated_at": "2026-01-01T00:00:00",
            }
        )
    m2 = tmp_path / "manifest2.csv"
    write_manifest(m2, rows2)
    om2 = tmp_path / "split_manifest2.csv"
    s2 = split_dataset(
        [m2], om2, tmp_path / "splits2", seed=42, huawei_max_train_ratio=0.2
    )
    r2 = read_manifest(om2)
    hw2 = [r for r in r2 if r["source"] == "huawei43"]
    assert hw2 == []
    info1 = s2["huawei_train_cap_info"]["1"]
    assert info1["campus_train_boxes"] == 0
    assert info1["cap"] == 0
    assert info1["actual_huawei_boxes"] == 0
    assert s2["excluded_huawei_over_cap"] == 10


# ---------------------------------------------------------------------------
# 11. export 门禁、反绕过、目录结构、overwrite 保护
# ---------------------------------------------------------------------------
def _build_export_cases(tmp_path: Path):
    base = tmp_path / "export_src"
    cases = []

    def add_case(name, split, review, origin, source, label_lines, verified="0"):
        img = base / "images" / f"{name}.png"
        save_image(img, 900 + len(cases))
        lab = base / "labels" / f"{name}.txt"
        write_label(lab, label_lines)
        rows = label_lines
        cases.append(
            {
                "name": name,
                "split": split,
                "review_status": review,
                "source_label_origin": origin,
                "source": source,
                "image_path": str(img.resolve()),
                "label_file": str(lab.resolve()),
                "verified_empty": verified,
                "n_boxes": len(rows),
            }
        )

    add_case("ok_train_a", "train", "confirmed", "model_prelabel_human_reviewed", "campus",
             ["0 0.3 0.3 0.2 0.2", "1 0.7 0.7 0.2 0.2"])
    add_case("ok_val_b", "val", "confirmed", "public_gt", "public4",
             ["2 0.5 0.5 0.3 0.3"])
    add_case("bad_origin_pending", "train", "confirmed", "model_prelabel_pending", "campus",
             ["0 0.5 0.5 0.2 0.2"])
    add_case("pending_row", "train", "pending", "model_prelabel_pending", "campus",
             ["0 0.5 0.5 0.2 0.2"])
    add_case("rejected_row", "train", "rejected", "human_manual", "campus",
             ["0 0.5 0.5 0.2 0.2"])
    add_case("huawei_val", "val", "confirmed", "huawei_gt_mapped", "huawei43",
             ["0 0.5 0.5 0.2 0.2"])
    add_case("empty_verified", "test", "confirmed", "public_gt", "public4", [], "1")
    add_case("empty_unverified", "test", "confirmed", "public_gt", "public4", [], "0")

    rows = []
    for c in cases:
        sha = hashlib.sha256(Path(c["image_path"]).read_bytes()).hexdigest()
        rows.append(
            {
                "image_id": sha,
                "rel_path": f"images/{c['name']}.png",
                "image_path": c["image_path"],
                "source": c["source"],
                "source_label_origin": c["source_label_origin"],
                "orig_split": "unknown",
                "group_id": "",
                "sha256": sha,
                "phash": compute_phash(c["image_path"]),
                "split": c["split"],
                "label_file": c["label_file"],
                "n_boxes": c["n_boxes"],
                "review_status": c["review_status"],
                "verified_empty": c["verified_empty"],
                "confirmed_by": "test",
                "updated_at": "2026-01-01T00:00:00",
            }
        )
    manifest = tmp_path / "export_manifest_in.csv"
    write_manifest(manifest, rows)
    return manifest, cases


def test_export_gate_and_overwrite_protection(tmp_path: Path):
    manifest, _ = _build_export_cases(tmp_path)
    out_dir = tmp_path / "datasets_yolo"
    before_data_yaml = DATA_YAML.read_bytes() if DATA_YAML.exists() else None

    rc = main(
        [
            "export",
            "--manifest",
            str(manifest),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "images" / "train").is_dir()
    assert (out_dir / "images" / "val").is_dir()
    assert (out_dir / "images" / "test").is_dir()
    assert (out_dir / "labels" / "train").is_dir()
    assert (out_dir / "labels" / "val").is_dir()
    assert (out_dir / "labels" / "test").is_dir()
    assert (out_dir / "classes.txt").read_text(encoding="utf-8").splitlines() == [
        "recyclable",
        "hazardous",
        "kitchen",
        "other",
    ]
    # 绝不创建或修改 configs/data.yaml
    after_data_yaml = DATA_YAML.read_bytes() if DATA_YAML.exists() else None
    assert after_data_yaml == before_data_yaml
    assert not (out_dir / "data.yaml").exists()

    exported = read_manifest(out_dir / "export_manifest.csv")
    exported_names = sorted(Path(r["image_path"]).stem for r in exported)
    # ok_train_a + ok_val_b + empty_verified 成功导出
    assert len(exported) == 3
    assert any(n.startswith("campus_") for n in exported_names)
    assert any(n.startswith("public4_") for n in exported_names)
    assert {r["split"] for r in exported} == {"train", "val", "test"}

    report = json.loads((out_dir / "export_report.json").read_text(encoding="utf-8"))
    gate = report["review_gate"]
    assert gate["rejected_by_origin_gate"] == 1  # 手改 confirmed 但 origin=pending
    assert gate["rejected_huawei_non_train"] == 1
    assert gate["rejected_not_confirmed"] == 2
    assert gate["skipped_zero_box_unverified"] == 1

    empty_rows = [r for r in exported if r["verified_empty"] == "1"]
    assert len(empty_rows) == 1
    assert Path(empty_rows[0]["label_file"]).read_text(encoding="utf-8") == ""
    assert empty_rows[0]["n_boxes"] == 0
    # empty_unverified 未被导出
    assert not any("empty_unverified" in r["rel_path"] for r in exported)
    assert not any("huawei_val" in r["rel_path"] for r in exported)
    assert not any("bad_origin_pending" in r["rel_path"] for r in exported)

    # 非空目录无 --overwrite 必须拒绝
    manifest2 = tmp_path / "dummy.csv"
    write_manifest(manifest2, exported[:1])
    with pytest.raises(FileExistsError):
        main(["export", "--manifest", str(manifest2), "--out-dir", str(out_dir)])
    # 有 --overwrite 允许（且不破坏无关文件）
    unrelated = out_dir / "keep_me.txt"
    unrelated.write_text("keep", encoding="utf-8")
    rc2 = main(
        [
            "export",
            "--manifest",
            str(manifest),
            "--out-dir",
            str(out_dir),
            "--overwrite",
        ]
    )
    assert rc2 == 0
    assert unrelated.read_text(encoding="utf-8") == "keep"


def test_export_label_validation_and_train_empty(tmp_path: Path):
    # 标签校验：非法行丢弃，重复框去重；有效行为 0 且未确认空 -> 不导出
    src = tmp_path / "src"
    img = src / "images" / "a.png"
    save_image(img, 71)
    lab = src / "labels" / "a.txt"
    write_label(
        lab,
        [
            "0 0.5 0.5 0.3 0.3",
            "0 0.5 0.5 0.3 0.3",  # duplicate
            "4 0.5 0.5 0.2 0.2",  # bad cls
            "1 0.5 0.5 2.0 0.2",  # bad w
            "2 0.5 0.5",  # bad columns
        ],
    )
    sha = hashlib.sha256(img.read_bytes()).hexdigest()
    row = {
        "image_id": sha,
        "rel_path": "images/a.png",
        "image_path": str(img.resolve()),
        "source": "campus",
        "source_label_origin": "human_manual",
        "orig_split": "unknown",
        "group_id": "",
        "sha256": sha,
        "phash": compute_phash(img),
        "split": "train",
        "label_file": str(lab.resolve()),
        "n_boxes": 5,
        "review_status": "confirmed",
        "verified_empty": "0",
        "confirmed_by": "test",
        "updated_at": "2026-01-01T00:00:00",
    }
    manifest = tmp_path / "m.csv"
    write_manifest(manifest, [row])
    out = tmp_path / "out"
    r = export_dataset(manifest, out)
    assert r["exported_rows"] == 1
    assert r["exported_boxes"] == 1
    assert r["review_gate"]["invalid_label_lines_dropped"] == 3
    assert r["review_gate"]["duplicate_boxes_removed"] == 1
    exp = read_manifest(out / "export_manifest.csv")
    lines = Path(exp[0]["label_file"]).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and lines[0].startswith("0 ")

    # 无 train 行 -> RuntimeError 且不写出伪训练集
    row2 = dict(row)
    row2["split"] = "val"
    m2 = tmp_path / "m2.csv"
    write_manifest(m2, [row2])
    out2 = tmp_path / "out2"
    with pytest.raises(RuntimeError, match="训练集为空"):
        export_dataset(m2, out2)
    assert not out2.exists()


# ---------------------------------------------------------------------------
# 12. dataset_stats.csv 与 export_manifest 实际标签逐行统计一致
# ---------------------------------------------------------------------------
def test_dataset_stats_csv_counts_match_export(tmp_path: Path):
    manifest, _ = _build_export_cases(tmp_path)
    out = tmp_path / "yolo_out"
    stats_csv = tmp_path / "stats" / "dataset_stats.csv"
    report = export_dataset(manifest, out, stats_csv=stats_csv)
    assert stats_csv.is_file()
    by_source = stats_csv.with_name(stats_csv.stem + "_by_source.csv")
    summary_json = stats_csv.with_name(stats_csv.stem + "_summary.json")
    assert by_source.is_file() and summary_json.is_file()

    exported = read_manifest(out / "export_manifest.csv")
    # 直接从导出 manifest 的 label_file 逐行统计真实值
    split_imgs = {sp: set() for sp in ("train", "val", "test")}
    split_boxes = {sp: [0, 0, 0, 0] for sp in ("train", "val", "test")}
    split_cls_imgs = {sp: [set(), set(), set(), set()] for sp in ("train", "val", "test")}
    for idx, row in enumerate(exported):
        sp = row["split"]
        split_imgs[sp].add(idx)
        for line in Path(row["label_file"]).read_text(encoding="utf-8").splitlines():
            toks = line.split()
            if not toks:
                continue
            c = int(toks[0])
            split_boxes[sp][c] += 1
            split_cls_imgs[sp][c].add(idx)

    actual_total_boxes = sum(sum(v) for v in split_boxes.values())
    with open(stats_csv, "r", encoding="utf-8-sig", newline="") as f:
        main_rows = list(csv.DictReader(f))
    assert len(main_rows) == 5
    assert [r["class_id"] for r in main_rows] == ["0", "1", "2", "3", "-1"]
    assert main_rows[-1]["class_name_en"] == "total"
    assert main_rows[-1]["class_name_zh"] == "合计"
    for c in range(4):
        row = main_rows[c]
        assert row["class_name_en"] == ["recyclable", "hazardous", "kitchen", "other"][c]
        for sp in ("train", "val", "test"):
            assert int(row[f"{sp}_boxes"]) == split_boxes[sp][c]
            assert int(row[f"{sp}_images"]) == len(split_cls_imgs[sp][c])
        assert int(row["total_boxes"]) == sum(split_boxes[sp][c] for sp in ("train", "val", "test"))
        assert int(row["total_images"]) == sum(
            len(split_cls_imgs[sp][c]) for sp in ("train", "val", "test")
        )
    total_row = main_rows[-1]
    assert int(total_row["total_boxes"]) == actual_total_boxes
    for sp in ("train", "val", "test"):
        assert int(total_row[f"{sp}_images"]) == len(split_imgs[sp])
        assert int(total_row[f"{sp}_boxes"]) == sum(split_boxes[sp])
    assert int(total_row["total_images"]) == len(exported)
    # 合计行图像数按行独立计数，不等于四类图像数相加（若多标签图存在）
    assert int(total_row["total_images"]) == len(split_imgs["train"]) + len(
        split_imgs["val"]
    ) + len(split_imgs["test"])

    with open(by_source, "r", encoding="utf-8-sig", newline="") as f:
        long_rows = list(csv.DictReader(f))
    assert long_rows
    assert sum(int(r["box_count"]) for r in long_rows) == actual_total_boxes
    sources = {r["source"] for r in exported}
    assert {r["source"] for r in long_rows} == sources
    # 每个 source × split × class 都有一行
    assert len(long_rows) == len(sources) * 3 * 4

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary["total_images"] == len(exported)
    assert summary["total_boxes"] == actual_total_boxes
    assert summary["review_gate"]["rejected_by_origin_gate"] == 1
    assert report["stats_csv"] == str(stats_csv)

    # stats 子命令从 export_manifest 重算，并按 source 过滤
    campus_stats = tmp_path / "campus_stats.csv"
    rc = main(
        [
            "stats",
            "--manifest",
            str(out / "export_manifest.csv"),
            "--stats-csv",
            str(campus_stats),
            "--source",
            "campus",
        ]
    )
    assert rc == 0
    with open(campus_stats, "r", encoding="utf-8-sig", newline="") as f:
        crows = list(csv.DictReader(f))
    assert int(crows[-1]["total_images"]) == sum(
        1 for r in exported if r["source"] == "campus"
    )
    # campus 来源只有 train 的 ok_train_a（2 个框）
    assert int(crows[-1]["total_boxes"]) == 2


# ---------------------------------------------------------------------------
# 13. 中文路径、zip 审计与 Zip Slip 防护
# ---------------------------------------------------------------------------
def test_zip_audit_zipslip_and_chinese_paths(tmp_path: Path):
    # 中文目录/中文文件名 audit + convert
    zh_root = tmp_path / "中文测试目录"
    zh_src = zh_root / "源数据"
    zimg = zh_src / "images" / "中文图片.png"
    zlab = zh_src / "labels" / "中文图片.txt"
    save_image(zimg, 88)
    write_label(zlab, ["0 0.5 0.5 0.4 0.4"])
    zh_out = zh_root / "审计报告"
    ar = audit_dataset(zh_src, zh_out, source_tag="campus", include_unlabeled=False)
    assert ar["image_count_scanned"] == 1
    assert ar["total_valid_boxes"] == 1
    assert ar["corrupt_images_count"] == 0
    assert (zh_out / "audit_report.json").is_file()
    assert (zh_out / "source_audit_manifest.csv").is_file()
    zh_clean = zh_root / "干净池"
    cr = convert_dataset(zh_src, zh_clean, source_kind="public4", source_tag="campus")
    assert cr["output_images"] == 1
    assert cr["output_total_boxes"] == 1
    rows = read_manifest(zh_clean / "clean_manifest.csv")
    assert rows[0]["rel_path"] == "images/中文图片.png"
    assert Path(rows[0]["label_file"]).is_file()
    assert Path(rows[0]["image_path"]).is_file()

    # 正常 zip：audit --src x.zip --extract-to ...
    zip_src = tmp_path / "zip_src"
    save_image(zip_src / "images" / "z1.png", 123)
    write_label(zip_src / "labels" / "z1.txt", ["1 0.4 0.4 0.3 0.3"])
    write_names_yaml(zip_src / "data.yaml", ["recyclable waste", "hazardous waste", "kitchen waste", "other waste"])
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(zip_src.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(zip_src).as_posix())
    extract_to = tmp_path / "extracted_good"
    zip_out = tmp_path / "zip_audit_out"
    rc = main(
        [
            "audit",
            "--src",
            str(good_zip),
            "--extract-to",
            str(extract_to),
            "--out",
            str(zip_out),
            "--source-tag",
            "campus",
        ]
    )
    assert rc == 0
    zr = json.loads((zip_out / "audit_report.json").read_text(encoding="utf-8"))
    assert zr["zip_sha256"] == hashlib.sha256(good_zip.read_bytes()).hexdigest()
    assert zr["zip_bytes"] == good_zip.stat().st_size
    assert zr["image_count_scanned"] == 1
    assert zr["total_valid_boxes"] == 1
    assert zr["names_source"] == "yaml"
    assert any("data.yaml" in p for p in zr["yaml_name_files"])

    # 恶意 zip：'../evil.txt' 必须抛 ValueError 且不解压
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../evil.txt", "evil")
        zf.writestr("images/ok.png", b"not important")
    bad_extract = tmp_path / "extract_evil"
    bad_out = tmp_path / "evil_out"
    with pytest.raises(ValueError):
        main(
            [
                "audit",
                "--src",
                str(bad_zip),
                "--extract-to",
                str(bad_extract),
                "--out",
                str(bad_out),
            ]
        )
    assert not (tmp_path / "evil.txt").exists()
    assert not bad_extract.exists() or not any(bad_extract.iterdir())


# ---------------------------------------------------------------------------
# WO1b-1. 拍摄批次硬分组贯通 convert/audit，split 不跨集
# ---------------------------------------------------------------------------
def test_batch_group_id_convert_and_split_no_cross_split(tmp_path: Path):
    # 辅助函数规则单测
    assert (
        infer_batch_group_id(
            "20270110_食堂_午餐/images/a.jpg", "/data/campus_raw", "campus"
        )
        == "campus/20270110_食堂_午餐"
    )
    assert infer_batch_group_id("a.jpg", "/data/campus_raw", "campus") == ""
    assert infer_batch_group_id("images/a.jpg", "/data/campus_raw", "campus") == ""
    assert (
        infer_batch_group_id("a.jpg", "/data/20270110_食堂_午餐", "campus")
        == "campus/20270110_食堂_午餐"
    )
    assert infer_batch_group_id("images/a.jpg", "/data/batch.zip", "campus") == "campus/batch"
    assert (
        infer_batch_group_id("batch/images/a.jpg", "/data/whatever.zip", "campus")
        == "campus/batch"
    )

    src = tmp_path / "campus_raw"
    batches = [
        "20270110_食堂_午餐",
        "20270111_教学楼_课间",
        "20270112_操场_体育课",
    ]
    for bi, batch in enumerate(batches):
        for j in range(6):
            img_path = src / batch / "images" / f"b{bi}_{j}.png"
            rng = np.random.default_rng(5000 + bi * 100 + j)
            noise = rng.integers(0, 256, size=(60, 80, 3), dtype=np.uint8)
            assert imwrite_unicode(img_path, noise)
            write_label(
                src / batch / "labels" / f"b{bi}_{j}.txt",
                ["0 0.4 0.4 0.3 0.3"],
            )

    out = tmp_path / "clean"
    r = convert_dataset(
        src,
        out,
        source_kind="yolo_local",
        confirm_labels=True,
    )
    assert r["output_images"] == 18
    rows = read_manifest(out / "clean_manifest.csv")
    assert len(rows) == 18
    for batch in batches:
        batch_rows = [row for row in rows if f"/{batch}/" in f"/{row['rel_path']}"]
        assert len(batch_rows) == 6
        gids = {row["group_id"] for row in batch_rows}
        assert gids == {f"campus/{batch}"}
        assert all(gid for gid in gids)
        # 随机纹理 pHash 确实差异明显（验证不是靠近 pHash 误打误撞同组）
        phashes = [row["phash"] for row in batch_rows]
        assert all(
            hamming(phashes[i], phashes[j]) > 10
            for i in range(len(phashes))
            for j in range(i + 1, len(phashes))
        )

    # audit 也贯通批次硬分组
    audit_out = tmp_path / "audit_batches"
    ar = audit_dataset(src, audit_out, source_tag="campus")
    audit_rows = read_manifest(audit_out / "source_audit_manifest.csv")
    assert len(audit_rows) == 18
    for batch in batches:
        batch_rows = [row for row in audit_rows if f"/{batch}/" in f"/{row['rel_path']}"]
        assert {row["group_id"] for row in batch_rows} == {f"campus/{batch}"}
    assert ar["blur_candidate_count"] >= 0

    out_manifest = tmp_path / "split_manifest.csv"
    summary = split_dataset(
        [out / "clean_manifest.csv"],
        out_manifest,
        tmp_path / "splits",
        ratios="0.7,0.2,0.1",
        seed=42,
    )
    split_rows = read_manifest(out_manifest)
    assert len(split_rows) == 18
    # 任意最终 group_id 的全部行绝不跨 train/val/test
    for gid in {row["group_id"] for row in split_rows}:
        assert len({row["split"] for row in split_rows if row["group_id"] == gid}) == 1
    for batch in batches:
        batch_rows = [
            row for row in split_rows if f"/{batch}/" in f"/{row['rel_path']}"
        ]
        assert len(batch_rows) == 6
        # 同一拍摄批次的 6 张图最终仍属于同一个全局组与同一个 split
        assert len({row["group_id"] for row in batch_rows}) == 1
        splits = {row["split"] for row in batch_rows}
        assert len(splits) == 1, f"批次 {batch} 跨 split: {splits}"
    assert summary["leakage"]["cross_split_group_ids"] == []


# ---------------------------------------------------------------------------
# WO1b-2. audit 拉普拉斯方差模糊候选清单（只列清单，不删图）
# ---------------------------------------------------------------------------
def test_audit_blur_candidates_list_only(tmp_path: Path):
    src = tmp_path / "blur_src"
    yy, xx = np.mgrid[0:60, 0:80]
    checker = (((yy // 8 + xx // 8) % 2) * 255).astype(np.uint8)
    clear = cv2.cvtColor(checker, cv2.COLOR_GRAY2BGR)
    blurred = cv2.GaussianBlur(clear, (31, 31), 0)

    clear_path = src / "images" / "train" / "clear.png"
    blur_path = src / "images" / "train" / "blurred.png"
    save_image(clear_path, image=clear)
    save_image(blur_path, image=blurred)
    write_label(src / "labels" / "train" / "clear.txt", ["0 0.5 0.5 0.3 0.3"])
    write_label(src / "labels" / "train" / "blurred.txt", ["0 0.5 0.5 0.3 0.3"])

    out = tmp_path / "blur_audit_out"
    report = audit_dataset(
        src,
        out,
        source_tag="campus",
        blur_threshold=60.0,
    )
    assert report["blur_threshold"] == 60.0
    csv_path = Path(report["blur_candidates_csv"])
    assert csv_path.is_absolute() and csv_path == (out / "blur_candidates.csv").resolve()
    assert csv_path.is_file()
    assert report["blur_candidate_count"] == 1
    assert "未自动删除" in report["blur_note"]
    assert "模糊清单仅供人工删留参考" in report["blur_note"]

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == [
            "rel_path",
            "image_path",
            "laplacian_var",
            "is_blur_candidate",
        ]
        csv_rows = list(reader)
    assert len(csv_rows) == 2
    vars_sorted = [float(r["laplacian_var"]) for r in csv_rows]
    assert vars_sorted == sorted(vars_sorted)
    assert csv_rows[0]["rel_path"].endswith("blurred.png")
    assert float(csv_rows[0]["laplacian_var"]) < 60.0
    assert csv_rows[0]["is_blur_candidate"] == "1"
    assert csv_rows[1]["rel_path"].endswith("clear.png")
    assert float(csv_rows[1]["laplacian_var"]) > float(csv_rows[0]["laplacian_var"])
    assert csv_rows[1]["is_blur_candidate"] == "0"

    # 模糊候选不得被自动删除/从清单剔除：两图源文件与 manifest 行均保留
    assert clear_path.is_file()
    assert blur_path.is_file()
    manifest_rows = read_manifest(out / "source_audit_manifest.csv")
    assert {Path(r["rel_path"]).name for r in manifest_rows} == {
        "clear.png",
        "blurred.png",
    }


# ---------------------------------------------------------------------------
# WO1b-3. src.data_tools 薄入口与 --input 别名
# ---------------------------------------------------------------------------
def test_data_tools_thin_entry_check_alias_blur_csv(tmp_path: Path):
    from src import data_pipeline as dp
    from src.data_tools import main as dt_main

    import src.data_tools as dt_mod

    assert dt_mod.MANIFEST_COLUMNS is dp.MANIFEST_COLUMNS
    for name in (
        "audit_dataset",
        "convert_dataset",
        "split_dataset",
        "export_dataset",
        "run_stats",
        "read_manifest",
        "write_manifest",
        "compute_phash",
        "hamming",
        "compute_groups",
        "find_leakage",
        "assert_no_leakage",
        "load_mapping",
        "validate_mapping",
        "assert_mapping_approved",
        "clean_boxes_xyxy",
    ):
        assert getattr(dt_mod, name) is getattr(dp, name)

    src = tmp_path / "src"
    save_image(src / "images" / "train" / "a.png", 17)
    write_label(src / "labels" / "train" / "a.txt", ["0 0.5 0.5 0.3 0.3"])

    out1 = tmp_path / "out_check"
    rc1 = dt_main(["check", "--input", str(src), "--out", str(out1)])
    assert rc1 == 0
    assert (out1 / "audit_report.json").is_file()
    assert (out1 / "blur_candidates.csv").is_file()
    report1 = json.loads((out1 / "audit_report.json").read_text(encoding="utf-8"))
    assert report1["image_count_scanned"] == 1
    assert "blur_candidates_csv" in report1

    out2 = tmp_path / "out_audit"
    rc2 = dt_main(["audit", "--src", str(src), "--out", str(out2)])
    assert rc2 == 0
    assert (out2 / "audit_report.json").is_file()
    assert (out2 / "blur_candidates.csv").is_file()

    # convert 的 --input 别名同样可用
    out3 = tmp_path / "out_convert"
    rc3 = dt_main(
        [
            "convert",
            "--input",
            str(src),
            "--out",
            str(out3),
            "--source-kind",
            "public4",
        ]
    )
    assert rc3 == 0
    assert read_manifest(out3 / "clean_manifest.csv")[0]["source"] == "public4"


# ---------------------------------------------------------------------------
# WO1c-1. resolve_voc_xml：同目录同名 XML 与 --xml-dir 子目录镜像
# ---------------------------------------------------------------------------
def test_resolve_voc_xml_samedir_and_xml_dir_subdir_mirror(tmp_path: Path):
    # 1) 同目录同名 XML（LabelImg Change Save Dir 指向图片目录）
    batch = tmp_path / "batch1"
    save_image(batch / "a.jpg", 61)
    same_xml = batch / "a.xml"
    same_xml.write_text("<annotation></annotation>", encoding="utf-8")
    assert resolve_voc_xml(batch / "a.jpg") == same_xml

    # 2) --xml-dir 相对 src_root 镜像：<src>/images/batch1/b.jpg -> <xml>/images/batch1/b.xml
    src_b = tmp_path / "src_b"
    img_b = src_b / "images" / "batch1" / "b.jpg"
    save_image(img_b, 62)
    xml_dir_b = tmp_path / "xml_b"
    xml_b_rel_src = xml_dir_b / "images" / "batch1" / "b.xml"
    xml_b_rel_src.parent.mkdir(parents=True, exist_ok=True)
    xml_b_rel_src.write_text("<annotation></annotation>", encoding="utf-8")
    assert resolve_voc_xml(img_b, src_root=src_b, xml_dir=xml_dir_b) == xml_b_rel_src

    # 3) --xml-dir 相对 images 祖先镜像：<xml>/batch1/b.xml（没有 images/ 前缀）
    xml_dir_b2 = tmp_path / "xml_b2"
    xml_b_rel_images = xml_dir_b2 / "batch1" / "b.xml"
    xml_b_rel_images.parent.mkdir(parents=True, exist_ok=True)
    xml_b_rel_images.write_text("<annotation></annotation>", encoding="utf-8")
    assert resolve_voc_xml(img_b, src_root=src_b, xml_dir=xml_dir_b2) == xml_b_rel_images

    # 4) JPEGImages 布局：<xml>/sub/c.xml 与 <xml>/JPEGImages/sub/c.xml 均能覆盖
    src_c = tmp_path / "src_c"
    img_c = src_c / "JPEGImages" / "sub" / "c.jpg"
    save_image(img_c, 63)
    xml_dir_c1 = tmp_path / "xml_c1"
    xml_c1 = xml_dir_c1 / "sub" / "c.xml"
    xml_c1.parent.mkdir(parents=True, exist_ok=True)
    xml_c1.write_text("<annotation></annotation>", encoding="utf-8")
    assert resolve_voc_xml(img_c, src_root=src_c, xml_dir=xml_dir_c1) == xml_c1

    xml_dir_c2 = tmp_path / "xml_c2"
    xml_c2 = xml_dir_c2 / "JPEGImages" / "sub" / "c.xml"
    xml_c2.parent.mkdir(parents=True, exist_ok=True)
    xml_c2.write_text("<annotation></annotation>", encoding="utf-8")
    assert resolve_voc_xml(img_c, src_root=src_c, xml_dir=xml_dir_c2) == xml_c2

    # 5) 原有优先级不回退：标准 Annotations 优先于同目录同名 XML
    src_d = tmp_path / "src_d"
    img_d = src_d / "images" / "d.jpg"
    save_image(img_d, 64)
    ann_d = src_d / "Annotations" / "d.xml"
    ann_d.parent.mkdir(parents=True, exist_ok=True)
    ann_d.write_text("<annotation></annotation>", encoding="utf-8")
    (src_d / "images" / "d.xml").write_text(
        "<annotation></annotation>", encoding="utf-8"
    )
    assert resolve_voc_xml(img_d, src_root=src_d) == ann_d

    # 6) 图片不在 src_root 下时不抛 ValueError，安全回退扁平 stem
    xml_dir_e = tmp_path / "xml_e"
    xml_dir_e.mkdir(parents=True, exist_ok=True)
    xml_e = xml_dir_e / "a.xml"
    xml_e.write_text("<annotation></annotation>", encoding="utf-8")
    assert (
        resolve_voc_xml(batch / "a.jpg", src_root=tmp_path / "unrelated", xml_dir=xml_dir_e)
        == xml_e
    )


# ---------------------------------------------------------------------------
# WO1c-2. 集成回归：VOC 同目录 XML 未知类名必须报错且不写空清单
# ---------------------------------------------------------------------------
def test_convert_voc_samedir_unknown_class_raises(tmp_path: Path):
    voc_src = tmp_path / "voc_src"
    save_image(voc_src / "u1.jpg", 71)
    (voc_src / "u1.xml").write_text(
        "<annotation><object><name>未知垃圾XYZ</name>"
        "<bndbox><xmin>10</xmin><ymin>10</ymin><xmax>40</xmax><ymax>40</ymax></bndbox>"
        "</object></annotation>",
        encoding="utf-8",
    )
    names = [e["source_name_en"] for e in _mapping_entries()]
    names_path = tmp_path / "names_44.names"
    names_path.write_text("\n".join(names) + "\n", encoding="utf-8")
    out = tmp_path / "voc_out"
    with pytest.raises(ValueError) as excinfo:
        convert_dataset(
            voc_src,
            out,
            source_kind="huawei43",
            fmt="voc",
            mapping_path=MAPPING_PATH,
            source_names_path=names_path,
            overwrite=True,
        )
    assert "未知垃圾XYZ" in str(excinfo.value)
    assert not (out / "clean_manifest.csv").exists()


# ---------------------------------------------------------------------------
# WO1c-3. convert 0 有效图拒绝空清单 + 缺标签警告
# ---------------------------------------------------------------------------
def test_convert_zero_output_rejects_empty_manifest(tmp_path: Path, capsys):
    # 所有框均为 C 类且无 override -> 全部被跳过 -> 0 输出图必须抛 RuntimeError
    mapping_path = _approved_mapping_copy(tmp_path)
    src_c = tmp_path / "c_only_src"
    save_image(src_c / "images" / "train" / "x.png", 81)
    write_label(src_c / "labels" / "train" / "x.txt", ["0 0.5 0.5 0.3 0.3"])
    names_path = tmp_path / "c_only_names.yaml"
    write_names_yaml(names_path, ["Disposable Fast Food Box"])
    out_c = tmp_path / "c_only_out"
    with pytest.raises(RuntimeError, match="拒绝生成空清单"):
        convert_dataset(
            src_c,
            out_c,
            source_kind="huawei43",
            mapping_path=mapping_path,
            source_names_path=names_path,
        )
    assert not (out_c / "clean_manifest.csv").exists()

    # 显式 fmt='yolo' 但全部图片无标签 -> 打印缺标签警告并抛 RuntimeError
    src_missing = tmp_path / "no_labels_src"
    save_image(src_missing / "images" / "train" / "n.png", 82)
    out_missing = tmp_path / "no_labels_out"
    with pytest.raises(RuntimeError, match="拒绝生成空清单"):
        convert_dataset(src_missing, out_missing, source_kind="public4", fmt="yolo")
    captured = capsys.readouterr().out
    assert (
        "[convert][警告] 有 1 张图片未找到对应标签文件而跳过，"
        "请确认目录镜像或 --labels-dir/--xml-dir 设置" in captured
    )
    assert not (out_missing / "clean_manifest.csv").exists()

    # 正常有输出但含缺标签图片：仍成功，且摘要行后打印缺标签警告
    src_mixed = tmp_path / "mixed_src"
    save_image(src_mixed / "images" / "train" / "good.png", 83)
    save_image(src_mixed / "images" / "train" / "missing.png", 84)
    write_label(
        src_mixed / "labels" / "train" / "good.txt", ["0 0.5 0.5 0.3 0.3"]
    )
    out_mixed = tmp_path / "mixed_out"
    r = convert_dataset(src_mixed, out_mixed, source_kind="public4", fmt="yolo")
    assert r["output_images"] == 1
    assert r["missing_label_images"] == 1
    out_text = capsys.readouterr().out
    summary_idx = out_text.find("[convert] images=")
    warning_idx = out_text.find("[convert][警告] 有 1 张图片未找到对应标签文件而跳过")
    assert summary_idx != -1 and warning_idx > summary_idx
    assert (out_mixed / "clean_manifest.csv").is_file()


# ---------------------------------------------------------------------------
# WO1d-1. override CSV 未匹配 rel_path 拒绝且原子失败不破坏旧目录
# ---------------------------------------------------------------------------
def test_override_unmatched_rel_path_atomic_failure(tmp_path: Path):
    mapping_path = _approved_mapping_copy(tmp_path)
    src = tmp_path / "src"
    rel = "images/train/c.png"
    save_image(src / rel, 91)
    write_label(src / "labels" / "train" / "c.txt", ["0 0.5 0.5 0.3 0.3"])
    names_path = tmp_path / "names.yaml"
    write_names_yaml(names_path, ["Book Paper"])  # D->0，若 override 合法会有输出

    out = tmp_path / "out_bad_rel"
    out.mkdir()
    sentinel = out / "sentinel.txt"
    sentinel.write_text("keep-me", encoding="utf-8")
    bad_rel = "images/NO_SUCH_FILE.jpg"
    ov = tmp_path / "ov_bad_rel.csv"
    ov.write_text(
        f"rel_path,box_index,target_id\n{bad_rel},0,0\n", encoding="utf-8-sig"
    )
    with pytest.raises(ValueError) as excinfo:
        convert_dataset(
            src,
            out,
            source_kind="huawei43",
            mapping_path=mapping_path,
            source_names_path=names_path,
            override_csv=ov,
            overwrite=True,
        )
    msg = str(excinfo.value)
    assert "NO_SUCH_FILE" in msg
    assert "rel_path" in msg and "box_index" in msg
    assert sentinel.read_text(encoding="utf-8") == "keep-me"
    assert not (out / "clean_manifest.csv").exists()
    assert not (out / "images").exists()


# ---------------------------------------------------------------------------
# WO1d-2. override box_index 越界 / 缺标签图片的 override 必须报错
# ---------------------------------------------------------------------------
def test_override_unmatched_box_index_and_missing_label(tmp_path: Path):
    mapping_path = _approved_mapping_copy(tmp_path)
    names_path = tmp_path / "names.yaml"
    write_names_yaml(names_path, ["Disposable Fast Food Box"])  # C [0,3]

    # box_index=99 越界：虽然该 C 框未被 override 会全部跳过，
    # 但未匹配键错误应优先于“0 有效图”错误暴露。
    src_idx = tmp_path / "src_idx"
    rel = "images/train/c.png"
    save_image(src_idx / rel, 92)
    write_label(src_idx / "labels" / "train" / "c.txt", ["0 0.5 0.5 0.3 0.3"])
    ov_idx = tmp_path / "ov_bad_idx.csv"
    ov_idx.write_text(
        f"rel_path,box_index,target_id\n{rel},99,0\n", encoding="utf-8-sig"
    )
    out_idx = tmp_path / "out_bad_idx"
    with pytest.raises(ValueError) as excinfo:
        convert_dataset(
            src_idx,
            out_idx,
            source_kind="huawei43",
            mapping_path=mapping_path,
            source_names_path=names_path,
            override_csv=ov_idx,
        )
    msg = str(excinfo.value)
    assert "99" in msg and rel in msg
    assert not (out_idx / "clean_manifest.csv").exists()

    # 缺标签图片的 override：该图未成功解析到标签，框键不存在 -> ValueError
    src_missing = tmp_path / "src_missing"
    rel_missing = "images/train/no_label.png"
    save_image(src_missing / rel_missing, 93)
    ov_missing = tmp_path / "ov_missing_label.csv"
    ov_missing.write_text(
        f"rel_path,box_index,target_id\n{rel_missing},0,0\n", encoding="utf-8-sig"
    )
    out_missing = tmp_path / "out_override_missing_label"
    with pytest.raises(ValueError) as excinfo2:
        convert_dataset(
            src_missing,
            out_missing,
            source_kind="huawei43",
            mapping_path=mapping_path,
            source_names_path=names_path,
            override_csv=ov_missing,
        )
    assert rel_missing in str(excinfo2.value)
    assert not (out_missing / "clean_manifest.csv").exists()

    # 合法 override 仍正常通过（同一 C 框候选 [0,3] 指定为 0）
    ov_ok = tmp_path / "ov_ok.csv"
    ov_ok.write_text(
        f"rel_path,box_index,target_id\n{rel},0,0\n", encoding="utf-8-sig"
    )
    out_ok = tmp_path / "out_override_ok"
    r = convert_dataset(
        src_idx,
        out_ok,
        source_kind="huawei43",
        mapping_path=mapping_path,
        source_names_path=names_path,
        override_csv=ov_ok,
    )
    assert r["output_images"] == 1
    assert r["converted_by_C_override"] == 1
    assert r["output_total_boxes"] == 1
    assert (out_ok / "clean_manifest.csv").is_file()
