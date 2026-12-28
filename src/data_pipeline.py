"""阶段 1 数据审计、映射清洗、防泄漏 7:2:1 划分与正式导出。

本模块只负责数据侧流水线，提供可单测纯函数与 5 个 CLI 子命令：
``audit`` / ``convert`` / ``split`` / ``export`` / ``stats``。
所有输出 CSV 使用 ``utf-8-sig``（Excel 中文不乱码），清单固定 17 列。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import yaml

from src.category_map import CLASS_IDS, CLASS_NAMES_EN, CLASS_NAMES_ZH

try:  # 优先使用项目已有 Unicode 安全读写图实现
    from src.detector import imread_unicode, imwrite_unicode
except Exception:  # pragma: no cover - 仅在极简环境回退

    def imread_unicode(path) -> np.ndarray | None:
        try:
            p = Path(path)
            if not p.is_file():
                return None
            data = np.fromfile(str(p), dtype=np.uint8)
            if data.size == 0:
                return None
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception:
            return None

    def imwrite_unicode(path, image) -> bool:
        try:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(p.suffix or ".png", image)
            if not ok:
                return False
            buf.tofile(str(p))
            return True
        except Exception:
            return False


__all__ = [
    "MANIFEST_COLUMNS",
    "GENERIC_GROUP_DIR_NAMES",
    "infer_batch_group_id",
    "read_manifest",
    "write_manifest",
    "compute_phash",
    "hamming",
    "compute_groups",
    "find_leakage",
    "assert_no_leakage",
    "clean_boxes_xyxy",
    "load_mapping",
    "validate_mapping",
    "assert_mapping_approved",
    "load_source_names",
    "resolve_yolo_label",
    "resolve_voc_xml",
    "compute_groups",
    "audit_dataset",
    "convert_dataset",
    "split_dataset",
    "export_dataset",
    "run_stats",
    "write_dataset_stats",
    "main",
]

# ---------------------------------------------------------------------------
# 固定契约常量
# ---------------------------------------------------------------------------
MANIFEST_COLUMNS = [
    "image_id",
    "rel_path",
    "image_path",
    "source",
    "source_label_origin",
    "orig_split",
    "group_id",
    "sha256",
    "phash",
    "split",
    "label_file",
    "n_boxes",
    "review_status",
    "verified_empty",
    "confirmed_by",
    "updated_at",
]

MANIFEST_DEFAULTS = {
    "image_id": "",
    "rel_path": "",
    "image_path": "",
    "source": "",
    "source_label_origin": "",
    "orig_split": "unknown",
    "group_id": "",
    "sha256": "",
    "phash": "",
    "split": "",
    "label_file": "",
    "n_boxes": 0,
    "review_status": "",
    "verified_empty": "0",
    "confirmed_by": "",
    "updated_at": "",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VALID_SPLITS = ("train", "val", "test")
VALID_REVIEW_STATUS = ("pending", "confirmed", "rejected")
VALID_ORIGINS = {
    "public_gt",
    "huawei_gt_mapped",
    "human_manual",
    "model_prelabel_pending",
    "model_prelabel_human_reviewed",
}

# 拍摄批次硬分组推断时视为“通用容器目录”的目录名（比较时转小写）
GENERIC_GROUP_DIR_NAMES = {
    "",
    ".",
    "images",
    "labels",
    "train",
    "val",
    "valid",
    "validation",
    "test",
    "campus_raw",
    "raw_public4",
    "yolo_local",
}
EXPORT_ALLOWED_ORIGINS = {
    "public_gt",
    "huawei_gt_mapped",
    "human_manual",
    "model_prelabel_human_reviewed",
}

# 公开四类数据源类别别名（key 做 strip().lower()）
PUBLIC_ALIASES = {
    "recyclable waste": 0,
    "recyclable": 0,
    "hazardous waste": 1,
    "hazardous": 1,
    "kitchen waste": 2,
    "kitchen": 2,
    "other waste": 3,
    "other": 3,
}

REPO_ROOT = Path(__file__).resolve().parent.parent


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _safe_tag(tag: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_]", "_", str(tag))
    return safe or "source"


def _norm_rel_path(value: str) -> str:
    s = str(value).strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding=encoding, newline="") as f:
        f.write(text)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj) -> None:
    _atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _atomic_write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 17 列共享 Manifest CSV
# ---------------------------------------------------------------------------
def read_manifest(path) -> list[dict]:
    """读取 17 列 manifest（utf-8-sig），补齐缺失字段，n_boxes 转为 int。"""
    rows: list[dict] = []
    with open(Path(path), "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row = {}
            for col in MANIFEST_COLUMNS:
                val = raw.get(col)
                if val is None or val == "":
                    val = MANIFEST_DEFAULTS[col]
                row[col] = val
            try:
                row["n_boxes"] = int(str(row["n_boxes"]).strip() or "0")
            except (TypeError, ValueError):
                row["n_boxes"] = 0
            rows.append(row)
    return rows


def write_manifest(path, rows) -> None:
    """原子写出 17 列 manifest（utf-8-sig）；自动创建父目录，n_boxes 写字符串。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = {}
            for col in MANIFEST_COLUMNS:
                val = row.get(col, MANIFEST_DEFAULTS[col])
                if val is None:
                    val = MANIFEST_DEFAULTS[col]
                if col == "n_boxes":
                    try:
                        out[col] = str(int(val))
                    except (TypeError, ValueError):
                        out[col] = "0"
                else:
                    out[col] = str(val)
            writer.writerow(out)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# pHash / 分组 / 防泄漏
# ---------------------------------------------------------------------------
def _phash_from_image(img: np.ndarray) -> str:
    if img is None or getattr(img, "size", 0) == 0:
        raise ValueError("图像为空，无法计算 pHash")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32)
    d = cv2.dct(arr)
    block = np.asarray(d[:8, :8]).flatten()
    med = float(np.median(block[1:]))  # 排除 DC 直流分量
    val = 0
    for i in range(64):
        if float(block[i]) > med:
            val |= 1 << i
    return f"{val:016x}"


def compute_phash(image_path) -> str:
    """64 位 DCT pHash；读图失败或非法图像抛 ValueError。"""
    img = imread_unicode(image_path)
    if img is None:
        raise ValueError(f"无法读取图像，不能计算 pHash: {image_path}")
    return _phash_from_image(img)


def hamming(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def compute_groups(records, phash_radius: int = 2, max_group_size: int = 20) -> list[str]:
    """确定性防链式扩张的 pHash 组长微簇 + 显式组硬合并。

    - 自动微簇只看当前记录到簇 **leader** 的 pHash 海明距离，并在所有满足条件的
      簇中选择距离最小者，距离并列取最早创建的簇；因此 A–B 近、B–C 近但 A–C 远时，
      C 不会经 B 链式并入 A。
    - ``max_group_size`` **只约束自动 pHash 微簇**；输入记录带非空原 ``group_id`` 时，
      视为用户显式指定的连拍/同批次原子组，用并查集合并相关微簇，允许最终超过限制。
    - 相同 ``sha256`` 的记录必然映射到同一最终组；组 id 为组内最小 sha256。
    """
    recs = list(records)
    if not recs:
        return []
    if max_group_size <= 0:
        raise ValueError("max_group_size 必须为正整数")
    if phash_radius < 0:
        raise ValueError("phash_radius 不能为负")

    # 按 sha256 排序；同 sha 只取首条参与聚类，后续映射回同一组。
    indexed = list(enumerate(recs))
    indexed.sort(key=lambda pair: (str(pair[1].get("sha256", "")), pair[0]))
    first_by_sha: dict[str, dict] = {}
    for _, rec in indexed:
        sha = str(rec.get("sha256", ""))
        if sha not in first_by_sha:
            first_by_sha[sha] = rec
    sorted_shas = sorted(first_by_sha.keys())

    clusters: list[dict] = []  # 每簇: leader_phash, size, shas
    sha_to_cluster: dict[str, int] = {}
    for sha in sorted_shas:
        phash = str(first_by_sha[sha].get("phash", ""))
        best_idx = None
        best_dist = None
        for ci, cl in enumerate(clusters):
            if cl["size"] >= max_group_size:
                continue
            try:
                dist = hamming(phash, cl["leader_phash"])
            except (TypeError, ValueError):
                continue
            if dist <= phash_radius:
                # 距离最小，距离并列取最早创建的簇（严格 < 保留先创建者）
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_idx = ci
        if best_idx is None:
            clusters.append({"leader_phash": phash, "size": 0, "shas": []})
            best_idx = len(clusters) - 1
        clusters[best_idx]["size"] += 1
        clusters[best_idx]["shas"].append(sha)
        sha_to_cluster[sha] = best_idx

    # 并查集合并显式原 group_id 关联的微簇
    parent = list(range(len(clusters)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    explicit_map: dict[str, list[int]] = defaultdict(list)
    for rec in recs:
        gid = str(rec.get("group_id", "") or "").strip()
        sha = str(rec.get("sha256", ""))
        if gid and sha in sha_to_cluster:
            explicit_map[gid].append(sha_to_cluster[sha])
    for cl_list in explicit_map.values():
        for ci in cl_list[1:]:
            union(cl_list[0], ci)

    # 每个合并根下全部记录的最小 sha256
    root_shas: dict[int, list[str]] = defaultdict(list)
    for sha, ci in sha_to_cluster.items():
        root_shas[find(ci)].append(sha)
    root_group = {root: min(shas) for root, shas in root_shas.items()}

    out: list[str] = []
    for rec in recs:
        sha = str(rec.get("sha256", ""))
        ci = sha_to_cluster[sha]
        out.append(root_group[find(ci)])
    return out


def find_leakage(rows) -> dict:
    """检查跨 split 的 sha256、group_id 泄漏与近 pHash 告警（只作报告，不抛错）。"""
    rows = list(rows)
    valid_splits = set(VALID_SPLITS)
    sha_splits: dict[str, set[str]] = defaultdict(set)
    group_splits: dict[str, set[str]] = defaultdict(set)
    sha_phash: dict[str, str] = {}
    for row in rows:
        split = str(row.get("split", "") or "")
        if split not in valid_splits:
            continue
        sha = str(row.get("sha256", "") or "")
        if sha:
            sha_splits[sha].add(split)
            if sha not in sha_phash:
                sha_phash[sha] = str(row.get("phash", "") or "")
        gid = str(row.get("group_id", "") or "").strip()
        if gid:
            group_splits[gid].add(split)

    cross_sha = sorted(sha for sha, splits in sha_splits.items() if len(splits) >= 2)
    cross_group = sorted(gid for gid, splits in group_splits.items() if len(splits) >= 2)

    # 近 pHash：只统计不同 sha256 的不同图对；同一 sha 跨 split 已在上面报泄漏。
    entries = []
    for sha in sorted(sha_phash.keys()):
        ph = sha_phash[sha]
        if not ph:
            continue
        entries.append((sha, ph, sorted(sha_splits[sha])))
    near_count = 0
    examples: list[tuple[str, str, str, str, int]] = []
    for i in range(len(entries)):
        sha1, ph1, splits1 = entries[i]
        for j in range(i + 1, len(entries)):
            sha2, ph2, splits2 = entries[j]
            try:
                dist = hamming(ph1, ph2)
            except (TypeError, ValueError):
                continue
            if dist > 1:
                continue
            split1, split2 = None, None
            for s1 in splits1:
                for s2 in splits2:
                    if s1 != s2:
                        split1, split2 = s1, s2
                        break
                if split1 is not None:
                    break
            if split1 is None:
                continue
            near_count += 1
            if len(examples) < 100:
                examples.append((sha1, sha2, split1, split2, dist))
    return {
        "cross_split_sha256": cross_sha,
        "cross_split_group_ids": cross_group,
        "cross_split_near_phash_pairs": near_count,
        "cross_split_near_phash_examples": examples,
    }


def assert_no_leakage(rows) -> None:
    """sha256 或 group_id 跨 split 必须为零重叠；近 pHash 仅告警不抛错。"""
    report = find_leakage(rows)
    if report["cross_split_sha256"] or report["cross_split_group_ids"]:
        parts = []
        if report["cross_split_sha256"]:
            parts.append(f"sha256 跨集示例={report['cross_split_sha256'][:5]}")
        if report["cross_split_group_ids"]:
            parts.append(f"group_id 跨集示例={report['cross_split_group_ids'][:5]}")
        raise AssertionError("检测到数据泄漏: " + "; ".join(parts))


# ---------------------------------------------------------------------------
# 映射配置与源类别名
# ---------------------------------------------------------------------------
def load_mapping(mapping_path) -> dict:
    with open(Path(mapping_path), "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("映射文件顶层必须是 JSON object")
    return data


def _is_int_in_range(v, lo=0, hi=3) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi


def validate_mapping(mapping: dict) -> None:
    """校验 43→4 映射 schema；review_status 是否 approved 由转换门禁另行检查。"""
    if not isinstance(mapping, dict):
        raise ValueError("mapping 必须是 dict")
    if mapping.get("schema_version") != 1:
        raise ValueError(f"schema_version 必须为 1，实际={mapping.get('schema_version')!r}")
    if mapping.get("target_classes") != CLASS_NAMES_EN:
        raise ValueError(
            f"target_classes 必须等于 {CLASS_NAMES_EN}，实际={mapping.get('target_classes')!r}"
        )
    entries = mapping.get("entries")
    if not isinstance(entries, list):
        raise ValueError("entries 必须是列表")
    if len(entries) != 44:
        raise ValueError(f"entries 长度必须为 44，实际={len(entries)}")

    seen_ids: set[int] = set()
    seen_en: set[str] = set()
    seen_zh: set[str] = set()
    for i, e in enumerate(entries):
        if not isinstance(e, dict):
            raise ValueError(f"entries[{i}] 必须是对象")
        sid = e.get("source_id")
        if not isinstance(sid, int) or isinstance(sid, bool) or not (0 <= sid <= 43):
            raise ValueError(f"entries[{i}].source_id 非法: {sid!r}")
        if sid in seen_ids:
            raise ValueError(f"entries[{i}].source_id 重复: {sid}")
        seen_ids.add(sid)
        en = e.get("source_name_en")
        zh = e.get("source_name_zh")
        if not isinstance(en, str) or not en.strip():
            raise ValueError(f"entries[{i}].source_name_en 不能为空")
        if not isinstance(zh, str) or not zh.strip():
            raise ValueError(f"entries[{i}].source_name_zh 不能为空")
        if en in seen_en:
            raise ValueError(f"entries[{i}].source_name_en 重复: {en!r}")
        if zh in seen_zh:
            raise ValueError(f"entries[{i}].source_name_zh 重复: {zh!r}")
        seen_en.add(en)
        seen_zh.add(zh)

        decision = e.get("decision")
        enable = e.get("enable")
        target = e.get("target_id")
        candidates = e.get("candidate_target_ids")
        reason = e.get("condition_or_reason")
        if decision not in ("D", "C", "X"):
            raise ValueError(f"entries[{i}].decision 非法: {decision!r}")
        if not isinstance(enable, bool):
            raise ValueError(f"entries[{i}].enable 必须是 bool")
        if not isinstance(candidates, list):
            raise ValueError(f"entries[{i}].candidate_target_ids 必须是列表")
        if not isinstance(reason, str):
            raise ValueError(f"entries[{i}].condition_or_reason 必须是字符串")
        if decision == "D":
            if enable is not True:
                raise ValueError(f"entries[{i}] D 类 enable 必须为 True")
            if not _is_int_in_range(target):
                raise ValueError(f"entries[{i}] D 类 target_id 必须为 0..3 整数: {target!r}")
            if candidates != [target]:
                raise ValueError(
                    f"entries[{i}] D 类 candidate_target_ids 必须为 [{target}]，实际={candidates!r}"
                )
        elif decision == "C":
            if enable is not False:
                raise ValueError(f"entries[{i}] C 类 enable 必须为 False")
            if target is not None:
                raise ValueError(f"entries[{i}] C 类 target_id 必须为 None: {target!r}")
            if not candidates:
                raise ValueError(f"entries[{i}] C 类 candidate_target_ids 不能为空")
            if any(not _is_int_in_range(c) for c in candidates):
                raise ValueError(f"entries[{i}] C 类候选目标非法: {candidates!r}")
            if len(set(candidates)) != len(candidates):
                raise ValueError(f"entries[{i}] C 类候选目标重复: {candidates!r}")
            if not reason.strip():
                raise ValueError(f"entries[{i}] C 类 condition_or_reason 不能为空")
        else:  # X
            if enable is not False:
                raise ValueError(f"entries[{i}] X 类 enable 必须为 False")
            if target is not None:
                raise ValueError(f"entries[{i}] X 类 target_id 必须为 None: {target!r}")
            if candidates != []:
                raise ValueError(f"entries[{i}] X 类 candidate_target_ids 必须为空列表: {candidates!r}")

    if seen_ids != set(range(44)):
        raise ValueError("source_id 必须恰好覆盖 0..43 各一次")


def assert_mapping_approved(mapping: dict) -> None:
    if mapping.get("review_status") != "approved":
        raise PermissionError("映射白名单尚未通过审核（review_status 必须为 approved）")


def _names_from_yaml_data(data: dict, path: Path) -> list[str]:
    if not isinstance(data, dict) or "names" not in data:
        raise ValueError(f"YAML 缺少 names 键: {path}")
    names = data["names"]
    if isinstance(names, dict):
        try:
            items = sorted(names.items(), key=lambda kv: int(kv[0]))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"YAML names dict 的 key 必须可转整数: {path}") from exc
        return [str(v).strip() for _, v in items]
    if isinstance(names, list):
        return [str(v).strip() for v in names]
    raise ValueError(f"YAML names 必须是 list 或 dict: {path}")


def load_source_names(path) -> list[str]:
    """读取 .names/.txt（按行，去空行与 # 注释）或 .yaml/.yml 的 names。"""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".yaml", ".yml"):
        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            raise ValueError(f"无法解析 YAML source names: {p}: {exc}") from exc
        names = _names_from_yaml_data(data, p)
        if not names or any(not n for n in names):
            raise ValueError(f"source names 为空或包含空项: {p}")
        return names
    if suffix in (".names", ".txt"):
        lines = p.read_text(encoding="utf-8-sig").splitlines()
        names = []
        for line in lines:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            names.append(s)
        if not names:
            raise ValueError(f"source names 为空: {p}")
        return names
    raise ValueError(f"不支持的 source names 文件类型: {p}")


def _build_mapping_index(mapping: dict) -> dict:
    exact: dict[str, int] = {}
    lower: dict[str, set[int]] = defaultdict(set)
    by_id = {}
    for e in mapping["entries"]:
        sid = int(e["source_id"])
        by_id[sid] = e
        for field in ("source_name_en", "source_name_zh"):
            s = str(e[field]).strip()
            if s in exact and exact[s] != sid:
                raise ValueError(
                    f"映射表名称歧义: {s!r} 同时指向 source_id {exact[s]} 与 {sid}"
                )
            exact[s] = sid
            lower[s.lower()].add(sid)
    return {"exact": exact, "lower": lower, "by_id": by_id}


def _lookup_mapping_entry(index: dict, name: str) -> dict:
    raw = str(name).strip()
    sid = index["exact"].get(raw)
    if sid is None:
        ids = index["lower"].get(raw.lower(), set())
        if len(ids) == 1:
            sid = next(iter(ids))
        elif len(ids) > 1:
            raise ValueError(f"源类别名大小写不敏感匹配到多个条目: {name!r}")
    if sid is None:
        raise ValueError(f"未知源类别名（映射表未收录）: {name!r}")
    return index["by_id"][sid]


def _validate_all_huawei_names(source_names: list[str], index: dict) -> list[dict]:
    entries = []
    unknown = []
    for n in source_names:
        try:
            entries.append(_lookup_mapping_entry(index, n))
        except ValueError:
            unknown.append(n)
    if unknown:
        raise ValueError(f"source_names 含未知源类别名: {unknown!r}")
    return entries


def _resolve_alias_name(name: str) -> int:
    key = str(name).strip().lower()
    if key not in PUBLIC_ALIASES:
        raise ValueError(f"未知公开四类类别名（不在别名表）: {name!r}")
    return PUBLIC_ALIASES[key]


def _resolve_public_names(source_names: list[str]) -> list[int]:
    targets = []
    unknown = []
    for n in source_names:
        try:
            targets.append(_resolve_alias_name(n))
        except ValueError:
            unknown.append(n)
    if unknown:
        raise ValueError(f"source_names 含未知类别名: {unknown!r}")
    return targets


# ---------------------------------------------------------------------------
# 图像/标签路径与解析工具
# ---------------------------------------------------------------------------
def _iter_images(root: Path) -> list[Path]:
    root = Path(root)
    found = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            found.append(p)
    found.sort(key=lambda p: p.relative_to(root).as_posix())
    return found


def _find_nearest_ancestor(path: Path, names_lower: set[str]) -> Path | None:
    p = Path(path)
    for parent in p.parents:
        if parent.name.lower() in names_lower:
            return parent
    return None


def resolve_yolo_label(image_path, src_root, labels_dir=None) -> Path | None:
    """按优先级解析图片对应的 YOLO txt 标签（存在即返回）。"""
    p = Path(image_path)
    src = Path(src_root)
    candidates: list[Path] = []
    images_dir = _find_nearest_ancestor(p, {"images"})
    if labels_dir:
        if images_dir is not None and p.is_relative_to(images_dir):
            rel = p.relative_to(images_dir)
        else:
            try:
                rel = p.relative_to(src)
            except ValueError:
                rel = Path(p.name)
        candidates.append(Path(labels_dir) / rel.with_suffix(".txt"))
    if images_dir is not None and p.is_relative_to(images_dir):
        rel = p.relative_to(images_dir)
        candidates.append(images_dir.parent / "labels" / rel.with_suffix(".txt"))
    candidates.append(p.parent / (p.stem + ".txt"))
    for cand in candidates:
        if cand.name.lower() == "classes.txt":
            continue
        if cand.is_file():
            return cand
    return None


def resolve_voc_xml(image_path, src_root=None, xml_dir=None) -> Path | None:
    """按优先级解析 VOC XML 标签，找不到返回 None（不抛路径异常）。

    优先级：
    1. ``xml_dir`` 下按相对 ``src_root`` 的子目录镜像；
    2. ``xml_dir`` 下按相对最近 ``images``/``JPEGImages`` 祖先的子目录镜像；
    3. ``xml_dir`` 下扁平 ``<stem>.xml`` 兜底；
    4. 最近 ``images``/``JPEGImages`` 祖先同级 ``Annotations/<rel>.xml``；
    5. ``Annotations/<stem>.xml``；
    6. 与图片同目录的同名 ``<stem>.xml``（LabelImg 保存目录设为图片目录）。
    """
    p = Path(image_path)
    candidates: list[Path] = []
    if xml_dir:
        xml_root = Path(xml_dir)
        rel_to_src: Path
        if src_root is not None:
            try:
                rel_to_src = p.resolve().relative_to(Path(src_root).resolve())
            except (ValueError, OSError):
                rel_to_src = Path(p.name)
        else:
            rel_to_src = Path(p.name)
        candidates.append(xml_root / rel_to_src.with_suffix(".xml"))

        images_anc = _find_nearest_ancestor(p, {"jpegimages", "images"})
        rel_to_images = None
        if images_anc is not None:
            try:
                if p.is_relative_to(images_anc):
                    rel_to_images = p.relative_to(images_anc)
            except (ValueError, OSError):
                rel_to_images = None
        if rel_to_images is not None:
            candidates.append(xml_root / rel_to_images.with_suffix(".xml"))
        candidates.append(xml_root / (p.stem + ".xml"))

    anc = _find_nearest_ancestor(p, {"jpegimages", "images"})
    if anc is not None and p.is_relative_to(anc):
        rel = p.relative_to(anc)
        candidates.append(anc.parent / "Annotations" / rel.with_suffix(".xml"))
        candidates.append(anc.parent / "Annotations" / (p.stem + ".xml"))

    # 新增兜底：与图片同目录的同名 XML（放在标准 VOC Annotations 之后，
    # 保证常规 VOC 目录布局仍优先）
    candidates.append(p.parent / (p.stem + ".xml"))

    seen: set[str] = set()
    for cand in candidates:
        key = os.path.normcase(str(cand))
        if key in seen:
            continue
        seen.add(key)
        if cand.is_file():
            return cand
    return None


def _select_label_for_image(
    image_path: Path, src_root: Path, fmt: str, labels_dir=None, xml_dir=None
) -> tuple[str, Path | None]:
    if fmt == "yolo":
        return "yolo", resolve_yolo_label(image_path, src_root, labels_dir=labels_dir)
    if fmt == "voc":
        return "voc", resolve_voc_xml(image_path, src_root, xml_dir=xml_dir)
    ytxt = resolve_yolo_label(image_path, src_root, labels_dir=labels_dir)
    xml = resolve_voc_xml(image_path, src_root, xml_dir=xml_dir)
    if xml is not None and ytxt is None:
        return "voc", xml
    if ytxt is not None:
        return "yolo", ytxt
    if xml is not None:
        return "voc", xml
    return "yolo", None


class _LabelParseError(ValueError):
    pass


def _read_nonempty_lines(path: Path) -> list[str]:
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def _parse_yolo_raw(label_path: Path) -> list[dict]:
    lines = _read_nonempty_lines(label_path)
    items = []
    for idx, line in enumerate(lines):
        tokens = line.split()
        item = {
            "box_index": idx,
            "kind": "yolo",
            "cls_token": tokens[0] if tokens else "",
            "cls_raw": None,
            "cls_error": None,
            "coords_norm": None,
        }
        if tokens:
            try:
                item["cls_raw"] = int(tokens[0])
            except (TypeError, ValueError):
                item["cls_error"] = "non_integer"
        else:
            item["cls_error"] = "missing"
        if len(tokens) >= 5:
            vals = []
            for tok in tokens[1:5]:
                try:
                    vals.append(float(tok))
                except (TypeError, ValueError):
                    vals.append(float("nan"))
            item["coords_norm"] = tuple(vals)
        items.append(item)
    return items


def _parse_voc_raw(xml_path: Path) -> list[dict]:
    try:
        tree = ET.parse(str(xml_path))
        root = tree.getroot()
    except Exception as exc:
        raise _LabelParseError(f"VOC XML 解析失败: {xml_path}: {exc}") from exc
    items = []
    for idx, obj in enumerate(root.findall(".//object")):
        name_el = obj.find("name")
        name = name_el.text.strip() if name_el is not None and name_el.text else ""
        bnd = obj.find("bndbox")
        coords = None
        if bnd is not None:
            vals = []
            for tag in ("xmin", "ymin", "xmax", "ymax"):
                el = bnd.find(tag)
                if el is None or el.text is None:
                    vals.append(float("nan"))
                else:
                    try:
                        vals.append(float(el.text.strip()))
                    except ValueError:
                        vals.append(float("nan"))
            coords = tuple(vals)
        items.append(
            {
                "box_index": idx,
                "kind": "voc",
                "cls_raw": name,
                "cls_error": None if name else "missing",
                "coords_px": coords,
            }
        )
    return items


def _parse_raw_label(label_path: Path, fmt: str) -> list[dict]:
    if fmt == "voc":
        return _parse_voc_raw(label_path)
    return _parse_yolo_raw(label_path)


def _raw_item_to_pixel(item: dict, width: int, height: int) -> tuple[float, float, float, float]:
    if item.get("kind") == "voc":
        coords = item.get("coords_px")
        if coords is None:
            return (float("nan"), float("nan"), float("nan"), float("nan"))
        x1, y1, x2, y2 = coords
        return (float(x1), float(y1), float(x2), float(y2))
    coords = item.get("coords_norm")
    if coords is None:
        return (float("nan"), float("nan"), float("nan"), float("nan"))
    cx, cy, w, h = coords
    w_px = w * width
    h_px = h * height
    cx_px = cx * width
    cy_px = cy * height
    return (cx_px - w_px / 2.0, cy_px - h_px / 2.0, cx_px + w_px / 2.0, cy_px + h_px / 2.0)


# ---------------------------------------------------------------------------
# 像素级框清洗（§5.3）
# ---------------------------------------------------------------------------
def _clean_box_items(items, width: float, height: float, allow_cls=None) -> dict:
    """统一像素框清洗：非法/OOB/过小剔除，轻微越界裁剪，去重并转归一化坐标。"""
    if width <= 0 or height <= 0:
        raise ValueError(f"图像宽高必须为正: width={width}, height={height}")
    clipped = 0
    dropped_invalid = 0
    dropped_oob = 0
    dropped_too_small = 0
    duplicates = 0
    seen: set[tuple] = set()
    out_boxes = []
    oob_eps = 1e-9  # 容忍归一化像素换回产生的浮点边界抖动（如 0.005000000000000002）

    for raw in items:
        if isinstance(raw, dict):
            x1, y1, x2, y2 = (raw.get(k) for k in ("x1", "y1", "x2", "y2"))
            cls = raw.get("cls")
            box_index = raw.get("box_index")
            extra = raw
        else:
            x1, y1, x2, y2, cls = raw[:5]
            box_index = raw[5] if len(raw) > 5 else None
            extra = {}
        if allow_cls is not None and cls not in allow_cls:
            continue
        try:
            x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
        except (TypeError, ValueError):
            dropped_invalid += 1
            continue
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            dropped_invalid += 1
            continue
        if x2 <= x1 or y2 <= y1:
            dropped_invalid += 1
            continue

        ox1 = max(0.0, -x1) / width
        oy1 = max(0.0, -y1) / height
        ox2 = max(0.0, x2 - width) / width
        oy2 = max(0.0, y2 - height) / height
        max_over = max(ox1, oy1, ox2, oy2)
        if max_over > 0.005 + oob_eps:
            dropped_oob += 1
            continue
        if max_over > 1e-6:
            clipped += 1
        # 轻微越界或极微小浮点误差统一夹紧到图像内
        x1 = min(max(x1, 0.0), width)
        y1 = min(max(y1, 0.0), height)
        x2 = min(max(x2, 0.0), width)
        y2 = min(max(y2, 0.0), height)
        if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
            dropped_too_small += 1
            continue

        dedup_key = (cls, round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2))
        if dedup_key in seen:
            duplicates += 1
            continue
        seen.add(dedup_key)

        cx = (x1 + x2) / (2.0 * width)
        cy = (y1 + y2) / (2.0 * height)
        w_norm = (x2 - x1) / width
        h_norm = (y2 - y1) / height
        cx = min(max(cx, 0.0), 1.0)
        cy = min(max(cy, 0.0), 1.0)
        w_norm = min(max(w_norm, 0.0), 1.0)
        h_norm = min(max(h_norm, 0.0), 1.0)
        item_out = dict(extra)
        item_out.update(
            {
                "cls": cls,
                "box_index": box_index,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "cx": cx,
                "cy": cy,
                "w": w_norm,
                "h": h_norm,
                "area_ratio": w_norm * h_norm,
            }
        )
        out_boxes.append(item_out)

    return {
        "boxes": out_boxes,
        "clipped_boxes": clipped,
        "dropped_invalid_boxes": dropped_invalid,
        "dropped_oob_boxes": dropped_oob,
        "dropped_too_small_boxes": dropped_too_small,
        "duplicate_boxes_removed": duplicates,
    }


def clean_boxes_xyxy(boxes_xyxy, class_ids_or_names, width, height, allow_cls=None) -> dict:
    """公开清洗入口：像素 xyxy 列表 + 类别列表 → 清洗后归一化框与计数。

    返回 dict：``boxes``（含 cls/xyxy/cx/cy/w/h/area_ratio/box_index）与
    ``clipped_boxes`` / ``dropped_invalid_boxes`` / ``dropped_oob_boxes`` /
    ``dropped_too_small_boxes`` / ``duplicate_boxes_removed``。
    """
    boxes = list(boxes_xyxy)
    if isinstance(class_ids_or_names, (str, int)):
        classes = [class_ids_or_names] * len(boxes)
    else:
        classes = list(class_ids_or_names)
        if len(classes) != len(boxes):
            raise ValueError("boxes_xyxy 与 class_ids_or_names 长度不一致")
    items = []
    for idx, (box, cls) in enumerate(zip(boxes, classes)):
        x1, y1, x2, y2 = box
        items.append(
            {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "cls": cls,
                "box_index": idx,
            }
        )
    return _clean_box_items(items, width, height, allow_cls=allow_cls)


def _format_yolo_line(cls, cx, cy, w, h) -> str:
    return f"{int(cls)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def _is_huawei_row(row: dict) -> bool:
    return (
        str(row.get("source_label_origin", "")) == "huawei_gt_mapped"
        or str(row.get("source", "")) == "huawei43"
    )


def _orig_split_from_rel(rel_path: str) -> str:
    parts = PurePosixPath(str(rel_path).replace("\\", "/")).parts
    for part in reversed(parts[:-1]):
        low = part.lower()
        if low in VALID_SPLITS:
            return low
    return "unknown"


def infer_batch_group_id(rel_path, src_root, source_tag: str) -> str:
    """从源相对路径推断拍摄批次硬分组 id（保留中文与原始大小写）。

    规则：
    1. 取 ``rel_path`` 的父目录 parts（不含文件名），从末尾连续剥掉
       ``GENERIC_GROUP_DIR_NAMES`` 中的通用目录段；
    2. 若仍有剩余目录段，返回 ``f"{source_tag}/{'/'.join(parts)}"``；
    3. 若剥后为空（散图根目录或根/images/ 下），取输入根目录名（zip 取 stem），
       仅当根名非空且不在通用目录集合中时返回 ``f"{source_tag}/{root_name}"``；
    4. 其余返回空串，交给下游 pHash 微簇分组，避免把散图并成巨组。
    """
    rel_posix = PurePosixPath(str(rel_path).replace("\\", "/"))
    parts = list(rel_posix.parent.parts)
    while parts and str(parts[-1]).lower() in GENERIC_GROUP_DIR_NAMES:
        parts.pop()
    if parts:
        return f"{source_tag}/{'/'.join(str(p) for p in parts)}"

    root_path = Path(str(src_root))
    if root_path.suffix.lower() == ".zip":
        root_name = root_path.stem
    else:
        root_name = root_path.name
    if root_name and root_name.lower() not in GENERIC_GROUP_DIR_NAMES:
        return f"{source_tag}/{root_name}"
    return ""


def _assert_safe_output_dir(out_path: Path, protected_paths=()) -> Path:
    out_res = Path(out_path).resolve()
    protected = {REPO_ROOT.resolve(), Path.cwd().resolve()}
    for p in protected_paths:
        if p is not None:
            protected.add(Path(p).resolve())
    for p in protected:
        if os.path.normcase(str(out_res)) == os.path.normcase(str(p)):
            raise ValueError(f"拒绝危险的输出路径（指向受保护目录）: {out_res}")
    anchor = Path(out_res.anchor)
    if out_res == anchor or out_res.parent == anchor:
        raise ValueError(f"拒绝危险的输出路径（上级为磁盘根目录）: {out_res}")
    return out_res


def _check_out_dir_collision(out_path: Path, overwrite: bool) -> None:
    out_path = Path(out_path)
    if not out_path.exists():
        return
    if not out_path.is_dir():
        raise FileExistsError(f"输出路径已存在且不是目录: {out_path}")
    if any(out_path.iterdir()) and not overwrite:
        raise FileExistsError(f"输出目录非空且未指定 --overwrite: {out_path}")


def _clean_managed(out_path: Path, dir_names, file_names) -> None:
    out_path = Path(out_path)
    out_path.mkdir(parents=True, exist_ok=True)
    for name in dir_names:
        target = out_path / name
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
    for name in file_names:
        target = out_path / name
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()


def _check_zip_safe(zf: zipfile.ZipFile) -> None:
    for info in zf.infolist():
        name = info.filename
        if not name:
            continue
        if PurePosixPath(name).is_absolute():
            raise ValueError(f"危险 zip 成员（绝对路径）: {name!r}")
        norm = name.replace("\\", "/")
        if norm.startswith("/") or PurePosixPath(norm).is_absolute():
            raise ValueError(f"危险 zip 成员（绝对路径）: {name!r}")
        if re.match(r"^[A-Za-z]:", norm):
            raise ValueError(f"危险 zip 成员（盘符路径）: {name!r}")
        parts = PurePosixPath(norm).parts
        if any(part == ".." for part in parts):
            raise ValueError(f"危险 zip 成员（含 .. 路径段）: {name!r}")


def _extract_zip_safe(zip_path: Path, extract_to: Path, overwrite: bool) -> dict:
    zip_path = Path(zip_path).resolve()
    extract_to = Path(extract_to)
    zip_sha = _sha256_file(zip_path)
    zip_bytes = zip_path.stat().st_size
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        _check_zip_safe(zf)  # 安全校验先于任何解压/建目录动作
        file_count = sum(1 for info in infos if not info.is_dir())
        if extract_to.exists():
            if not extract_to.is_dir():
                raise FileExistsError(f"--extract-to 已存在且不是目录: {extract_to}")
            if any(extract_to.iterdir()) and not overwrite:
                raise FileExistsError(
                    f"--extract-to 目录非空且未指定 --overwrite: {extract_to}"
                )
        _assert_safe_output_dir(extract_to, protected_paths=[zip_path.parent])
        if extract_to.exists() and overwrite:
            for child in extract_to.iterdir():
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
        extract_to.mkdir(parents=True, exist_ok=True)
        dest_root = extract_to.resolve()
        for info in infos:
            name = info.filename.replace("\\", "/")
            if not name:
                continue
            rel_parts = [p for p in PurePosixPath(name).parts if p not in ("", ".")]
            if not rel_parts:
                continue
            target = dest_root.joinpath(*rel_parts)
            target_res = target.resolve()
            if target_res != dest_root and dest_root not in target_res.parents:
                raise ValueError(f"危险 zip 成员（解压越界）: {info.filename!r}")
            if info.is_dir() or name.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src_f, open(target, "wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)
    return {
        "zip_sha256": zip_sha,
        "zip_bytes": zip_bytes,
        "zip_file_count": file_count,
        "extract_to": str(extract_to.resolve()),
    }


def _prepare_source(src, extract_to=None, overwrite: bool = False):
    src_path = Path(src).resolve()
    if src_path.is_dir():
        return src_path, None
    if src_path.is_file() and src_path.suffix.lower() == ".zip":
        if not extract_to:
            raise ValueError("--src 为 zip 时必须先解压或指定 --extract-to <目录>")
        info = _extract_zip_safe(src_path, Path(extract_to), overwrite=overwrite)
        return Path(extract_to).resolve(), info
    raise ValueError(f"--src 必须是目录或 .zip 文件: {src}")


def _discover_names_from_tree(root: Path) -> dict:
    """搜索 root 及子目录一层含 names 的 yaml，并兜底 *.names。"""
    root = Path(root)
    yaml_paths: list[Path] = []
    for p in sorted(root.iterdir(), key=lambda x: x.as_posix()):
        if p.is_file() and p.suffix.lower() in (".yaml", ".yml"):
            yaml_paths.append(p)
        elif p.is_dir():
            for q in sorted(p.iterdir(), key=lambda x: x.as_posix()):
                if q.is_file() and q.suffix.lower() in (".yaml", ".yml"):
                    yaml_paths.append(q)
    yaml_candidates = []
    for p in yaml_paths:
        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if isinstance(data, dict) and "names" in data:
            try:
                names = _names_from_yaml_data(data, p)
            except ValueError:
                continue
            score = (
                1 if ("nc" in data or "train" in data) else 0,
                1 if p.name.lower() in ("data.yaml", "trash.yaml") else 0,
            )
            yaml_candidates.append({"path": p, "names": names, "score": score})
    yaml_candidates.sort(key=lambda c: (-c["score"][0], -c["score"][1], c["path"].as_posix()))
    if yaml_candidates:
        best = yaml_candidates[0]
        return {
            "names": best["names"],
            "path": best["path"],
            "kind": "yaml",
            "yaml_files_with_names": [str(c["path"]) for c in yaml_candidates],
        }
    # 兜底 *.names（root 及子目录一层），优先 trash.names/data.names 等字典序
    names_files = []
    for p in sorted(root.iterdir(), key=lambda x: x.as_posix()):
        if p.is_file() and p.suffix.lower() == ".names":
            names_files.append(p)
        elif p.is_dir():
            for q in sorted(p.iterdir(), key=lambda x: x.as_posix()):
                if q.is_file() and q.suffix.lower() == ".names":
                    names_files.append(q)
    if names_files:
        p = names_files[0]
        return {
            "names": load_source_names(p),
            "path": p,
            "kind": "names",
            "yaml_files_with_names": [],
        }
    return {"names": None, "path": None, "kind": None, "yaml_files_with_names": []}


def _read_override_csv(path) -> dict[tuple[str, int], int]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"--override-csv 文件不存在: {p}")
    overrides: dict[tuple[str, int], int] = {}
    with open(p, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("override CSV 缺少表头")
        required = {"rel_path", "box_index", "target_id"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"override CSV 缺少必需列: {sorted(missing)}")
        for lineno, row in enumerate(reader, start=2):
            rel = _norm_rel_path(row.get("rel_path") or "")
            if not rel:
                raise ValueError(f"override CSV 第 {lineno} 行 rel_path 为空")
            try:
                box_index = int(str(row.get("box_index", "")).strip())
            except (TypeError, ValueError) as exc:
                raise ValueError(f"override CSV 第 {lineno} 行 box_index 非整数") from exc
            try:
                target_id = int(str(row.get("target_id", "")).strip())
            except (TypeError, ValueError) as exc:
                raise ValueError(f"override CSV 第 {lineno} 行 target_id 非整数") from exc
            if target_id not in (0, 1, 2, 3):
                raise ValueError(
                    f"override CSV 第 {lineno} 行 target_id 超出 0..3: {target_id}"
                )
            key = (rel, box_index)
            if key in overrides:
                raise ValueError(f"override CSV 存在重复键: {key}")
            overrides[key] = target_id
    return overrides


# ---------------------------------------------------------------------------
# audit：数据源头审计
# ---------------------------------------------------------------------------
def _discover_source_names_for_cli(src_root: Path, explicit_path, for_huawei: bool) -> dict:
    if explicit_path:
        return {
            "names": load_source_names(explicit_path),
            "path": Path(explicit_path).resolve(),
            "kind": "explicit",
            "yaml_files_with_names": [],
        }
    found = _discover_names_from_tree(src_root)
    if for_huawei:
        # huawei 自动兜底优先级：trash.yaml / data.yaml / *.names 已由发现器排序；
        # 若发现器拿到 yaml 则直接用，否则 names 兜底；都没有则返回 None。
        return found
    return found


def _write_source_audit_manifest(path: Path, rows: list[dict]) -> None:
    write_manifest(path, rows)


def audit_dataset(
    src,
    out,
    *,
    source_tag: str = "source",
    fmt: str = "auto",
    labels_dir=None,
    xml_dir=None,
    mapping_path=None,
    source_names_path=None,
    extract_to=None,
    overwrite: bool = False,
    include_unlabeled: bool = False,
    nc: int | None = None,
    confirm_source_gt: bool = False,
    label_origin: str = "public_gt",
    blur_threshold: float = 60.0,
) -> dict:
    """只读源数据审计，写出审计报告、源清单与拉普拉斯模糊候选清单。"""
    if fmt not in ("auto", "yolo", "voc"):
        raise ValueError(f"非法 --format: {fmt}")
    if label_origin not in VALID_ORIGINS:
        raise ValueError(f"非法 --label-origin: {label_origin}")
    if nc is not None and nc <= 0:
        raise ValueError("--nc 必须为正整数")

    out_path = Path(out)
    _assert_safe_output_dir(out_path)
    _check_out_dir_collision(out_path, overwrite)

    mapping = None
    mapping_index = None
    mapping_sha = None
    if mapping_path:
        mapping_path_obj = Path(mapping_path).resolve()
        mapping = load_mapping(mapping_path_obj)
        validate_mapping(mapping)
        mapping_index = _build_mapping_index(mapping)
        mapping_sha = _sha256_file(mapping_path_obj)

    src_root, zip_info = _prepare_source(src, extract_to=extract_to, overwrite=overwrite)

    names_info = _discover_source_names_for_cli(
        src_root, source_names_path, for_huawei=bool(mapping_path)
    )
    source_names = names_info.get("names")
    names_source = names_info.get("kind") or "fallback_positional"
    source_names_file = str(names_info["path"]) if names_info.get("path") else None
    yaml_files_with_names = names_info.get("yaml_files_with_names", [])

    # 映射预览若给了 mapping 且有源类名，校验所有源类名均可查（未知名字不静默）
    if mapping_index is not None and source_names:
        _validate_all_huawei_names(source_names, mapping_index)

    images = _iter_images(src_root)
    corrupt_images: list[str] = []
    corrupt_label_files: list[str] = []
    seen_sha: set[str] = set()
    dup_sha_count = 0
    missing_label_count = 0
    empty_label_count = 0
    total_valid_boxes = 0
    clipped_boxes = 0
    dropped_invalid_boxes = 0
    dropped_oob_boxes = 0
    dropped_too_small_boxes = 0
    duplicate_boxes_removed = 0
    invalid_cls_boxes = 0

    all_areas: list[float] = []
    class_areas: dict[str, list[float]] = defaultdict(list)
    class_img_sets: dict[str, set[str]] = defaultdict(set)
    class_names: dict[str, str | None] = {}
    class_box_counts: dict[str, int] = defaultdict(int)
    image_full_box_count = 0
    images_with_boxes = 0

    manifest_rows: list[dict] = []
    all_source_files: set[Path] = set()
    blur_rows: list[dict] = []

    for img_path in images:
        rel = img_path.relative_to(src_root).as_posix()
        all_source_files.add(img_path.resolve())
        img = imread_unicode(img_path)
        if img is None:
            corrupt_images.append(rel)
            continue
        # 拉普拉斯方差：所有成功解码的图像都进入模糊候选清单（只列清单，不删图）
        if img.ndim == 2:
            gray = img
        elif img.ndim == 3 and img.shape[2] == 1:
            gray = img[:, :, 0]
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        blur_rows.append(
            {
                "rel_path": rel,
                "image_path": str(img_path.resolve()),
                "laplacian_var": lap_var,
            }
        )
        try:
            sha = _sha256_file(img_path)
        except OSError:
            corrupt_images.append(rel)
            continue
        try:
            phash = _phash_from_image(img)
        except Exception:
            corrupt_images.append(rel)
            continue
        if sha in seen_sha:
            dup_sha_count += 1
            continue
        seen_sha.add(sha)

        actual_fmt, label_path = _select_label_for_image(
            img_path,
            src_root,
            fmt,
            labels_dir=labels_dir,
            xml_dir=xml_dir,
        )
        raw_boxes: list[dict] = []
        parse_failed = False
        if label_path is None:
            missing_label_count += 1
            if not include_unlabeled:
                # 默认跳过缺标签图，不作为 0 框候选纳入 unique 清单
                pass
        else:
            all_source_files.add(label_path.resolve())
            try:
                raw_boxes = _parse_raw_label(label_path, actual_fmt)
            except _LabelParseError:
                corrupt_label_files.append(str(label_path.resolve()))
                parse_failed = True
            if not parse_failed and len(raw_boxes) == 0:
                empty_label_count += 1
            if not parse_failed and actual_fmt == "yolo":
                try:
                    raw_text = label_path.read_text(encoding="utf-8-sig", errors="replace")
                    if raw_text.strip() == "":
                        # 已在 len(raw_boxes)==0 计过，此处仅保留语义明确
                        pass
                except OSError:
                    pass
        if parse_failed:
            continue
        if label_path is None and not include_unlabeled:
            continue

        height, width = img.shape[:2]
        clean_items: list[dict] = []
        for item in raw_boxes:
            if actual_fmt == "yolo":
                cls = item.get("cls_raw")
                upper = None
                if source_names is not None:
                    upper = len(source_names)
                elif nc is not None:
                    upper = nc
                if cls is None or cls < 0 or (upper is not None and cls >= upper):
                    invalid_cls_boxes += 1
                    continue
                key = str(int(cls))
                if source_names is not None and 0 <= int(cls) < len(source_names):
                    class_names[key] = source_names[int(cls)]
                else:
                    class_names.setdefault(key, None)
            else:
                raw_name = item.get("cls_raw")
                if not isinstance(raw_name, str) or not raw_name.strip():
                    invalid_cls_boxes += 1
                    continue
                key = raw_name.strip()
                class_names[key] = key
            x1, y1, x2, y2 = _raw_item_to_pixel(item, width, height)
            clean_items.append(
                {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "cls": key,
                    "box_index": item.get("box_index"),
                }
            )
        cleaned = _clean_box_items(clean_items, width, height)
        clipped_boxes += cleaned["clipped_boxes"]
        dropped_invalid_boxes += cleaned["dropped_invalid_boxes"]
        dropped_oob_boxes += cleaned["dropped_oob_boxes"]
        dropped_too_small_boxes += cleaned["dropped_too_small_boxes"]
        duplicate_boxes_removed += cleaned["duplicate_boxes_removed"]
        valid_boxes = cleaned["boxes"]
        total_valid_boxes += len(valid_boxes)

        image_areas = []
        for b in valid_boxes:
            area = float(b["area_ratio"])
            all_areas.append(area)
            image_areas.append(area)
            key = str(b["cls"])
            class_areas[key].append(area)
            class_img_sets[key].add(rel)
            class_box_counts[key] += 1
        if image_areas:
            images_with_boxes += 1
            if float(np.median(image_areas)) > 0.8:
                image_full_box_count += 1

        # audit 清单：标签存在或显式 --include-unlabeled 的 0 框候选
        if label_path is not None or include_unlabeled:
            n_boxes = len(valid_boxes)
            row = {
                "image_id": sha,
                "rel_path": rel,
                "image_path": str(img_path.resolve()),
                "source": source_tag,
                "source_label_origin": label_origin,
                "orig_split": _orig_split_from_rel(rel),
                "group_id": infer_batch_group_id(rel, src, source_tag),
                "sha256": sha,
                "phash": phash,
                "split": "",
                "label_file": str(label_path.resolve()) if label_path is not None else "",
                "n_boxes": n_boxes,
                "review_status": "confirmed" if confirm_source_gt else "pending",
                "verified_empty": "1" if n_boxes == 0 else "0",
                "confirmed_by": "--confirm-source-gt" if confirm_source_gt else "",
                "updated_at": _now_iso(),
            }
            manifest_rows.append(row)

    # 按源类别统计
    by_source_class = {}
    for key in sorted(class_areas.keys(), key=lambda s: (len(s), s)):
        areas = class_areas[key]
        if not areas:
            continue
        gt08 = sum(1 for a in areas if a > 0.8)
        by_source_class[key] = {
            "source_class": key,
            "source_name": class_names.get(key),
            "valid_boxes": len(areas),
            "images": len(class_img_sets[key]),
            "median_box_area_ratio": float(np.median(areas)),
            "mean_box_area_ratio": float(np.mean(areas)),
            "frac_boxes_area_gt_0_8": gt08 / len(areas),
        }
    if all_areas:
        median_area = float(np.median(all_areas))
        mean_area = float(np.mean(all_areas))
        frac_gt08 = sum(1 for a in all_areas if a > 0.8) / len(all_areas)
    else:
        median_area = 0.0
        mean_area = 0.0
        frac_gt08 = 0.0
    flagged_source_classes = [
        key
        for key, st in by_source_class.items()
        if st["median_box_area_ratio"] > 0.8 and st["frac_boxes_area_gt_0_8"] > 0.5
    ]
    full_image_ratio = (
        image_full_box_count / images_with_boxes if images_with_boxes else 0.0
    )
    suspected_full = image_full_box_count > 0

    mapping_preview = None
    if mapping is not None:
        preview_by_class = {}
        target_box_counts = {"0": 0, "1": 0, "2": 0, "3": 0}
        if mapping_index is not None:
            for key, st in by_source_class.items():
                name = st.get("source_name")
                if not name:
                    preview_by_class[key] = {
                        "source_name": None,
                        "decision": None,
                        "error": "no_source_name",
                        "valid_boxes": st["valid_boxes"],
                    }
                    continue
                try:
                    entry = _lookup_mapping_entry(mapping_index, name)
                except ValueError as exc:
                    preview_by_class[key] = {
                        "source_name": name,
                        "decision": None,
                        "error": str(exc),
                        "valid_boxes": st["valid_boxes"],
                    }
                    continue
                preview_by_class[key] = {
                    "source_name": name,
                    "source_id": entry["source_id"],
                    "decision": entry["decision"],
                    "target_id": entry.get("target_id"),
                    "candidate_target_ids": entry.get("candidate_target_ids", []),
                    "valid_boxes": st["valid_boxes"],
                }
                if entry["decision"] == "D":
                    target_box_counts[str(entry["target_id"])] += st["valid_boxes"]
        mapping_preview = {
            "mapping_path": str(Path(mapping_path).resolve()),
            "mapping_sha256": mapping_sha,
            "review_status": mapping.get("review_status"),
            "by_source_class": preview_by_class,
            "predicted_target_box_counts": target_box_counts,
        }

    sample_files = []
    for p in sorted(all_source_files, key=lambda x: x.as_posix())[:20]:
        if not p.is_file():
            continue
        try:
            rel = p.relative_to(src_root).as_posix()
        except ValueError:
            rel = p.name
        sample_files.append(
            {
                "path": str(p),
                "rel_path": rel,
                "sha256": _sha256_file(p),
                "bytes": p.stat().st_size,
            }
        )

    blur_threshold_val = float(blur_threshold)
    blur_rows.sort(key=lambda r: (r["laplacian_var"], r["rel_path"]))
    blur_csv_rows = []
    for item in blur_rows:
        lap_var = item["laplacian_var"]
        blur_csv_rows.append(
            {
                "rel_path": item["rel_path"],
                "image_path": item["image_path"],
                "laplacian_var": f"{lap_var:.4f}",
                "is_blur_candidate": "1" if lap_var < blur_threshold_val else "0",
            }
        )
    blur_candidate_count = sum(
        1 for r in blur_csv_rows if r["is_blur_candidate"] == "1"
    )
    blur_candidates_csv = (out_path / "blur_candidates.csv").resolve()

    report = {
        "source": str(Path(src).resolve()),
        "src_root": str(src_root),
        "source_tag": source_tag,
        "format": fmt,
        "image_count_scanned": len(images),
        "unique_images": len(seen_sha),
        "corrupt_images": corrupt_images,
        "corrupt_images_count": len(corrupt_images),
        "corrupt_label_files": corrupt_label_files,
        "corrupt_label_files_count": len(corrupt_label_files),
        "duplicate_sha256_images": dup_sha_count,
        "missing_label_images": missing_label_count,
        "empty_label_files": empty_label_count,
        "total_valid_boxes": total_valid_boxes,
        "by_source_class": by_source_class,
        "median_box_area_ratio": median_area,
        "mean_box_area_ratio": mean_area,
        "frac_boxes_area_gt_0_8": frac_gt08,
        "suspected_full_image_box_labels": bool(suspected_full),
        "full_image_box_label_image_ratio": full_image_ratio,
        "flagged_source_classes": flagged_source_classes,
        "full_image_box_note": "仅作人工复核提示，不自动删除（近景拍摄单件物品也可能合理大框）",
        "clipped_boxes": clipped_boxes,
        "dropped_invalid_boxes": dropped_invalid_boxes,
        "dropped_oob_boxes": dropped_oob_boxes,
        "dropped_too_small_boxes": dropped_too_small_boxes,
        "duplicate_boxes_removed": duplicate_boxes_removed,
        "invalid_cls_boxes": invalid_cls_boxes,
        "names_source": names_source,
        "source_names": source_names if source_names is not None else [],
        "source_names_file": source_names_file,
        "yaml_name_files": yaml_files_with_names,
        "mapping_preview": mapping_preview,
        "sha256_of_files_sample": sample_files,
        "blur_threshold": blur_threshold_val,
        "blur_candidates_csv": str(blur_candidates_csv),
        "blur_candidate_count": int(blur_candidate_count),
        "blur_note": "模糊清单仅供人工删留参考，脚本未自动删除或剔除任何图像",
    }
    if zip_info is not None:
        report.update(zip_info)
    else:
        report.update({"zip_sha256": None, "zip_bytes": None, "zip_file_count": None})

    out_path.mkdir(parents=True, exist_ok=True)
    report_path = out_path / "audit_report.json"
    manifest_path = out_path / "source_audit_manifest.csv"
    _atomic_write_csv(
        blur_candidates_csv,
        ["rel_path", "image_path", "laplacian_var", "is_blur_candidate"],
        blur_csv_rows,
    )
    _atomic_write_json(report_path, report)
    _write_source_audit_manifest(manifest_path, manifest_rows)

    print(
        f"[audit] scanned={report['image_count_scanned']} unique={report['unique_images']} "
        f"corrupt={report['corrupt_images_count']} valid_boxes={total_valid_boxes} "
        f"blur_candidates={report['blur_candidate_count']} "
        f"report={report_path}"
    )
    return report


# ---------------------------------------------------------------------------
# convert：清洗/映射/转 YOLO 干净池
# ---------------------------------------------------------------------------
def convert_dataset(
    src,
    out,
    *,
    source_kind: str,
    source_tag: str | None = None,
    fmt: str = "auto",
    mapping_path=None,
    source_names_path=None,
    override_csv=None,
    label_origin: str | None = None,
    confirm_labels: bool = False,
    labels_dir=None,
    xml_dir=None,
    keep_empty: bool = False,
    overwrite: bool = False,
    extract_to=None,
) -> dict:
    """转换源数据为干净 YOLO 池（图片/标签/classes.txt/clean_manifest.csv/报告）。"""
    if source_kind not in ("public4", "huawei43", "yolo_local"):
        raise ValueError(f"非法 --source-kind: {source_kind}")
    if fmt not in ("auto", "yolo", "voc"):
        raise ValueError(f"非法 --format: {fmt}")

    default_tag = {"public4": "public4", "huawei43": "huawei43", "yolo_local": "campus"}[
        source_kind
    ]
    tag = source_tag if source_tag else default_tag
    default_origin = {
        "public4": "public_gt",
        "huawei43": "huawei_gt_mapped",
        "yolo_local": "human_manual",
    }[source_kind]
    origin = label_origin if label_origin else default_origin
    if origin not in VALID_ORIGINS:
        raise ValueError(f"非法 --label-origin: {origin}")

    # 华为门禁：在开始任何文件写入（含 zip 解压）之前完成
    mapping = None
    mapping_index = None
    mapping_sha = None
    if source_kind == "huawei43":
        if not mapping_path:
            raise ValueError("huawei43 转换必须提供 --mapping <json>")
        mapping_path_obj = Path(mapping_path).resolve()
        mapping = load_mapping(mapping_path_obj)
        validate_mapping(mapping)
        assert_mapping_approved(mapping)
        mapping_index = _build_mapping_index(mapping)
        mapping_sha = _sha256_file(mapping_path_obj)
    elif mapping_path:
        # 非华为源不使用映射表；仍计算哈希以便报告追溯
        mapping_path_obj = Path(mapping_path).resolve()
        mapping_sha = _sha256_file(mapping_path_obj)

    overrides = _read_override_csv(override_csv) if override_csv else {}

    src_path_resolved = Path(src).resolve()
    out_path = Path(out)
    _assert_safe_output_dir(out_path, protected_paths=[src_path_resolved])
    _check_out_dir_collision(out_path, overwrite)

    src_root, zip_info = _prepare_source(src, extract_to=extract_to, overwrite=overwrite)

    # 源类别名与类别映射白名单（写入前全量校验）
    names_info = _discover_source_names_for_cli(
        src_root, source_names_path, for_huawei=(source_kind == "huawei43")
    )
    source_names = names_info.get("names")
    names_source = names_info.get("kind") or "fallback_positional"
    source_names_file = str(names_info["path"]) if names_info.get("path") else None
    yaml_files_with_names = names_info.get("yaml_files_with_names", [])

    warnings: list[str] = []
    public_targets = None
    if source_kind == "huawei43":
        if not source_names:
            raise ValueError("huawei43 转换必须能解析非空 --source-names 或源内 names 文件")
        if mapping_index is None:
            raise ValueError("huawei43 映射索引缺失")
        _validate_all_huawei_names(source_names, mapping_index)
    elif source_names is not None:
        if not source_names:
            raise ValueError("source_names 不能为空")
        public_targets = _resolve_public_names(source_names)
        if source_kind == "public4":
            # 即使名称顺序不同也按名称映射；仅无 names 时走位置兜底
            pass
    else:
        if source_kind == "public4":
            names_source = "fallback_positional"
            warnings.append(
                "public4 未找到含 names 的 yaml，按位置 0..3 映射（names_source=fallback_positional）"
            )
        else:
            names_source = "fallback_positional"
    if source_kind == "public4" and source_names is None:
        names_source = "fallback_positional"

    # 预扫描：所有门禁（未知类别/越界类 id/override 规则/坏标签 XML）都在写出前完成
    images = _iter_images(src_root)
    seen_sha: set[str] = set()
    used_stems: dict[str, str] = {}
    plans: list[dict] = []
    corrupt_images: list[str] = []
    corrupt_label_files: list[str] = []
    missing_label_images = 0
    empty_label_files = 0
    duplicate_sha_skipped = 0
    clipped_boxes = 0
    dropped_invalid_boxes = 0
    dropped_oob_boxes = 0
    dropped_too_small_boxes = 0
    duplicate_boxes_removed = 0
    dropped_by_X = 0
    dropped_by_X_by_source: dict[str, int] = defaultdict(int)
    skipped_pending_C = 0
    skipped_pending_C_by_source: dict[str, int] = defaultdict(int)
    converted_by_D = 0
    converted_by_C_override = 0
    dropped_images_zero_boxes = 0
    output_boxes_per_class = {str(c): 0 for c in range(4)}
    output_images_per_class = {str(c): 0 for c in range(4)}
    seen_box_keys: set[tuple[str, int]] = set()

    for img_path in images:
        rel = img_path.relative_to(src_root).as_posix()
        img = imread_unicode(img_path)
        if img is None:
            corrupt_images.append(rel)
            continue
        try:
            sha = _sha256_file(img_path)
        except OSError:
            corrupt_images.append(rel)
            continue
        if sha in seen_sha:
            duplicate_sha_skipped += 1
            continue
        seen_sha.add(sha)
        try:
            phash = _phash_from_image(img)
        except Exception:
            corrupt_images.append(rel)
            seen_sha.discard(sha)
            continue

        actual_fmt, label_path = _select_label_for_image(
            img_path, src_root, fmt, labels_dir=labels_dir, xml_dir=xml_dir
        )
        if label_path is None:
            missing_label_images += 1
            raw_boxes: list[dict] = []
        else:
            try:
                raw_boxes = _parse_raw_label(label_path, actual_fmt)
            except _LabelParseError:
                corrupt_label_files.append(str(label_path.resolve()))
                continue
            if len(raw_boxes) == 0:
                empty_label_files += 1
            # 记录实际存在于源标签中的 (rel, box_index)，用于拒绝未匹配 override 键；
            # 仅成功定位并解析标签的图片计入（缺标签/损坏/重复 sha 跳过图不计）。
            for item in raw_boxes:
                bi = item.get("box_index")
                if isinstance(bi, int) and not isinstance(bi, bool):
                    seen_box_keys.add((rel, bi))

        height, width = img.shape[:2]
        mapped_items: list[dict] = []
        for item in raw_boxes:
            box_index = int(item.get("box_index"))
            if source_kind == "huawei43":
                if actual_fmt == "yolo":
                    cls_raw = item.get("cls_raw")
                    if cls_raw is None or cls_raw < 0 or cls_raw >= len(source_names):
                        raise ValueError(
                            f"标签类别索引越界/非法: {label_path} line={box_index + 1} cls={cls_raw!r}"
                        )
                    src_name = source_names[cls_raw]
                else:
                    cls_raw = item.get("cls_raw")
                    if not isinstance(cls_raw, str) or not cls_raw.strip():
                        raise ValueError(f"VOC object 缺少类别名: {label_path} object={box_index}")
                    src_name = cls_raw.strip()
                try:
                    entry = _lookup_mapping_entry(mapping_index, src_name)
                except ValueError as exc:
                    raise ValueError(f"{exc}（文件: {label_path}）") from exc
                decision = entry["decision"]
                key = (rel, box_index)
                if decision == "X":
                    if key in overrides:
                        raise PermissionError(
                            f"X 类禁止映射，override 也不行: {src_name!r} "
                            f"(rel_path={rel}, box_index={box_index})"
                        )
                    dropped_by_X += 1
                    dropped_by_X_by_source[src_name] += 1
                    continue
                if decision == "D":
                    if key in overrides:
                        raise ValueError(
                            f"D 类固定目标不允许 override 篡改: {src_name!r} "
                            f"(rel_path={rel}, box_index={box_index})"
                        )
                    target_cls = int(entry["target_id"])
                    converted_by_D += 1
                else:  # C
                    if key not in overrides:
                        skipped_pending_C += 1
                        skipped_pending_C_by_source[src_name] += 1
                        continue
                    ov = int(overrides[key])
                    if ov not in entry["candidate_target_ids"]:
                        raise ValueError(
                            f"C 类 override 目标 {ov} 不在候选集 "
                            f"{entry['candidate_target_ids']} 内: {src_name!r} "
                            f"(rel_path={rel}, box_index={box_index})"
                        )
                    target_cls = ov
                    converted_by_C_override += 1
            else:
                if actual_fmt == "yolo":
                    cls_raw = item.get("cls_raw")
                    if cls_raw is None or cls_raw < 0:
                        raise ValueError(
                            f"标签类别非法（非整数或越界）: {label_path} line={box_index + 1} "
                            f"cls={item.get('cls_token')!r}"
                        )
                    if public_targets is not None:
                        if cls_raw >= len(public_targets):
                            raise ValueError(
                                f"标签类别越界: {label_path} line={box_index + 1} cls={cls_raw}"
                            )
                        target_cls = int(public_targets[cls_raw])
                    else:
                        if cls_raw not in (0, 1, 2, 3):
                            raise ValueError(
                                f"标签类别越界（public4/yolo_local 仅允许 0..3）: "
                                f"{label_path} line={box_index + 1} cls={cls_raw}"
                            )
                        target_cls = int(cls_raw)
                else:
                    raw_name = item.get("cls_raw")
                    if not isinstance(raw_name, str) or not raw_name.strip():
                        raise ValueError(f"VOC object 缺少类别名: {label_path} object={box_index}")
                    try:
                        target_cls = _resolve_alias_name(raw_name)
                    except ValueError as exc:
                        raise ValueError(f"{exc}（文件: {label_path}）") from exc
            x1, y1, x2, y2 = _raw_item_to_pixel(item, width, height)
            mapped_items.append(
                {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "cls": int(target_cls),
                    "box_index": box_index,
                }
            )

        cleaned = _clean_box_items(mapped_items, width, height)
        clipped_boxes += cleaned["clipped_boxes"]
        dropped_invalid_boxes += cleaned["dropped_invalid_boxes"]
        dropped_oob_boxes += cleaned["dropped_oob_boxes"]
        dropped_too_small_boxes += cleaned["dropped_too_small_boxes"]
        duplicate_boxes_removed += cleaned["duplicate_boxes_removed"]
        valid_boxes = cleaned["boxes"]
        if not valid_boxes:
            if not keep_empty:
                dropped_images_zero_boxes += 1
                continue

        safe_tag = _safe_tag(tag)
        stem = f"{safe_tag}_{sha[:16]}"
        if stem in used_stems and used_stems[stem] != sha:
            stem = f"{safe_tag}_{sha}"
        used_stems[stem] = sha
        ext = img_path.suffix.lower()
        if ext not in IMAGE_EXTS:
            ext = ".img"
        out_img_path = (out_path / "images" / f"{stem}{ext}").resolve()
        out_lab_path = (out_path / "labels" / f"{stem}.txt").resolve()

        n_boxes = len(valid_boxes)
        verified_empty = "1" if n_boxes == 0 else "0"
        if source_kind == "public4":
            review_status = "confirmed"
            confirmed_by = "source_gt"
        elif source_kind == "huawei43":
            review_status = "confirmed"
            confirmed_by = "approved_mapping_plus_human_override"
        else:
            if confirm_labels:
                review_status = "confirmed"
                confirmed_by = "--confirm-labels"
            else:
                review_status = "pending"
                confirmed_by = ""
        # 0 框背景图仅在 yolo_local 且显式 --confirm-labels 时才允许 confirmed；
        # 防止未经人工确认的空预测被当作背景负样本导出。
        if verified_empty == "1" and not (
            source_kind == "yolo_local" and confirm_labels
        ):
            review_status = "pending"
            confirmed_by = ""

        row = {
            "image_id": sha,
            "rel_path": rel,
            "image_path": str(out_img_path),
            "source": tag,
            "source_label_origin": origin,
            "orig_split": _orig_split_from_rel(rel),
            "group_id": infer_batch_group_id(rel, src, tag),
            "sha256": sha,
            "phash": phash,
            "split": "",
            "label_file": str(out_lab_path),
            "n_boxes": n_boxes,
            "review_status": review_status,
            "verified_empty": verified_empty,
            "confirmed_by": confirmed_by,
            "updated_at": _now_iso(),
        }
        labels_text = "".join(
            _format_yolo_line(b["cls"], b["cx"], b["cy"], b["w"], b["h"]) + "\n"
            for b in valid_boxes
        )
        plans.append(
            {
                "src_img_path": img_path,
                "out_img_path": out_img_path,
                "out_lab_path": out_lab_path,
                "labels_text": labels_text,
                "row": row,
                "boxes": valid_boxes,
                "phash": phash,
            }
        )
        for b in valid_boxes:
            output_boxes_per_class[str(b["cls"])] += 1
        seen_cls = {int(b["cls"]) for b in valid_boxes}
        for c in seen_cls:
            output_images_per_class[str(c)] += 1

    missing_label_warning = (
        f"[convert][警告] 有 {missing_label_images} 张图片未找到对应标签文件而跳过，"
        f"请确认目录镜像或 --labels-dir/--xml-dir 设置"
    )
    # 未匹配 override 键检查放在空产出检查之前：用户写错键导致 C 全跳过时，
    # 优先暴露 override 键错误原因；仍发生在清理/创建输出目录与写清单之前。
    unmatched_override_keys = sorted(set(overrides.keys()) - seen_box_keys)
    if unmatched_override_keys:
        if missing_label_images > 0:
            print(missing_label_warning)
        shown = unmatched_override_keys[:10]
        keys_text = ", ".join(f"({rel!r}, {box_index})" for rel, box_index in shown)
        raise ValueError(
            f"override CSV 含未匹配的键（共 {len(unmatched_override_keys)} 条，"
            f"最多展示前 10 条）: {keys_text}；"
            "rel_path 必须与源目录相对 POSIX 路径完全一致，"
            "box_index 必须为从 0 开始且真实存在的标注框序号；"
            "上述键在源标注中不存在"
        )
    # 防静默空产出：在清理/创建输出目录与写 clean_manifest.csv 之前拒绝空结果，
    # 避免失败时留下误导性的空清单或空目录产物。
    if len(plans) == 0:
        if missing_label_images > 0:
            print(missing_label_warning)
        raise RuntimeError(
            "convert 清洗后有效图像数为 0，拒绝生成空清单"
            "（请检查标签是否匹配、--labels-dir/--xml-dir 路径、"
            "类别白名单是否全部跳过、源目录是否含图）"
        )

    # 所有门禁与预扫描均已通过，才清理/创建输出目录并落盘
    _clean_managed(
        out_path,
        dir_names=["images", "labels"],
        file_names=["clean_manifest.csv", "classes.txt", "convert_report.json"],
    )
    (out_path / "images").mkdir(parents=True, exist_ok=True)
    (out_path / "labels").mkdir(parents=True, exist_ok=True)
    # 遍历/输出顺序按图片 rel_path 字典序（plans 已由 _iter_images 排序，仍显式稳定排序）
    plans.sort(key=lambda p: p["row"]["rel_path"])

    manifest_rows = []
    for plan in plans:
        plan["out_img_path"].parent.mkdir(parents=True, exist_ok=True)
        plan["out_lab_path"].parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(plan["src_img_path"], plan["out_img_path"])
        with open(plan["out_lab_path"], "w", encoding="utf-8", newline="") as f:
            f.write(plan["labels_text"])
        plan["row"]["updated_at"] = _now_iso()
        manifest_rows.append(plan["row"])

    classes_text = "\n".join(CLASS_NAMES_EN) + "\n"
    (out_path / "classes.txt").write_text(classes_text, encoding="utf-8")
    clean_manifest_path = out_path / "clean_manifest.csv"
    write_manifest(clean_manifest_path, manifest_rows)

    report = {
        "source": str(Path(src).resolve()),
        "src_root": str(src_root),
        "source_kind": source_kind,
        "source_tag": tag,
        "label_origin": origin,
        "format": fmt,
        "images_scanned": len(images),
        "input_images": len(images),
        "corrupt_images_skipped": len(corrupt_images),
        "corrupt_images": corrupt_images,
        "corrupt_label_files": corrupt_label_files,
        "corrupt_label_files_count": len(corrupt_label_files),
        "missing_label_images": missing_label_images,
        "empty_label_files": empty_label_files,
        "duplicate_sha256_skipped": duplicate_sha_skipped,
        "output_images": len(manifest_rows),
        "output_total_boxes": sum(int(r["n_boxes"]) for r in manifest_rows),
        "output_boxes_per_class": output_boxes_per_class,
        "output_images_per_class": output_images_per_class,
        "dropped_by_X": dropped_by_X,
        "dropped_by_X_by_source_class": dict(dropped_by_X_by_source),
        "skipped_pending_C": skipped_pending_C,
        "skipped_pending_C_by_source_class": dict(skipped_pending_C_by_source),
        "converted_by_D": converted_by_D,
        "converted_by_C_override": converted_by_C_override,
        "clipped_boxes": clipped_boxes,
        "dropped_invalid_boxes": dropped_invalid_boxes,
        "dropped_oob_boxes": dropped_oob_boxes,
        "dropped_too_small_boxes": dropped_too_small_boxes,
        "duplicate_boxes_removed": duplicate_boxes_removed,
        "dropped_images_zero_boxes": dropped_images_zero_boxes,
        "mapping_sha256": mapping_sha,
        "source_names": source_names if source_names is not None else [],
        "source_names_file": source_names_file,
        "names_source": names_source,
        "yaml_name_files": yaml_files_with_names,
        "override_csv": str(Path(override_csv).resolve()) if override_csv else None,
        "warnings": warnings,
        "clean_manifest": str(clean_manifest_path.resolve()),
        "classes_txt": str((out_path / "classes.txt").resolve()),
        "keep_empty": bool(keep_empty),
        "confirm_labels": bool(confirm_labels),
    }
    if zip_info is not None:
        report.update(zip_info)
    else:
        report.update({"zip_sha256": None, "zip_bytes": None, "zip_file_count": None})
    _atomic_write_json(out_path / "convert_report.json", report)

    print(
        f"[convert] images={report['images_scanned']} output_images={report['output_images']} "
        f"boxes={report['output_total_boxes']} dropped_X={dropped_by_X} "
        f"pending_C={skipped_pending_C} manifest={clean_manifest_path}"
    )
    if missing_label_images > 0:
        print(missing_label_warning)
    return report


# ---------------------------------------------------------------------------
# split：合并、防泄漏分组、分层 7:2:1
# ---------------------------------------------------------------------------
def _parse_ratios(ratios) -> tuple[float, float, float]:
    if isinstance(ratios, str):
        parts = [p.strip() for p in ratios.split(",")]
    else:
        parts = [str(x).strip() for x in ratios]
    if len(parts) != 3:
        raise ValueError("--ratios 必须为逗号分隔的 3 个非负数")
    try:
        vals = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"--ratios 解析失败: {ratios!r}") from exc
    if any((not math.isfinite(v)) or v < 0 for v in vals):
        raise ValueError(f"--ratios 必须为 3 个非负数: {ratios!r}")
    if abs(sum(vals) - 1.0) > 1e-6:
        raise ValueError(f"--ratios 三个数之和必须为 1（容差 1e-6）: {ratios!r} sum={sum(vals)}")
    return float(vals[0]), float(vals[1]), float(vals[2])


def _read_label_cls_counts(label_path) -> list[int]:
    counts = [0, 0, 0, 0]
    text = Path(label_path).read_text(encoding="utf-8-sig", errors="replace")
    for line in text.splitlines():
        tokens = line.strip().split()
        if not tokens:
            continue
        try:
            cls = int(tokens[0])
        except (TypeError, ValueError):
            continue
        if 0 <= cls <= 3:
            counts[cls] += 1
    return counts


def _write_lines_no_bom(path: Path, lines: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(f"{line}\n" for line in lines)
    _atomic_write_text(path, text, encoding="utf-8")


def _box_counts_dict(counts: list[int]) -> dict[str, int]:
    return {str(c): int(counts[c]) for c in range(4)}


def split_dataset(
    manifest_paths,
    out_manifest,
    splits_dir,
    *,
    ratios="0.7,0.2,0.1",
    seed: int = 42,
    phash_radius: int = 2,
    max_group_size: int = 20,
    huawei_max_train_ratio: float = 0.2,
    allow_unconfirmed: bool = False,
    respect_input_group_id: bool = True,
    overwrite: bool = False,
) -> dict:
    """合并多来源 manifest，全局分组后按 7:2:1 分层划分并自检防泄漏。"""
    if isinstance(manifest_paths, (str, os.PathLike)):
        manifest_paths = [manifest_paths]
    manifest_paths = [Path(p) for p in manifest_paths]
    if not manifest_paths:
        raise ValueError("至少需要一个 --manifest")
    r_train, r_val, r_test = _parse_ratios(ratios)
    ratio_list = [r_train, r_val, r_test]
    ratio_map = {"train": r_train, "val": r_val, "test": r_test}
    if huawei_max_train_ratio < 0:
        raise ValueError("--huawei-max-train-ratio 不能为负数")

    combined: list[dict] = []
    for mp in manifest_paths:
        combined.extend(read_manifest(mp))

    # 校验必填字段基本合法性
    for idx, row in enumerate(combined):
        if row.get("review_status") not in VALID_REVIEW_STATUS:
            raise ValueError(
                f"manifest 第 {idx} 行 review_status 非法: {row.get('review_status')!r}"
            )
        for field in ("sha256", "phash", "image_path", "label_file", "source", "rel_path"):
            if not str(row.get(field, "")).strip():
                raise ValueError(f"manifest 第 {idx} 行缺少必填字段 {field}")
        if row.get("source_label_origin") not in VALID_ORIGINS:
            raise ValueError(
                f"manifest 第 {idx} 行 source_label_origin 非法: "
                f"{row.get('source_label_origin')!r}"
            )

    excluded_not_confirmed = 0
    eligible: list[dict] = []
    for row in combined:
        rs = row.get("review_status")
        if rs == "confirmed":
            eligible.append(row)
        elif allow_unconfirmed and rs == "pending":
            eligible.append(row)
        else:
            excluded_not_confirmed += 1

    # 先按输入顺序与 rel_path 稳定排序（Python sort 稳定，相同 rel_path 保留原序）
    eligible = sorted(eligible, key=lambda r: str(r.get("rel_path", "")))

    # 精确 sha256 跨来源去重：同 sha 只保留第一张
    dedup_sha_removed = 0
    deduped: list[dict] = []
    seen_sha: set[str] = set()
    for row in eligible:
        sha = str(row.get("sha256", "")).strip().lower()
        if sha in seen_sha:
            dedup_sha_removed += 1
            continue
        seen_sha.add(sha)
        row["sha256"] = sha
        deduped.append(row)

    # 路径必须存在；重算图片真实 sha256 并修正不一致
    sha256_mismatch_updated = 0
    for row in deduped:
        img_path = Path(row["image_path"])
        if not img_path.is_file():
            raise FileNotFoundError(
                f"清单指向的图片不存在，请重新生成干净池: {img_path}"
            )
        label_path = Path(row["label_file"])
        if not label_path.is_file():
            raise FileNotFoundError(
                f"清单指向的标签不存在，请重新生成干净池: {label_path}"
            )
        actual_sha = _sha256_file(img_path)
        if actual_sha != row["sha256"]:
            row["sha256"] = actual_sha
            row["image_id"] = actual_sha
            sha256_mismatch_updated += 1
        row["_cls_counts"] = _read_label_cls_counts(label_path)

    # 全局分组（尊重输入非空 group_id 作为显式硬分组，除非显式关闭）
    group_records = []
    for row in deduped:
        raw_gid = str(row.get("group_id", "") or "").strip()
        group_records.append(
            {
                "sha256": row["sha256"],
                "phash": row.get("phash", ""),
                "group_id": raw_gid if respect_input_group_id else "",
            }
        )
    assigned_groups = compute_groups(
        group_records,
        phash_radius=int(phash_radius),
        max_group_size=int(max_group_size),
    )
    for row, gid in zip(deduped, assigned_groups):
        row["group_id"] = gid

    # 构建组特征（含按来源拆分的框数/图数，确保跨来源同组也能正确更新）
    groups: dict[str, dict] = {}
    for row in deduped:
        gid = row["group_id"]
        if gid not in groups:
            groups[gid] = {
                "rows": [],
                "src_counts": Counter(),
                "src_cls_counts": defaultdict(lambda: [0, 0, 0, 0]),
                "has_huawei": False,
            }
        g = groups[gid]
        g["rows"].append(row)
        src = row["source"]
        g["src_counts"][src] += 1
        cnts = row["_cls_counts"]
        for c in range(4):
            g["src_cls_counts"][src][c] += cnts[c]
        if _is_huawei_row(row):
            g["has_huawei"] = True
    for g in groups.values():
        g["img_count"] = len(g["rows"])
        g["total_boxes"] = sum(sum(v) for v in g["src_cls_counts"].values())

    all_sources = sorted({row["source"] for row in deduped})
    source_is_huawei = {s: False for s in all_sources}
    for row in deduped:
        if _is_huawei_row(row):
            source_is_huawei[row["source"]] = True

    total_boxes_by_source = {
        s: [0, 0, 0, 0] for s in all_sources
    }
    total_imgs_by_source = Counter()
    for row in deduped:
        src = row["source"]
        total_imgs_by_source[src] += 1
        for c in range(4):
            total_boxes_by_source[src][c] += row["_cls_counts"][c]

    target_boxes: dict[str, dict[str, list[float]]] = {}
    target_imgs: dict[str, dict[str, float]] = {}
    for s in all_sources:
        target_boxes[s] = {}
        target_imgs[s] = {}
        if source_is_huawei[s]:
            for sp in VALID_SPLITS:
                if sp == "train":
                    target_boxes[s][sp] = [float(v) for v in total_boxes_by_source[s]]
                    target_imgs[s][sp] = float(total_imgs_by_source[s])
                else:
                    target_boxes[s][sp] = [0.0, 0.0, 0.0, 0.0]
                    target_imgs[s][sp] = 0.0
        else:
            for sp in VALID_SPLITS:
                rt = ratio_map[sp]
                target_boxes[s][sp] = [v * rt for v in total_boxes_by_source[s]]
                target_imgs[s][sp] = total_imgs_by_source[s] * rt

    cur_boxes = {
        s: {sp: [0, 0, 0, 0] for sp in VALID_SPLITS} for s in all_sources
    }
    cur_imgs = {s: {sp: 0 for sp in VALID_SPLITS} for s in all_sources}

    def cost_if_add(group: dict, add_split: str) -> float:
        cost = 0.0
        for src in all_sources:
            hw = source_is_huawei[src]
            split_iter = ["train"] if hw else list(VALID_SPLITS)
            g_cls = group["src_cls_counts"].get(src)
            g_img = group["src_counts"].get(src, 0)
            for sp in split_iter:
                add_boxes = g_cls if (sp == add_split and g_cls is not None) else None
                add_img = g_img if sp == add_split else 0
                for c in range(4):
                    cur_val = cur_boxes[src][sp][c] + (add_boxes[c] if add_boxes else 0)
                    tgt = target_boxes[src][sp][c]
                    diff = (cur_val - tgt) / max(tgt, 1.0)
                    cost += diff * diff
                cur_img = cur_imgs[src][sp] + add_img
                tgt_img = target_imgs[src][sp]
                diff_img = (cur_img - tgt_img) / max(tgt_img, 1.0)
                cost += 0.5 * diff_img * diff_img
        return cost

    def apply_group(group: dict, split: str) -> None:
        for src, img_cnt in group["src_counts"].items():
            cur_imgs[src][split] += img_cnt
        for src, cls_counts in group["src_cls_counts"].items():
            for c in range(4):
                cur_boxes[src][split][c] += cls_counts[c]
        for row in group["rows"]:
            row["split"] = split

    # 预生成与组输入行序无关的随机键：先排序组 id，再依次 rng.random()
    rng = random.Random(seed)
    g_keys = {gid: rng.random() for gid in sorted(groups.keys())}
    ordered_gids = sorted(
        groups.keys(),
        key=lambda gid: (-groups[gid]["total_boxes"], g_keys[gid], gid),
    )
    for gid in ordered_gids:
        group = groups[gid]
        candidates = ["train"] if group["has_huawei"] else list(VALID_SPLITS)
        best_split = None
        best_cost = None
        for sp in candidates:
            c = cost_if_add(group, sp)
            if best_cost is None or c < best_cost:
                best_cost = c
                best_split = sp
        apply_group(group, best_split)

    # 后置非空保护
    non_empty_fix_moves = 0
    warnings: list[str] = []
    group_count = len(groups)

    def split_image_counts() -> Counter:
        return Counter(row["split"] for row in deduped)

    def split_group_ids() -> dict[str, set[str]]:
        res = {sp: set() for sp in VALID_SPLITS}
        for row in deduped:
            res[row["split"]].add(row["group_id"])
        return res

    def move_group_to(gid: str, new_split: str) -> None:
        for row in groups[gid]["rows"]:
            row["split"] = new_split

    small_sample_warning = group_count < 3
    if group_count >= 3:
        for _ in range(group_count + 2):
            counts = split_image_counts()
            empty_splits = [sp for sp in VALID_SPLITS if counts[sp] == 0]
            if not empty_splits:
                break
            target_empty = empty_splits[0]
            sg = split_group_ids()
            donors = sorted(
                [
                    sp
                    for sp in VALID_SPLITS
                    if sp != target_empty and counts[sp] > 0 and len(sg[sp]) >= 2
                ],
                key=lambda sp: (-counts[sp], sp),
            )
            moved = False
            for donor in donors:
                train_non_hw = [
                    gid for gid in sg["train"] if not groups[gid]["has_huawei"]
                ]
                candidates = []
                for gid in sg[donor]:
                    grp = groups[gid]
                    if grp["has_huawei"]:
                        continue
                    # 若从 train 移走唯一/最后一组非华为组，会使后续华为配额失去
                    # 校园训练框分母且可能清空训练集；宁可保留并在 warnings 说明。
                    if donor == "train" and len(train_non_hw) <= 1:
                        continue
                    # 移除后 donor 仍非空
                    if grp["img_count"] < counts[donor]:
                        candidates.append(gid)
                if not candidates:
                    continue
                chosen = min(candidates, key=lambda gid: (groups[gid]["img_count"], gid))
                move_group_to(chosen, target_empty)
                non_empty_fix_moves += 1
                moved = True
                break
            if not moved:
                warnings.append(
                    f"无法在不破坏华为仅训练/非空约束的前提下填充空 split: {target_empty}"
                )
                break
    else:
        # 组数不足三份时不强行造空集，仅确保 train 非空
        counts = split_image_counts()
        if counts["train"] == 0 and groups:
            gid = min(groups.keys(), key=lambda g: (groups[g]["img_count"], g))
            move_group_to(gid, "train")

    # 华为训练集占比硬上限（按目标类逐类配额，逐图贪心打包）
    campus_train_boxes = [0, 0, 0, 0]
    huawei_train_rows: list[dict] = []
    for row in deduped:
        if row["split"] != "train":
            continue
        if _is_huawei_row(row):
            huawei_train_rows.append(row)
        elif (
            row.get("source_label_origin") in ("human_manual", "model_prelabel_human_reviewed")
            or row.get("source") == "campus"
        ):
            for c in range(4):
                campus_train_boxes[c] += row["_cls_counts"][c]
    huawei_boxes_before = [0, 0, 0, 0]
    for row in huawei_train_rows:
        for c in range(4):
            huawei_boxes_before[c] += row["_cls_counts"][c]
    caps = [
        int(math.floor(huawei_max_train_ratio * campus_train_boxes[c])) for c in range(4)
    ]

    hw_by_sha = {row["sha256"]: row for row in huawei_train_rows}
    all_hw_shas = sorted(hw_by_sha.keys())
    kept_hw_shas: set[str] = set()
    skipped_hw_shas: set[str] = set()
    kept_hw_counts = [0, 0, 0, 0]
    active_classes = [
        c for c in range(4) if huawei_boxes_before[c] > caps[c]
    ]
    for c in active_classes:
        rng_c = random.Random(seed + 1000 + c)
        order = list(all_hw_shas)
        rng_c.shuffle(order)
        for sha in order:
            if sha in skipped_hw_shas or sha in kept_hw_shas:
                continue
            row = hw_by_sha[sha]
            rc = row["_cls_counts"]
            if rc[c] == 0:
                continue
            if kept_hw_counts[c] + rc[c] > caps[c]:
                skipped_hw_shas.add(sha)
                continue
            if any(kept_hw_counts[d] + rc[d] > caps[d] for d in range(4)):
                skipped_hw_shas.add(sha)
                continue
            kept_hw_shas.add(sha)
            for d in range(4):
                kept_hw_counts[d] += rc[d]

    excluded_hw_rows = [
        row for row in huawei_train_rows if row["sha256"] in skipped_hw_shas
    ]
    excluded_hw_shas = {row["sha256"] for row in excluded_hw_rows}
    out_rows = [
        row
        for row in deduped
        if not (_is_huawei_row(row) and row["sha256"] in excluded_hw_shas)
    ]
    excluded_huawei_over_cap = len(excluded_hw_shas)

    # 自检：所有华为行必须在 train；无 sha256/group_id 泄漏
    huawei_in_val_test = 0
    for row in out_rows:
        if _is_huawei_row(row):
            if row["split"] != "train":
                huawei_in_val_test += 1
    if huawei_in_val_test:
        raise AssertionError(
            f"存在 {huawei_in_val_test} 条华为行不在 train（val/test 禁止华为数据）"
        )
    assert_no_leakage(out_rows)

    # 统计清单/报告
    actual_huawei = [0, 0, 0, 0]
    for row in out_rows:
        if row["split"] == "train" and _is_huawei_row(row):
            for c in range(4):
                actual_huawei[c] += row["_cls_counts"][c]
    huawei_train_cap_info = {}
    for c in range(4):
        huawei_train_cap_info[str(c)] = {
            "campus_train_boxes": int(campus_train_boxes[c]),
            "cap": int(caps[c]),
            "actual_huawei_boxes": int(actual_huawei[c]),
            "huawei_train_boxes_before": int(huawei_boxes_before[c]),
        }

    out_rows.sort(key=lambda r: str(r.get("rel_path", "")))
    # 输出前刷新 updated_at，并清理内部临时键（写 manifest 会自动忽略，但保持整洁）
    for row in out_rows:
        row["updated_at"] = _now_iso()
        row.pop("_cls_counts", None)

    total_boxes = 0
    splits_summary = {}
    for sp in VALID_SPLITS:
        sp_rows = [r for r in out_rows if r["split"] == sp]
        box_counts = [0, 0, 0, 0]
        for row in sp_rows:
            # 从标签文件重新读，保持报告与实际标签一致
            counts = _read_label_cls_counts(row["label_file"])
            for c in range(4):
                box_counts[c] += counts[c]
        total_boxes += sum(box_counts)
        splits_summary[sp] = {
            "image_count": len(sp_rows),
            "box_counts": _box_counts_dict(box_counts),
            "total_boxes": int(sum(box_counts)),
            "group_count": len({r["group_id"] for r in sp_rows}),
        }

    by_source_summary = {}
    for src in sorted({r["source"] for r in out_rows}):
        by_source_summary[src] = {}
        for sp in VALID_SPLITS:
            sp_rows = [r for r in out_rows if r["source"] == src and r["split"] == sp]
            box_counts = [0, 0, 0, 0]
            for row in sp_rows:
                counts = _read_label_cls_counts(row["label_file"])
                for c in range(4):
                    box_counts[c] += counts[c]
            by_source_summary[src][sp] = {
                "image_count": len(sp_rows),
                "box_counts": _box_counts_dict(box_counts),
                "total_boxes": int(sum(box_counts)),
            }

    leakage = find_leakage(out_rows)
    if leakage["cross_split_sha256"] or leakage["cross_split_group_ids"]:
        raise AssertionError(f"划分结果存在泄漏: {leakage}")

    summary = {
        "ratios": ratio_list,
        "ratio_map": ratio_map,
        "seed": int(seed),
        "phash_radius": int(phash_radius),
        "max_group_size": int(max_group_size),
        "total_images": len(out_rows),
        "total_boxes": int(total_boxes),
        "splits": splits_summary,
        "by_source": by_source_summary,
        "leakage": leakage,
        "huawei_in_val_test": int(huawei_in_val_test),
        "huawei_train_cap_info": huawei_train_cap_info,
        "excluded_not_confirmed": excluded_not_confirmed,
        "dedup_sha256_removed": dedup_sha_removed,
        "sha256_mismatch_updated": sha256_mismatch_updated,
        "excluded_huawei_over_cap": int(excluded_huawei_over_cap),
        "excluded_huawei_over_cap_rows": len(excluded_hw_rows),
        "small_sample_warning": bool(small_sample_warning),
        "non_empty_fix_moves": int(non_empty_fix_moves),
        "warnings": warnings,
    }

    splits_dir = Path(splits_dir)
    # splits-dir 目标文件冲突必须在写任何文件前检查
    actual_sources = sorted({r["source"] for r in out_rows})
    planned_files = [
        splits_dir / "split_manifest.csv",
        splits_dir / "train.txt",
        splits_dir / "val.txt",
        splits_dir / "test.txt",
        splits_dir / "split_summary.json",
    ]
    for src in actual_sources:
        safe_src = _safe_tag(src)
        for sp in VALID_SPLITS:
            planned_files.append(splits_dir / f"{safe_src}_{sp}.txt")
    if splits_dir.exists() and not splits_dir.is_dir():
        raise FileExistsError(f"--splits-dir 已存在且不是目录: {splits_dir}")
    if not overwrite:
        for p in planned_files:
            if p.exists():
                raise FileExistsError(
                    f"--splits-dir 目标文件已存在且未指定 --overwrite: {p}"
                )

    out_manifest = Path(out_manifest)
    write_manifest(out_manifest, out_rows)
    splits_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(splits_dir / "split_manifest.csv", out_rows)

    for sp in VALID_SPLITS:
        lines = sorted(
            Path(r["image_path"]).resolve().as_posix()
            for r in out_rows
            if r["split"] == sp
        )
        _write_lines_no_bom(splits_dir / f"{sp}.txt", lines)
    for src in actual_sources:
        safe_src = _safe_tag(src)
        for sp in VALID_SPLITS:
            lines = sorted(
                Path(r["image_path"]).resolve().as_posix()
                for r in out_rows
                if r["source"] == src and r["split"] == sp
            )
            _write_lines_no_bom(splits_dir / f"{safe_src}_{sp}.txt", lines)
    _atomic_write_json(splits_dir / "split_summary.json", summary)

    print(
        f"[split] images={summary['total_images']} boxes={summary['total_boxes']} "
        f"train={splits_summary['train']['image_count']} "
        f"val={splits_summary['val']['image_count']} "
        f"test={splits_summary['test']['image_count']} "
        f"manifest={out_manifest}"
    )
    return summary


# ---------------------------------------------------------------------------
# export / stats 共用统计与导出
# ---------------------------------------------------------------------------
STATS_MAIN_COLUMNS = [
    "class_id",
    "class_name_en",
    "class_name_zh",
    "train_images",
    "val_images",
    "test_images",
    "total_images",
    "train_boxes",
    "val_boxes",
    "test_boxes",
    "total_boxes",
]

STATS_BY_SOURCE_COLUMNS = [
    "split",
    "source",
    "class_id",
    "class_name_en",
    "class_name_zh",
    "image_count",
    "box_count",
]


def write_dataset_stats(
    rows,
    stats_csv,
    *,
    split_filter: str | None = None,
    source_filter: str | None = None,
    review_gate: dict | None = None,
) -> dict:
    """以 manifest 行对应 label_file 实际行内容重算数据集统计并写 3 个文件。

    - 主表 4 个类别行 + 1 个合计行；各类别图像数=含该类至少一个框的图像数，
      合计行图像数按清单图像行独立计数（多标签图不会重复累加），
      合计行框数=四类框数之和。
    - by_source 长表覆盖所有实际出现 source × train/val/test × 4 类，含 0 行，
      不含合计行。
    - summary JSON 含总览、分 split/来源计数与门禁拒绝计数。
    """
    stats_csv = Path(stats_csv)
    filtered_rows = []
    for row in rows:
        if split_filter and str(row.get("split", "")) != split_filter:
            continue
        if source_filter and str(row.get("source", "")) != source_filter:
            continue
        filtered_rows.append(row)

    total_rows_by_split = {sp: 0 for sp in VALID_SPLITS}
    class_boxes = {sp: [0, 0, 0, 0] for sp in VALID_SPLITS}
    class_img_sets = {sp: [set(), set(), set(), set()] for sp in VALID_SPLITS}
    actual_sources = sorted({str(r.get("source", "")) for r in filtered_rows})
    by_source_rows_total = {
        src: {sp: 0 for sp in VALID_SPLITS} for src in actual_sources
    }
    by_source_boxes = {
        src: {sp: [0, 0, 0, 0] for sp in VALID_SPLITS} for src in actual_sources
    }
    by_source_img_sets = {
        src: {sp: [set(), set(), set(), set()] for sp in VALID_SPLITS}
        for src in actual_sources
    }

    label_cache: dict[str, list[int]] = {}
    for idx, row in enumerate(filtered_rows):
        sp = str(row.get("split", ""))
        if sp not in VALID_SPLITS:
            continue
        src = str(row.get("source", ""))
        if src not in by_source_rows_total:
            # 理论上不会发生；防御性跳过未知来源
            continue
        lab = Path(str(row.get("label_file", "")))
        if not lab.is_file():
            raise FileNotFoundError(f"统计时标签文件不存在: {lab}")
        cache_key = str(lab.resolve())
        if cache_key not in label_cache:
            label_cache[cache_key] = _read_label_cls_counts(lab)
        counts = label_cache[cache_key]
        total_rows_by_split[sp] += 1
        by_source_rows_total[src][sp] += 1
        for c in range(4):
            class_boxes[sp][c] += counts[c]
            by_source_boxes[src][sp][c] += counts[c]
            if counts[c] > 0:
                class_img_sets[sp][c].add(idx)
                by_source_img_sets[src][sp][c].add(idx)

    main_rows = []
    total_boxes_sum = 0
    for c in range(4):
        row = {
            "class_id": c,
            "class_name_en": CLASS_NAMES_EN[c],
            "class_name_zh": CLASS_NAMES_ZH[c],
            "train_images": len(class_img_sets["train"][c]),
            "val_images": len(class_img_sets["val"][c]),
            "test_images": len(class_img_sets["test"][c]),
            "train_boxes": class_boxes["train"][c],
            "val_boxes": class_boxes["val"][c],
            "test_boxes": class_boxes["test"][c],
        }
        row["total_images"] = row["train_images"] + row["val_images"] + row["test_images"]
        row["total_boxes"] = row["train_boxes"] + row["val_boxes"] + row["test_boxes"]
        total_boxes_sum += row["total_boxes"]
        main_rows.append(row)

    # 合计行图像数按清单行独立计数：多标签一图多框时四类图像数相加大于总图数
    total_images_all = sum(total_rows_by_split.values())
    total_row = {
        "class_id": -1,
        "class_name_en": "total",
        "class_name_zh": "合计",
        "train_images": total_rows_by_split["train"],
        "val_images": total_rows_by_split["val"],
        "test_images": total_rows_by_split["test"],
        "total_images": total_images_all,
        "train_boxes": sum(class_boxes["train"]),
        "val_boxes": sum(class_boxes["val"]),
        "test_boxes": sum(class_boxes["test"]),
        "total_boxes": total_boxes_sum,
    }
    main_rows.append(total_row)
    _atomic_write_csv(stats_csv, STATS_MAIN_COLUMNS, main_rows)

    by_source_csv = stats_csv.with_name(stats_csv.stem + "_by_source.csv")
    long_rows = []
    for src in actual_sources:
        for sp in VALID_SPLITS:
            for c in range(4):
                long_rows.append(
                    {
                        "split": sp,
                        "source": src,
                        "class_id": c,
                        "class_name_en": CLASS_NAMES_EN[c],
                        "class_name_zh": CLASS_NAMES_ZH[c],
                        "image_count": len(by_source_img_sets[src][sp][c]),
                        "box_count": by_source_boxes[src][sp][c],
                    }
                )
    _atomic_write_csv(by_source_csv, STATS_BY_SOURCE_COLUMNS, long_rows)

    splits_summary = {}
    for sp in VALID_SPLITS:
        bc = class_boxes[sp]
        splits_summary[sp] = {
            "image_count": int(total_rows_by_split[sp]),
            "box_counts": _box_counts_dict(bc),
            "total_boxes": int(sum(bc)),
        }
    by_source_summary = {}
    for src in actual_sources:
        by_source_summary[src] = {}
        for sp in VALID_SPLITS:
            bc = by_source_boxes[src][sp]
            by_source_summary[src][sp] = {
                "image_count": int(by_source_rows_total[src][sp]),
                "box_counts": _box_counts_dict(bc),
                "total_boxes": int(sum(bc)),
            }
    summary = {
        "total_images": int(total_images_all),
        "total_boxes": int(total_boxes_sum),
        "splits": splits_summary,
        "by_source": by_source_summary,
        "review_gate": review_gate or {},
        "filters": {"split": split_filter, "source": source_filter},
        "stats_csv": str(stats_csv),
        "by_source_csv": str(by_source_csv),
    }
    summary_json = stats_csv.with_name(stats_csv.stem + "_summary.json")
    _atomic_write_json(summary_json, summary)
    return summary


def _validate_export_label_text(text: str) -> tuple[list[dict], int, int]:
    """校验并清洗导出标签文本；返回 (有效框列表, 丢弃非法行数, 去重框数)。"""
    invalid = 0
    duplicates = 0
    seen: set[tuple] = set()
    boxes: list[dict] = []
    tol_c = 1e-6
    tol_b = 2e-6
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        tokens = line.split()
        if len(tokens) != 5:
            invalid += 1
            continue
        try:
            cls = int(tokens[0])
        except (TypeError, ValueError):
            invalid += 1
            continue
        if cls < 0 or cls > 3:
            invalid += 1
            continue
        try:
            cx, cy, w, h = (float(t) for t in tokens[1:5])
        except (TypeError, ValueError):
            invalid += 1
            continue
        if not all(math.isfinite(v) for v in (cx, cy, w, h)):
            invalid += 1
            continue
        if cx < -tol_c or cx > 1.0 + tol_c or cy < -tol_c or cy > 1.0 + tol_c:
            invalid += 1
            continue
        if w <= 0.0 or h <= 0.0 or w > 1.0 or h > 1.0:
            invalid += 1
            continue
        cx = min(max(cx, 0.0), 1.0)
        cy = min(max(cy, 0.0), 1.0)
        x1 = cx - w / 2.0
        x2 = cx + w / 2.0
        y1 = cy - h / 2.0
        y2 = cy + h / 2.0
        if x1 < -tol_b or y1 < -tol_b or x2 > 1.0 + tol_b or y2 > 1.0 + tol_b:
            invalid += 1
            continue
        x1 = min(max(x1, 0.0), 1.0)
        y1 = min(max(y1, 0.0), 1.0)
        x2 = min(max(x2, 0.0), 1.0)
        y2 = min(max(y2, 0.0), 1.0)
        nw = x2 - x1
        nh = y2 - y1
        if nw <= 0.0 or nh <= 0.0:
            invalid += 1
            continue
        ncx = (x1 + x2) / 2.0
        ncy = (y1 + y2) / 2.0
        key = (cls, round(ncx, 6), round(ncy, 6), round(nw, 6), round(nh, 6))
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        boxes.append(
            {
                "cls": cls,
                "cx": ncx,
                "cy": ncy,
                "w": nw,
                "h": nh,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            }
        )
    return boxes, invalid, duplicates


def export_dataset(
    manifest_paths,
    out_dir,
    *,
    stats_csv=None,
    overwrite: bool = False,
) -> dict:
    """门禁导出正式 YOLO 目录结构并生成 dataset_stats.csv 等统计。"""
    if isinstance(manifest_paths, (str, os.PathLike)):
        manifest_paths = [manifest_paths]
    manifest_paths = [Path(p) for p in manifest_paths]
    if not manifest_paths:
        raise ValueError("至少需要一个 --manifest")

    out_path = Path(out_dir)
    _assert_safe_output_dir(out_path)
    _check_out_dir_collision(out_path, overwrite)

    input_rows: list[dict] = []
    for mp in manifest_paths:
        input_rows.extend(read_manifest(mp))

    review_gate = {
        "total_rows": len(input_rows),
        "exported_rows": 0,
        "rejected_not_confirmed": 0,
        "rejected_by_origin_gate": 0,
        "rejected_huawei_non_train": 0,
        "skipped_no_valid_split": 0,
        "skipped_missing_or_corrupt_image": 0,
        "skipped_missing_label": 0,
        "skipped_zero_box_unverified": 0,
        "invalid_label_lines_dropped": 0,
        "duplicate_boxes_removed": 0,
    }

    accepted: list[dict] = []
    used_stems: dict[str, str] = {}
    for src_row in input_rows:
        row = dict(src_row)
        if str(row.get("review_status", "")) != "confirmed":
            review_gate["rejected_not_confirmed"] += 1
            continue
        origin = str(row.get("source_label_origin", ""))
        if origin not in EXPORT_ALLOWED_ORIGINS:
            # 包括 model_prelabel_pending：即使 CSV 被手改成 confirmed 也拒绝
            review_gate["rejected_by_origin_gate"] += 1
            continue
        split = str(row.get("split", ""))
        if split not in VALID_SPLITS:
            review_gate["skipped_no_valid_split"] += 1
            continue
        if (
            origin == "huawei_gt_mapped" or str(row.get("source", "")) == "huawei43"
        ) and split in ("val", "test"):
            review_gate["rejected_huawei_non_train"] += 1
            continue
        img_path = Path(str(row.get("image_path", "")))
        if not img_path.is_file() or imread_unicode(img_path) is None:
            review_gate["skipped_missing_or_corrupt_image"] += 1
            continue
        label_path = Path(str(row.get("label_file", "")))
        if not label_path.is_file():
            review_gate["skipped_missing_label"] += 1
            continue
        try:
            text = label_path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            review_gate["skipped_missing_label"] += 1
            continue
        boxes, invalid_cnt, dup_cnt = _validate_export_label_text(text)
        review_gate["invalid_label_lines_dropped"] += invalid_cnt
        review_gate["duplicate_boxes_removed"] += dup_cnt
        if not boxes and str(row.get("verified_empty", "")).strip() != "1":
            review_gate["skipped_zero_box_unverified"] += 1
            continue

        sha = str(row.get("sha256", "")).strip().lower()
        if not sha:
            sha = _sha256_file(img_path)
            row["sha256"] = sha
            row["image_id"] = sha
        safe_src = _safe_tag(str(row.get("source", "")))
        if len(sha) >= 16:
            stem = f"{safe_src}_{sha[:16]}"
        else:
            stem = f"{safe_src}_{sha}"
        if stem in used_stems and used_stems[stem] != sha:
            stem = f"{safe_src}_{sha}"
        used_stems[stem] = sha
        ext = img_path.suffix.lower()
        if ext not in IMAGE_EXTS:
            ext = ".jpg"
        out_img = (out_path / "images" / split / f"{stem}{ext}").resolve()
        out_lab = (out_path / "labels" / split / f"{stem}.txt").resolve()
        accepted.append(
            {
                "src_row": row,
                "src_img": img_path,
                "split": split,
                "boxes": boxes,
                "out_img": out_img,
                "out_lab": out_lab,
            }
        )

    train_count = sum(1 for a in accepted if a["split"] == "train")
    if train_count == 0:
        raise RuntimeError("导出后训练集为空，拒绝生成伪训练集")

    # 预检通过后才清理/创建输出目录
    managed_files = [
        "export_manifest.csv",
        "classes.txt",
        "export_report.json",
        "dataset_stats.csv",
        "dataset_stats_by_source.csv",
        "dataset_stats_summary.json",
    ]
    _clean_managed(out_path, dir_names=["images", "labels"], file_names=managed_files)
    for sp in VALID_SPLITS:
        (out_path / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_path / "labels" / sp).mkdir(parents=True, exist_ok=True)

    export_rows = []
    for item in accepted:
        item["out_img"].parent.mkdir(parents=True, exist_ok=True)
        item["out_lab"].parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item["src_img"], item["out_img"])
        labels_text = "".join(
            _format_yolo_line(b["cls"], b["cx"], b["cy"], b["w"], b["h"]) + "\n"
            for b in item["boxes"]
        )
        with open(item["out_lab"], "w", encoding="utf-8", newline="") as f:
            f.write(labels_text)
        row = item["src_row"]
        row["image_path"] = str(item["out_img"])
        row["label_file"] = str(item["out_lab"])
        row["n_boxes"] = len(item["boxes"])
        row["verified_empty"] = "1" if len(item["boxes"]) == 0 else "0"
        row["updated_at"] = _now_iso()
        export_rows.append(row)
    review_gate["exported_rows"] = len(export_rows)

    classes_text = "\n".join(CLASS_NAMES_EN) + "\n"
    (out_path / "classes.txt").write_text(classes_text, encoding="utf-8")
    export_manifest_path = out_path / "export_manifest.csv"
    write_manifest(export_manifest_path, export_rows)

    stats_csv_path = Path(stats_csv) if stats_csv else out_path / "dataset_stats.csv"
    stats_summary = write_dataset_stats(export_rows, stats_csv_path, review_gate=review_gate)

    split_counts = {}
    for sp in VALID_SPLITS:
        sp_rows = [r for r in export_rows if r["split"] == sp]
        split_counts[sp] = {
            "images": len(sp_rows),
            "boxes": sum(int(r["n_boxes"]) for r in sp_rows),
        }
    class_boxes = {str(c): 0 for c in range(4)}
    class_images = {str(c): 0 for c in range(4)}
    for row in export_rows:
        counts = _read_label_cls_counts(row["label_file"])
        for c in range(4):
            class_boxes[str(c)] += counts[c]
            if counts[c] > 0:
                class_images[str(c)] += 1
    report = {
        "out_dir": str(out_path.resolve()),
        "input_rows": len(input_rows),
        "exported_rows": len(export_rows),
        "exported_boxes": sum(int(r["n_boxes"]) for r in export_rows),
        "splits": split_counts,
        "class_boxes": class_boxes,
        "class_images": class_images,
        "review_gate": review_gate,
        "export_manifest": str(export_manifest_path.resolve()),
        "classes_txt": str((out_path / "classes.txt").resolve()),
        "stats_csv": str(stats_csv_path),
        "stats_by_source_csv": stats_summary["by_source_csv"],
        "stats_summary_json": str(stats_csv_path.with_name(stats_csv_path.stem + "_summary.json")),
    }
    _atomic_write_json(out_path / "export_report.json", report)
    print(
        f"[export] exported={len(export_rows)} boxes={report['exported_boxes']} "
        f"train={split_counts['train']['images']} val={split_counts['val']['images']} "
        f"test={split_counts['test']['images']} out={out_path}"
    )
    return report


def run_stats(
    manifest_paths,
    stats_csv,
    *,
    split: str | None = None,
    source: str | None = None,
) -> dict:
    if isinstance(manifest_paths, (str, os.PathLike)):
        manifest_paths = [manifest_paths]
    manifest_paths = [Path(p) for p in manifest_paths]
    if not manifest_paths:
        raise ValueError("至少需要一个 --manifest")
    rows: list[dict] = []
    for mp in manifest_paths:
        rows.extend(read_manifest(mp))
    summary = write_dataset_stats(
        rows,
        Path(stats_csv),
        split_filter=split,
        source_filter=source,
    )
    print(
        f"[stats] images={summary['total_images']} boxes={summary['total_boxes']} "
        f"csv={stats_csv}"
    )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.data_pipeline",
        description="阶段 1 数据审计/映射清洗/防泄漏划分/导出统计流水线",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="只读审计源数据并输出报告")
    p_audit.add_argument("--src", "--input", dest="src", required=True)
    p_audit.add_argument("--out", required=True)
    p_audit.add_argument("--source-tag", default="source")
    p_audit.add_argument("--format", dest="fmt", choices=["auto", "yolo", "voc"], default="auto")
    p_audit.add_argument("--labels-dir", default=None)
    p_audit.add_argument("--xml-dir", default=None)
    p_audit.add_argument("--mapping", default=None)
    p_audit.add_argument("--source-names", default=None)
    p_audit.add_argument("--extract-to", default=None)
    p_audit.add_argument("--overwrite", action="store_true")
    p_audit.add_argument("--include-unlabeled", action="store_true")
    p_audit.add_argument("--nc", type=int, default=None)
    p_audit.add_argument("--confirm-source-gt", action="store_true")
    p_audit.add_argument("--label-origin", default="public_gt")
    p_audit.add_argument("--blur-threshold", type=float, default=60.0)

    p_convert = sub.add_parser("convert", help="清洗/映射/转 YOLO 干净池")
    p_convert.add_argument("--src", "--input", dest="src", required=True)
    p_convert.add_argument("--out", required=True)
    p_convert.add_argument(
        "--source-kind", required=True, choices=["public4", "huawei43", "yolo_local"]
    )
    p_convert.add_argument("--source-tag", default=None)
    p_convert.add_argument("--format", dest="fmt", choices=["auto", "yolo", "voc"], default="auto")
    p_convert.add_argument("--mapping", default=None)
    p_convert.add_argument("--source-names", default=None)
    p_convert.add_argument("--override-csv", default=None)
    p_convert.add_argument("--label-origin", default=None)
    p_convert.add_argument("--confirm-labels", action="store_true")
    p_convert.add_argument("--labels-dir", default=None)
    p_convert.add_argument("--xml-dir", default=None)
    p_convert.add_argument("--keep-empty", action="store_true")
    p_convert.add_argument("--overwrite", action="store_true")
    p_convert.add_argument("--extract-to", default=None)

    p_split = sub.add_parser("split", help="多源合并、全局防泄漏分组与 7:2:1 划分")
    p_split.add_argument("--manifest", action="append", required=True)
    p_split.add_argument("--out-manifest", required=True)
    p_split.add_argument("--splits-dir", required=True)
    p_split.add_argument("--ratios", default="0.7,0.2,0.1")
    p_split.add_argument("--seed", type=int, default=42)
    p_split.add_argument("--phash-radius", type=int, default=2)
    p_split.add_argument("--max-group-size", type=int, default=20)
    p_split.add_argument("--huawei-max-train-ratio", type=float, default=0.2)
    p_split.add_argument("--allow-unconfirmed", action="store_true")
    p_split.add_argument(
        "--respect-input-group-id",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p_split.add_argument("--overwrite", action="store_true")

    p_export = sub.add_parser("export", help="门禁导出正式 YOLO 目录与统计")
    p_export.add_argument("--manifest", action="append", required=True)
    p_export.add_argument("--out-dir", required=True)
    p_export.add_argument("--stats-csv", default=None)
    p_export.add_argument("--overwrite", action="store_true")

    p_stats = sub.add_parser("stats", help="从已有导出清单重算统计")
    p_stats.add_argument("--manifest", action="append", required=True)
    p_stats.add_argument("--stats-csv", required=True)
    p_stats.add_argument("--split", default=None)
    p_stats.add_argument("--source", default=None)
    return parser


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "audit":
        audit_dataset(
            args.src,
            args.out,
            source_tag=args.source_tag,
            fmt=args.fmt,
            labels_dir=args.labels_dir,
            xml_dir=args.xml_dir,
            mapping_path=args.mapping,
            source_names_path=args.source_names,
            extract_to=args.extract_to,
            overwrite=args.overwrite,
            include_unlabeled=args.include_unlabeled,
            nc=args.nc,
            confirm_source_gt=args.confirm_source_gt,
            label_origin=args.label_origin,
            blur_threshold=args.blur_threshold,
        )
        return 0
    if args.command == "convert":
        convert_dataset(
            args.src,
            args.out,
            source_kind=args.source_kind,
            source_tag=args.source_tag,
            fmt=args.fmt,
            mapping_path=args.mapping,
            source_names_path=args.source_names,
            override_csv=args.override_csv,
            label_origin=args.label_origin,
            confirm_labels=args.confirm_labels,
            labels_dir=args.labels_dir,
            xml_dir=args.xml_dir,
            keep_empty=args.keep_empty,
            overwrite=args.overwrite,
            extract_to=args.extract_to,
        )
        return 0
    if args.command == "split":
        split_dataset(
            args.manifest,
            args.out_manifest,
            args.splits_dir,
            ratios=args.ratios,
            seed=args.seed,
            phash_radius=args.phash_radius,
            max_group_size=args.max_group_size,
            huawei_max_train_ratio=args.huawei_max_train_ratio,
            allow_unconfirmed=args.allow_unconfirmed,
            respect_input_group_id=args.respect_input_group_id,
            overwrite=args.overwrite,
        )
        return 0
    if args.command == "export":
        export_dataset(
            args.manifest,
            args.out_dir,
            stats_csv=args.stats_csv,
            overwrite=args.overwrite,
        )
        return 0
    if args.command == "stats":
        run_stats(
            args.manifest,
            args.stats_csv,
            split=args.split,
            source=args.source,
        )
        return 0
    raise ValueError(f"未知子命令: {args.command}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
