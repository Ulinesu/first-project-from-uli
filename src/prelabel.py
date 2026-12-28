"""阶段 1：模型预标注生成、LabelImg 修框回写与人工确认门禁。

本模块与数据模块完全解耦，仅共享固定的 Manifest 列契约（见 ``MANIFEST_COLUMNS``）。
设计红线：
- 模型预标注结果全部为 ``pending``，且 ``verified_empty`` 恒为 ``'0'``；
  模型没有检出目标绝不等于人工确认的无目标背景图；
- 只有经人工修框回写并 ``--mark-confirmed`` 的记录（且标签来源在可信白名单内）
  才可能进入训练导出；
- ``predict_with_yolo`` 内部延迟导入 ``ultralytics``，模块顶层不导入
  ``ultralytics`` / ``torch``，保证单元测试导入迅速。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from src.category_map import CLASS_NAMES_EN

__all__ = [
    "MANIFEST_COLUMNS",
    "TRUSTED_LABEL_ORIGINS",
    "VALID_REVIEW_STATUS",
    "IMAGE_SUFFIXES",
    "compute_phash",
    "sha256_file",
    "predict_with_yolo",
    "run_prelabel",
    "import_review",
    "eligible_for_export",
    "main",
]

# 注意：本工单卡片“一字不差”给出的共享清单常量实际包含 16 列，
# 此处严格按卡片原文保留，不擅自增删列。
MANIFEST_COLUMNS = [
    "image_id", "rel_path", "image_path", "source", "source_label_origin",
    "orig_split", "group_id", "sha256", "phash", "split", "label_file",
    "n_boxes", "review_status", "verified_empty", "confirmed_by", "updated_at",
]
TRUSTED_LABEL_ORIGINS = {
    "public_gt", "huawei_gt_mapped", "human_manual", "model_prelabel_human_reviewed",
}
VALID_REVIEW_STATUS = {"pending", "confirmed", "rejected"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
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

_PRELABEL_PENDING = "model_prelabel_pending"
_HUMAN_REVIEWED = "model_prelabel_human_reviewed"
_MANAGED_OUTPUT_ITEMS = (
    "images",
    "labels",
    "review_manifest.csv",
    "prelabel_report.json",
    "classes.txt",
)
_BASE_WARNING = (
    "全部为模型预标注 pending，未经 LabelImg 人工修框并 import-review --mark-confirmed "
    "不得进入训练集"
)
_OUT_OF_RANGE_WARNING = (
    "检测到超出 0..3 的预测类别已丢弃，请确认权重为本项目四类预标注模型"
)
_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def imread_unicode(path):
    """延迟导入 ``src.detector.imread_unicode`` 读取图片（支持中文路径）。

    延迟导入可避免仅导入本模块时就加载 ``src.detector`` 顶层的
    ``ultralytics`` / ``torch``。
    """
    from src.detector import imread_unicode as _imread

    return _imread(str(path))


def sha256_file(path) -> str:
    """分块读取文件字节并返回 SHA-256 小写十六进制字符串。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_phash(image_path) -> str:
    """计算 64 位感知哈希（与数据模块完全相同的口径）。"""
    img = imread_unicode(image_path)
    if img is None:
        raise ValueError(f"无法读取图像计算 pHash: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    arr = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(np.float32(arr))
    block = d[:8, :8].flatten()
    med = float(np.median(block[1:]))
    val = 0
    for i in range(64):
        if float(block[i]) > med:
            val |= 1 << i
    return f"{val:016x}"


def _atomic_write_text(path, text: str, encoding: str = "utf-8") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
        except OSError:
            pass
        raise


def _write_json_atomic(path, data) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2)
    _atomic_write_text(path, text, encoding="utf-8")


def _write_text_simple(path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _write_manifest_csv_atomic(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                out = {
                    col: ("" if row.get(col) is None else str(row.get(col, "")))
                    for col in MANIFEST_COLUMNS
                }
                writer.writerow(out)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
        except OSError:
            pass
        raise


def _read_manifest_rows(path):
    """读取共享 Manifest（utf-8-sig），校验必要列并返回 (rows, fieldnames)。"""
    manifest_path = Path(path)
    with open(manifest_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        missing = [c for c in MANIFEST_COLUMNS if c not in fieldnames]
        if missing:
            raise ValueError(
                f"清单缺少必要列 {missing}（文件：{manifest_path}）；"
                f"需要包含 {MANIFEST_COLUMNS} 全部列"
            )
        rows = []
        for raw in reader:
            row = {}
            for col in MANIFEST_COLUMNS:
                v = raw.get(col)
                row[col] = "" if v is None else v
            rows.append(row)
    return rows, fieldnames


# ---------------------------------------------------------------------------
# 预测器（默认真实实现延迟导入 ultralytics，便于 monkeypatch）
# ---------------------------------------------------------------------------
def predict_with_yolo(
    weights,
    image_paths,
    conf=0.25,
    iou=0.45,
    imgsz=640,
    device="cpu",
    workers=0,
):
    """使用真实 YOLO 权重批量预测，返回每图 ``[(cls, cx, cy, w, h), ...]``。

    cx/cy/w/h 为归一化中心点与宽高。外层列表长度严格等于 ``len(image_paths)``。
    """
    paths = [str(p) for p in image_paths]
    if not paths:
        return []
    from ultralytics import YOLO

    model = YOLO(str(weights))
    results = model.predict(
        paths,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
        workers=workers,
        stream=True,
        verbose=False,
    )
    out = []
    for r in results:
        boxes = getattr(r, "boxes", None)
        if boxes is None or len(boxes) == 0:
            out.append([])
            continue
        cls_raw = boxes.cls.detach().cpu().tolist()
        xywhn_raw = boxes.xywhn.detach().cpu().tolist()
        if not isinstance(cls_raw, list):
            cls_raw = [cls_raw]
        if not isinstance(xywhn_raw, list):
            xywhn_raw = [xywhn_raw]
        elif xywhn_raw and not isinstance(xywhn_raw[0], (list, tuple)):
            xywhn_raw = [xywhn_raw]
        per_image = []
        for c, box in zip(cls_raw, xywhn_raw):
            if not isinstance(box, (list, tuple)) or len(box) < 4:
                continue
            x, y, w, h = box[:4]
            per_image.append((int(c), float(x), float(y), float(w), float(h)))
        out.append(per_image)

    n = len(paths)
    if len(out) < n:
        out.extend([] for _ in range(n - len(out)))
    elif len(out) > n:
        out = out[:n]
    return out


# ---------------------------------------------------------------------------
# run_prelabel 内部辅助
# ---------------------------------------------------------------------------
def _validate_run_paths(images_dir, out_dir):
    images_path = Path(images_dir)
    out_path = Path(out_dir)
    final_out = out_path.resolve()
    images_resolved = images_path.resolve()
    repo_root = Path(__file__).resolve().parents[1]
    cwd = Path.cwd().resolve()

    if final_out.parent == final_out:
        raise ValueError(f"输出目录不得为文件系统根目录：{final_out}")
    if final_out == cwd:
        raise ValueError(f"输出目录不得等于当前工作目录：{final_out}")
    if final_out == repo_root:
        raise ValueError(f"输出目录不得等于仓库根目录：{final_out}")
    if final_out == images_resolved:
        raise ValueError("输出目录不得等于输入图片目录")
    if final_out in images_resolved.parents:
        raise ValueError("输出目录不得位于输入图片目录内部，避免污染输入")
    if images_resolved in final_out.parents:
        raise ValueError("输出目录不得是输入图片目录的祖先目录，避免覆盖时误删原图")
    return images_path, images_resolved, out_path, final_out


def _check_overwrite_guards(out_path: Path) -> None:
    """overwrite=True 时保护已确认标注与游离人工标签文件，绝不清理。"""
    manifest_path = out_path / "review_manifest.csv"
    labels_dir = out_path / "labels"

    stored_stems = None
    if manifest_path.is_file():
        try:
            with open(manifest_path, "r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
        except Exception as e:  # noqa: BLE001 无法确认安全时保守拒绝
            raise PermissionError(
                f"无法读取已有清单，拒绝覆盖：{manifest_path} ({e})"
            ) from e
        if any((r.get("review_status") or "").strip() == "confirmed" for r in rows):
            raise PermissionError("目标目录含已人工确认的标注，拒绝覆盖，请改用新目录")
        stored_stems = set()
        for r in rows:
            ip = (r.get("image_path") or "").strip()
            if ip:
                stored_stems.add(Path(ip).stem)

    if labels_dir.is_dir():
        for p in labels_dir.glob("*.txt"):
            if p.name.lower() == "classes.txt" or not p.is_file():
                continue
            if stored_stems is None:
                raise PermissionError(
                    f"清单不存在但标签目录含标签文件，拒绝覆盖：{p.name}"
                )
            if p.stem not in stored_stems:
                raise PermissionError(
                    f"标签目录存在未登记在清单中的标签文件，拒绝覆盖：{p.name}"
                )


def _sanitize_component(name: str) -> str:
    s = _INVALID_FILENAME_CHARS.sub("_", str(name))
    s = s.strip().replace(" ", "_")
    return s or "root"


def _allocate_unique_filename(
    source_path: Path, images_root: Path, used_stems: set
) -> str:
    """为平铺复制生成不冲突文件名，同时保证 label stem 也唯一。"""
    suffix = source_path.suffix.lower() or ".png"
    stem0 = source_path.stem
    if stem0 not in used_stems:
        used_stems.add(stem0)
        return stem0 + suffix

    try:
        is_root = source_path.parent.resolve() == images_root.resolve()
    except OSError:
        is_root = False
    parent_name = _sanitize_component(
        images_root.name if is_root else source_path.parent.name
    )
    base = f"{parent_name}__{stem0}"
    candidate = base
    n = 2
    while candidate in used_stems:
        candidate = f"{base}_{n}"
        n += 1
    used_stems.add(candidate)
    return candidate + suffix


def _infer_batch_group_id(rel_path: str, images_root, source_tag: str) -> str:
    """按校园拍摄批次目录推断硬分组键 ``<source_tag>/<batch_key>``。

    仅剥离目录尾部连续出现的泛化目录名（如 images/labels/train 等），
    保留批次目录及其中的子目录；若图片直接位于输入根目录下（或仅位于
    根下的泛化目录内），则尝试用输入根目录自身的非泛化目录名作为批次键；
    否则返回空字符串，交由下游按 pHash 微簇处理，避免把散图并成巨组。
    """
    rel_posix = PurePosixPath(str(rel_path).replace("\\", "/"))
    parts = list(rel_posix.parent.parts)
    while parts and parts[-1].lower() in GENERIC_GROUP_DIR_NAMES:
        parts.pop()
    if parts:
        batch_key = "/".join(parts)
        return f"{source_tag}/{batch_key}"

    root_name = Path(str(images_root)).name
    if root_name and root_name.lower() not in GENERIC_GROUP_DIR_NAMES:
        return f"{source_tag}/{root_name}"
    return ""


def _infer_orig_split(source_path, root_dir=None) -> str:
    """精确匹配相对输入根目录的父目录层级，推断原始 split（仅精确名）。

    传入 ``root_dir`` 时只检查 ``source_path`` 位于该根目录之下的父目录层级
    （从最近一层向外），绝不使用子串匹配，也不向根目录之上的系统临时祖先
    目录搜索；无法 ``relative_to`` 时回退只看最近一层父目录名。
    未传 ``root_dir`` 时只检查最近一层父目录名。
    """
    p = Path(source_path).resolve()

    def _map_dir_name(name: str):
        n = name.lower()
        if n == "train":
            return "train"
        if n in ("val", "valid", "validation"):
            return "val"
        if n == "test":
            return "test"
        return None

    if root_dir is not None:
        try:
            root = Path(root_dir).resolve()
            rel = p.relative_to(root)
        except (ValueError, OSError):
            parent_names = [p.parent.name]
        else:
            # rel.parent.parts 从内到外为 ('a','train') 形式，需反向遍历
            parent_names = list(reversed(rel.parent.parts))
    else:
        parent_names = [p.parent.name]

    for name in parent_names:
        mapped = _map_dir_name(name)
        if mapped is not None:
            return mapped
    return "unknown"


def _normalize_prediction_lists(raw, n: int):
    if raw is None:
        preds = []
    else:
        preds = list(raw)
    if len(preds) < n:
        preds.extend([] for _ in range(n - len(preds)))
    elif len(preds) > n:
        preds = preds[:n]
    normalized = []
    for item in preds:
        if item is None:
            normalized.append([])
        else:
            try:
                normalized.append(list(item))
            except TypeError:
                normalized.append([])
    return normalized


def _clean_pred_box(raw):
    """清洗单个预测框，返回 ((cls, cx, cy, w, h) | None, drop_reason | None)。"""
    try:
        if isinstance(raw, (str, bytes)) or not hasattr(raw, "__len__"):
            return None, "invalid"
        if len(raw) != 5:
            return None, "invalid"
        cls_raw, cx_raw, cy_raw, w_raw, h_raw = raw
        cls_f = float(cls_raw)
        cx = float(cx_raw)
        cy = float(cy_raw)
        w = float(w_raw)
        h = float(h_raw)
    except Exception:  # noqa: BLE001 非法预测项统一丢弃
        return None, "invalid"

    if not all(math.isfinite(v) for v in (cls_f, cx, cy, w, h)):
        return None, "invalid"
    if not cls_f.is_integer():
        return None, "invalid"
    cls = int(cls_f)
    if cls < 0 or cls > 3:
        return None, "out_of_range"
    if w < 0 or h <= 0:
        return None, "invalid"

    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    x1 = max(0.0, x1)
    y1 = max(0.0, y1)
    x2 = min(1.0, x2)
    y2 = min(1.0, y2)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None, "invalid"
    nw = x2 - x1
    nh = y2 - y1
    if nw < 1e-4 or nh < 1e-4:
        return None, "invalid"
    ncx = (x1 + x2) / 2.0
    ncy = (y1 + y2) / 2.0
    return (cls, ncx, ncy, nw, nh), None


def _remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def _install_staged_outputs(staging: Path, final_out: Path) -> None:
    """将 staging 中的受管产物替换到正式目录；失败时尽量回滚受管项。"""
    final_out.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(
        tempfile.mkdtemp(prefix=".prelabel_backup_", dir=str(final_out.parent))
    )
    backed_up: list[str] = []
    installed: list[str] = []
    try:
        for name in _MANAGED_OUTPUT_ITEMS:
            dst = final_out / name
            if dst.exists() or dst.is_symlink():
                shutil.move(str(dst), str(backup_dir / name))
                backed_up.append(name)
        for name in _MANAGED_OUTPUT_ITEMS:
            src = staging / name
            if src.exists():
                shutil.move(str(src), str(final_out / name))
                installed.append(name)
    except BaseException:
        for name in installed:
            try:
                _remove_path(final_out / name)
            except OSError:
                pass
        for name in backed_up:
            try:
                b = backup_dir / name
                dst = final_out / name
                if b.exists() and not dst.exists():
                    shutil.move(str(b), str(dst))
            except OSError:
                pass
        raise
    finally:
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# run_prelabel
# ---------------------------------------------------------------------------
def run_prelabel(
    images_dir,
    out_dir,
    weights="weights/prelabel.pt",
    conf=0.25,
    iou=0.45,
    imgsz=640,
    device="cpu",
    workers=0,
    overwrite=False,
    source_tag="campus",
    recursive=True,
    predictor=None,
) -> dict:
    """扫描图片、复制并生成模型预标注（全部 pending）与报告。"""
    images_path, images_resolved, out_path, final_out = _validate_run_paths(
        images_dir, out_dir
    )

    if not images_path.exists() or not images_path.is_dir():
        raise FileNotFoundError(f"输入图片目录不存在或不是目录：{images_path}")
    if not (isinstance(conf, (int, float)) and 0 < conf < 1):
        raise ValueError(f"conf 必须在 (0, 1) 内，实际：{conf!r}")
    if not (isinstance(iou, (int, float)) and 0 < iou < 1):
        raise ValueError(f"iou 必须在 (0, 1) 内，实际：{iou!r}")

    weights_str = str(weights)
    if predictor is None and not Path(weights).is_file():
        raise FileNotFoundError(
            f"权重文件不存在：{weights}。默认 weights/prelabel.pt 需先用公开四类 GT "
            "短训生成，不得拿 COCO 预训练 yolov8n.pt 冒充四类预标注模型"
        )

    if out_path.exists():
        if not out_path.is_dir():
            raise FileExistsError(f"输出路径已存在且不是目录：{out_path}")
        if any(out_path.iterdir()):
            if not overwrite:
                raise FileExistsError(
                    f"输出目录非空：{out_path}，如需覆盖请传 overwrite=True"
                )
            _check_overwrite_guards(out_path)

    # 收集待扫描图片
    if recursive:
        raw_paths = [p for p in images_path.rglob("*") if p.is_file()]
    else:
        raw_paths = [p for p in images_path.iterdir() if p.is_file()]
    candidates = [
        p for p in raw_paths if p.suffix.lower() in IMAGE_SUFFIXES
    ]
    candidates.sort(key=lambda p: p.relative_to(images_path).as_posix())

    corrupt_images: list[str] = []
    duplicate_skipped: list[str] = []
    seen_sha: set[str] = set()

    final_out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=".prelabel_staging_", dir=str(final_out.parent))
    )
    try:
        (staging / "images").mkdir(parents=True, exist_ok=True)
        (staging / "labels").mkdir(parents=True, exist_ok=True)

        used_stems: set[str] = set()
        records: list[dict] = []

        for p in candidates:
            if imread_unicode(p) is None:
                corrupt_images.append(str(p.resolve()))
                continue
            sha = sha256_file(p)
            if sha in seen_sha:
                duplicate_skipped.append(str(p.resolve()))
                continue
            seen_sha.add(sha)

            rel_path = p.relative_to(images_path).as_posix()
            fname = _allocate_unique_filename(p, images_path, used_stems)
            staged_img = staging / "images" / fname
            shutil.copy2(p, staged_img)
            stem = Path(fname).stem
            records.append(
                {
                    "source_path": p,
                    "rel_path": rel_path,
                    "sha256": sha,
                    "fname": fname,
                    "stem": stem,
                    "staged_img": staged_img,
                    "phash": compute_phash(staged_img),
                }
            )

        copied_paths = [str(r["staged_img"]) for r in records]
        if records:
            if predictor is None:
                # 必须调用模块全局名 predict_with_yolo，确保 monkeypatch 生效
                preds_raw = predict_with_yolo(
                    weights_str, copied_paths, conf, iou, imgsz, device, workers
                )
            else:
                preds_raw = predictor(
                    weights_str, copied_paths, conf, iou, imgsz, device, workers
                )
        else:
            preds_raw = []
        preds = _normalize_prediction_lists(preds_raw, len(records))

        boxes_by_class = {str(i): 0 for i in range(4)}
        total_pred_boxes = 0
        dropped_out_of_range = 0
        dropped_invalid = 0
        manifest_rows: list[dict] = []

        for rec, raw_boxes in zip(records, preds):
            clean_boxes = []
            for raw_box in raw_boxes:
                box, reason = _clean_pred_box(raw_box)
                if box is None:
                    if reason == "out_of_range":
                        dropped_out_of_range += 1
                    else:
                        dropped_invalid += 1
                    continue
                clean_boxes.append(box)

            label_lines = [
                f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
                for cls, cx, cy, w, h in clean_boxes
            ]
            for cls, _cx, _cy, _w, _h in clean_boxes:
                boxes_by_class[str(cls)] += 1
                total_pred_boxes += 1

            # 即使 0 框也创建空标签文件，方便 LabelImg 打开后在其基础上画框
            staged_label = staging / "labels" / f"{rec['stem']}.txt"
            _write_text_simple(
                staged_label,
                ("\n".join(label_lines) + "\n") if label_lines else "",
            )

            image_path_final = str(
                (final_out / "images" / rec["fname"]).resolve()
            )
            label_file_final = str(
                (final_out / "labels" / f"{rec['stem']}.txt").resolve()
            )
            manifest_rows.append(
                {
                    "image_id": rec["sha256"],
                    "rel_path": rec["rel_path"],
                    "image_path": image_path_final,
                    "source": str(source_tag),
                    "source_label_origin": _PRELABEL_PENDING,
                    "orig_split": _infer_orig_split(
                        rec["source_path"], root_dir=images_path
                    ),
                    "group_id": _infer_batch_group_id(
                        rec["rel_path"], images_path, source_tag
                    ),
                    "sha256": rec["sha256"],
                    "phash": rec["phash"],
                    "split": "",
                    "label_file": label_file_final,
                    "n_boxes": str(len(clean_boxes)),
                    "review_status": "pending",
                    # 关键红线：即使模型预测 0 框也必须为 '0'！
                    # 模型没检出目标绝不等于人工确认无目标背景图。
                    "verified_empty": "0",
                    "confirmed_by": "",
                    "updated_at": _now_iso(),
                }
            )

        classes_text = "\n".join(CLASS_NAMES_EN) + "\n"
        _write_text_simple(staging / "classes.txt", classes_text)
        _write_text_simple(staging / "labels" / "classes.txt", classes_text)

        warnings = [_BASE_WARNING]
        if dropped_out_of_range > 0:
            warnings.append(_OUT_OF_RANGE_WARNING)

        if Path(weights).is_file():
            try:
                weights_sha = sha256_file(weights)
            except OSError:
                weights_sha = None
        else:
            weights_sha = None

        report = {
            "weights": weights_str,
            "weights_sha256": weights_sha,
            "conf": conf,
            "iou": iou,
            "imgsz": imgsz,
            "device": device,
            "workers": workers,
            "source_tag": source_tag,
            "input_images_scanned": len(candidates),
            "corrupt_images": corrupt_images,
            "corrupt_images_count": len(corrupt_images),
            "duplicate_sha256_skipped": duplicate_skipped,
            "output_images_count": len(records),
            "total_pred_boxes": total_pred_boxes,
            "pred_boxes_by_class": boxes_by_class,
            "dropped_out_of_range_cls": dropped_out_of_range,
            "dropped_invalid_pred_boxes": dropped_invalid,
            "all_review_status": "pending",
            "warnings": warnings,
        }

        _write_manifest_csv_atomic(staging / "review_manifest.csv", manifest_rows)
        _write_json_atomic(staging / "prelabel_report.json", report)

        _install_staged_outputs(staging, final_out)
        return report
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


# ---------------------------------------------------------------------------
# import_review
# ---------------------------------------------------------------------------
def _validate_classes_files(review_path: Path, labels_dir: Path) -> None:
    candidates = []
    for cp in (labels_dir / "classes.txt", review_path / "classes.txt"):
        if cp.is_file():
            candidates.append(cp)
    for cp in candidates:
        try:
            raw = cp.read_text(encoding="utf-8-sig")
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"无法读取类别文件 {cp}: {e}") from e
        cls_lines = []
        for line in raw.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            cls_lines.append(s)
        if cls_lines and cls_lines != list(CLASS_NAMES_EN):
            raise ValueError(
                f"类别文件 {cp} 内容与项目四类不一致：实际 {cls_lines}，"
                f"期望 {list(CLASS_NAMES_EN)}。请在 LabelImg 中使用项目生成的 "
                "classes.txt（4 类 recyclable/hazardous/kitchen/other），"
                "切勿按 COCO 80 类下标标注，防止整体类别错位。"
            )


def _parse_review_label_lines(label_path: Path) -> list[str]:
    try:
        text = label_path.read_text(encoding="utf-8-sig")
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"无法读取标签文件 {label_path}: {e}") from e

    normalized: list[str] = []
    seen: set[str] = set()
    tol = 1e-3
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        tokens = line.split()
        if len(tokens) != 5:
            raise ValueError(
                f"{label_path}:{lineno}: 标签行必须恰好 5 列 "
                f"(cls cx cy w h)，实际 {len(tokens)} 列：{raw!r}"
            )
        try:
            cls_f = float(tokens[0])
            cx = float(tokens[1])
            cy = float(tokens[2])
            w = float(tokens[3])
            h = float(tokens[4])
        except ValueError as e:
            raise ValueError(
                f"{label_path}:{lineno}: 数值解析失败：{raw!r}"
            ) from e
        if not all(math.isfinite(v) for v in (cls_f, cx, cy, w, h)):
            raise ValueError(f"{label_path}:{lineno}: 存在非有限数值：{raw!r}")
        if not cls_f.is_integer():
            raise ValueError(
                f"{label_path}:{lineno}: 类别编号必须为整数：{tokens[0]!r}"
            )
        cls = int(cls_f)
        if cls < 0 or cls > 3:
            raise ValueError(
                f"{label_path}:{lineno}: 类别编号 {cls} 超出范围 0..3，"
                "人工标签越界绝不静默丢弃，请修正 LabelImg 类别"
            )
        if w <= 0 or h <= 0:
            raise ValueError(
                f"{label_path}:{lineno}: 框宽高必须 > 0，实际 w={w}, h={h}"
            )
        if w > 1 + tol or h > 1 + tol:
            raise ValueError(
                f"{label_path}:{lineno}: 框宽高超出 [0,1] 容差，实际 w={w}, h={h}"
            )
        if not (-tol <= cx <= 1 + tol and -tol <= cy <= 1 + tol):
            raise ValueError(
                f"{label_path}:{lineno}: 中心点超出 [0,1] 容差，实际 cx={cx}, cy={cy}"
            )
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0
        if any(v < -tol or v > 1 + tol for v in (x1, y1, x2, y2)):
            raise ValueError(
                f"{label_path}:{lineno}: 边界框超出图像范围 "
                f"(x1={x1}, y1={y1}, x2={x2}, y2={y2})"
            )
        # 允许轻微浮点越界：裁剪到 [0,1] 并重算中心宽高
        x1 = min(1.0, max(0.0, x1))
        y1 = min(1.0, max(0.0, y1))
        x2 = min(1.0, max(0.0, x2))
        y2 = min(1.0, max(0.0, y2))
        nw = x2 - x1
        nh = y2 - y1
        if nw < 1e-4 or nh < 1e-4:
            raise ValueError(
                f"{label_path}:{lineno}: 裁剪后框宽高过小（w={nw}, h={nh}），"
                "存在退化极窄框需人工调整"
            )
        ncx = (x1 + x2) / 2.0
        ncy = (y1 + y2) / 2.0
        line_norm = f"{cls} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}"
        if line_norm in seen:
            continue
        seen.add(line_norm)
        normalized.append(line_norm)
    return normalized


def import_review(
    review_dir,
    manifest_path,
    out_manifest_path,
    mark_confirmed=False,
    confirmed_by="human_reviewer",
    labels_subdir="labels",
) -> dict:
    """回写 LabelImg 人工修框：校验、冻结快照、更新清单与报告。"""
    review_path = Path(review_dir)
    if not review_path.exists() or not review_path.is_dir():
        raise FileNotFoundError(f"人工修框目录不存在或不是目录：{review_path}")

    manifest_p = Path(manifest_path)
    rows, _fieldnames = _read_manifest_rows(manifest_p)

    labels_dir = review_path / labels_subdir
    _validate_classes_files(review_path, labels_dir)

    # 建立 stem 集合并校验唯一性
    stems: set[str] = set()
    for row in rows:
        stem = Path(row.get("image_path", "")).stem
        if stem in stems:
            raise ValueError(
                f"清单中 image_path 的 stem 不唯一（{stem!r}），"
                "无法与 LabelImg 的 <stem>.txt 一一对应"
            )
        stems.add(stem)

    # 先完整解析校验所有找到的标签文件（两阶段，异常时不产生任何写入）
    parsed_by_idx: dict[int, tuple[str, Path, list[str]]] = {}
    for idx, row in enumerate(rows):
        stem = Path(row.get("image_path", "")).stem
        label_path = None
        for cp in (labels_dir / f"{stem}.txt", review_path / f"{stem}.txt"):
            if cp.is_file():
                label_path = cp
                break
        if label_path is None:
            continue
        lines = _parse_review_label_lines(label_path)
        parsed_by_idx[idx] = (stem, label_path, lines)

    # 图片路径确认（全部行；缺失且无法在 review_dir/images 找回则抛错）
    for row in rows:
        orig_ip = row.get("image_path", "")
        p = Path(orig_ip)
        if not p.is_file():
            stem = p.stem
            fallback = review_path / "images" / p.name
            if fallback.is_file():
                row["image_path"] = str(fallback.resolve())
            else:
                raise FileNotFoundError(
                    f"清单中的图片不存在：{orig_ip}（stem={stem}），"
                    "拒绝生成指向幽灵图的清单"
                )

    snapshot_dir = Path(out_manifest_path).resolve().parent / "reviewed_labels"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    for idx, row in enumerate(rows):
        if idx not in parsed_by_idx:
            # 未找到修框标签文件：全部字段原样保留（含 review_status），
            # 绝不因漏 txt 自动变成 confirmed 或 rejected。
            continue
        stem, _label_path, lines = parsed_by_idx[idx]
        snapshot_file = snapshot_dir / f"{stem}.txt"
        content = "".join(line + "\n" for line in lines)
        _atomic_write_text(snapshot_file, content, encoding="utf-8")

        row["label_file"] = str(snapshot_file.resolve())
        row["n_boxes"] = str(len(lines))
        if mark_confirmed:
            row["verified_empty"] = "1" if len(lines) == 0 else "0"
            row["review_status"] = "confirmed"
            row["source_label_origin"] = _HUMAN_REVIEWED
            row["confirmed_by"] = str(confirmed_by)
        # mark_confirmed=False 时保持原有 review_status / source_label_origin /
        # confirmed_by / verified_empty 不变（增量修框导入语义）：
        # 纵深防御——绝不把 verified_empty 从 '0' 升级为 '1'。
        row["updated_at"] = _now_iso()

    unmatched: list[str] = []
    if labels_dir.is_dir():
        for p in labels_dir.glob("*.txt"):
            if p.name.lower() == "classes.txt" or not p.is_file():
                continue
            if p.stem not in stems:
                try:
                    rel = p.relative_to(review_path).as_posix()
                except ValueError:
                    rel = p.as_posix()
                unmatched.append(rel)
    unmatched = sorted(set(unmatched))

    total_rows = len(rows)
    report = {
        "mark_confirmed": bool(mark_confirmed),
        "confirmed_by": str(confirmed_by),
        "total_rows": total_rows,
        "imported_label_files": len(parsed_by_idx),
        "confirmed_rows": sum(
            1 for r in rows if r.get("review_status") == "confirmed"
        ),
        "pending_rows": sum(
            1 for r in rows if r.get("review_status") == "pending"
        ),
        "rejected_rows": sum(
            1 for r in rows if r.get("review_status") == "rejected"
        ),
        "verified_empty_rows": sum(
            1 for r in rows if r.get("verified_empty") == "1"
        ),
        "missing_reviewed_label": total_rows - len(parsed_by_idx),
        "unmatched_label_files": unmatched,
    }

    _write_manifest_csv_atomic(out_manifest_path, rows)
    report_path = Path(out_manifest_path).with_suffix(".import_report.json")
    _write_json_atomic(report_path, report)
    return report


# ---------------------------------------------------------------------------
# eligible_for_export 门禁
# ---------------------------------------------------------------------------
def _is_valid_export_label_file(path: Path) -> bool:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except Exception:  # noqa: BLE001
        return False
    tol = 1e-4
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        tokens = line.split()
        if len(tokens) != 5:
            return False
        try:
            cls_f = float(tokens[0])
            cx = float(tokens[1])
            cy = float(tokens[2])
            w = float(tokens[3])
            h = float(tokens[4])
        except (TypeError, ValueError):
            return False
        if not all(math.isfinite(v) for v in (cls_f, cx, cy, w, h)):
            return False
        if not cls_f.is_integer():
            return False
        cls = int(cls_f)
        if cls < 0 or cls > 3:
            return False
        if not (-tol <= cx <= 1 + tol and -tol <= cy <= 1 + tol):
            return False
        if not (0 < w <= 1 + tol and 0 < h <= 1 + tol):
            return False
    return True


def eligible_for_export(rows):
    """纯逻辑门禁：返回可导出训练的行与统计，不抛异常。"""
    stats = {
        "total": 0,
        "eligible": 0,
        "rejected_not_confirmed": 0,
        "rejected_label_origin": 0,
        "rejected_huawei_non_train": 0,
        "rejected_missing_label": 0,
        "rejected_invalid_label": 0,
    }
    eligible_rows: list[dict] = []
    try:
        iterable = list(rows)
    except TypeError:
        iterable = []

    for row in iterable:
        stats["total"] += 1
        if not isinstance(row, dict):
            stats["rejected_not_confirmed"] += 1
            continue
        if (row.get("review_status") or "").strip() != "confirmed":
            stats["rejected_not_confirmed"] += 1
            continue
        origin = (row.get("source_label_origin") or "").strip()
        if origin not in TRUSTED_LABEL_ORIGINS:
            stats["rejected_label_origin"] += 1
            continue
        split = (row.get("split") or "").strip()
        if origin == "huawei_gt_mapped" and split in ("val", "test"):
            stats["rejected_huawei_non_train"] += 1
            continue
        label_file = row.get("label_file")
        if not label_file:
            stats["rejected_missing_label"] += 1
            continue
        try:
            label_path = Path(str(label_file))
            is_file = label_path.is_file()
        except Exception:  # noqa: BLE001
            is_file = False
        if not is_file:
            stats["rejected_missing_label"] += 1
            continue
        if not _is_valid_export_label_file(label_path):
            stats["rejected_invalid_label"] += 1
            continue
        stats["eligible"] += 1
        eligible_rows.append(row)

    return eligible_rows, stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.prelabel",
        description="阶段 1 预标注生成、LabelImg 修框回写与人工确认门禁",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="生成模型预标注与 pending 清单")
    p_run.add_argument("--images-dir", required=True)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--weights", default="weights/prelabel.pt")
    p_run.add_argument("--conf", type=float, default=0.25)
    p_run.add_argument("--iou", type=float, default=0.45)
    p_run.add_argument("--imgsz", type=int, default=640)
    p_run.add_argument("--device", default="cpu")
    p_run.add_argument("--workers", type=int, default=0)
    p_run.add_argument("--overwrite", action="store_true")
    p_run.add_argument("--source-tag", default="campus")
    p_run.add_argument("--no-recursive", action="store_true")

    p_imp = sub.add_parser(
        "import-review", help="导入 LabelImg 人工修框并冻结标签快照"
    )
    p_imp.add_argument("--review-dir", required=True)
    p_imp.add_argument("--manifest", required=True)
    p_imp.add_argument("--out-manifest", required=True)
    p_imp.add_argument("--mark-confirmed", action="store_true")
    p_imp.add_argument("--confirmed-by", default="human_reviewer")
    p_imp.add_argument("--labels-subdir", default="labels")

    p_gate = sub.add_parser("check-gate", help="检查导出训练集前的确认门禁")
    p_gate.add_argument("--manifest", required=True)
    p_gate.add_argument("--out-report", default=None)
    return parser


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        report = run_prelabel(
            images_dir=args.images_dir,
            out_dir=args.out,
            weights=args.weights,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            workers=args.workers,
            overwrite=args.overwrite,
            source_tag=args.source_tag,
            recursive=not args.no_recursive,
        )
        print(f"PRELABEL_OUT={Path(args.out).resolve()}")
        print(json.dumps(report, ensure_ascii=False))
        return 0

    if args.command == "import-review":
        report = import_review(
            review_dir=args.review_dir,
            manifest_path=args.manifest,
            out_manifest_path=args.out_manifest,
            mark_confirmed=args.mark_confirmed,
            confirmed_by=args.confirmed_by,
            labels_subdir=args.labels_subdir,
        )
        print(json.dumps(report, ensure_ascii=False))
        return 0

    if args.command == "check-gate":
        rows, _fieldnames = _read_manifest_rows(args.manifest)
        _eligible_rows, stats = eligible_for_export(rows)
        report = dict(stats)
        print(json.dumps(report, ensure_ascii=False))
        if args.out_report:
            _write_json_atomic(Path(args.out_report), report)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
