"""校园批次图片处理流水线的公共轻量模块。

本模块只依赖 Python 标准库，顶层不导入 torch / cv2 / PIL 等重库，
供各流水线脚本（导入、预标注、复核、导出等）共享常量与基础工具。
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import os
import re
import sys
from pathlib import Path

__all__ = [
    "REPO_ROOT",
    "VENV_SP",
    "DEPS_DIR",
    "PRELABEL_WEIGHTS",
    "PRELABEL_SHA256",
    "CLASSES",
    "CLASSES_TEXT",
    "CONFIRMED_BY_DEFAULT",
    "CONF_DEFAULT",
    "NON_SANDBOX_PYTHON",
    "IMAGE_EXTS",
    "HEIC_EXTS",
    "STATE_FILENAME",
    "setup_runtime",
    "resolve_roots",
    "validate_batch_name",
    "write_classes_txt",
    "check_classes_txt",
    "find_xml_files",
    "sha256_file",
    "assert_weights_locked",
    "read_manifest_rows",
    "write_manifest_rows",
]

# .collab/campus_pipeline/campus_common.py -> parents[2] 即仓库根目录
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
VENV_SP: Path = REPO_ROOT / ".venv" / "Lib" / "site-packages"
DEPS_DIR: Path = REPO_ROOT / ".cache" / "campus_tools_pydeps"
PRELABEL_WEIGHTS: Path = REPO_ROOT / "weights" / "prelabel.pt"
PRELABEL_SHA256: str = "5fb23a00c61af8e70ad2a4d526ead01f8852090e41e6abc5b00c1670b184f146"
CLASSES: list[str] = ["recyclable", "hazardous", "kitchen", "other"]
CLASSES_TEXT: str = "recyclable\nhazardous\nkitchen\nother\n"
CONFIRMED_BY_DEFAULT: str = "杨佳文"
CONF_DEFAULT: float = 0.10
NON_SANDBOX_PYTHON: Path = Path(
    r"C:\Users\须尽欢\AppData\Local\Temp\gs_venv_launcher\Scripts\python.exe"
)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
HEIC_EXTS = {".heic", ".heif"}
STATE_FILENAME = "state.json"

_BATCH_EXAMPLES = (
    "20261229_一食堂_午餐桌面 或 20270112_一食堂_午餐桌面_补拍2"
)
_BATCH_DATE_RE = re.compile(r"^\d{8}$")
_DLL_DIR_HANDLES: list[object] = []


def setup_runtime(include_labelimg: bool = False) -> Path:
    """初始化脚本运行环境并返回仓库根目录。

    清理可能干扰依赖解析的 Python 环境变量，禁止生成字节码，调整
    ``sys.path`` 顺序，预建 Ultralytics 配置目录；仅在需要
    ``include_labelimg=True`` 时把 LabelImg 依赖目录追加到 ``sys.path``
    末尾并注册其 DLL 搜索目录。
    """
    for name in ("PYTHONPATH", "PYTHONPYCACHEPREFIX", "PYTHONUSERBASE"):
        os.environ.pop(name, None)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True

    repo_root_str = str(REPO_ROOT)
    if repo_root_str in sys.path:
        sys.path.remove(repo_root_str)
    sys.path.insert(0, repo_root_str)

    venv_sp_str = str(VENV_SP)
    if venv_sp_str not in sys.path:
        sys.path.append(venv_sp_str)

    yolo_cfg_dir = REPO_ROOT / ".cache" / "ultralytics_cfg"
    yolo_cfg_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(yolo_cfg_dir)

    if include_labelimg:
        if not DEPS_DIR.is_dir():
            raise FileNotFoundError(
                f"LabelImg 依赖目录未安装：{DEPS_DIR}。"
                "请先按项目说明准备 .cache/campus_tools_pydeps 依赖目录。"
            )
        deps_dir_str = str(DEPS_DIR)
        # 必须追加到末尾，避免遮蔽 .venv 中的 PyQt5 / PIL / cv2 等包
        if deps_dir_str not in sys.path:
            sys.path.append(deps_dir_str)
        try:
            handle = os.add_dll_directory(deps_dir_str)
        except OSError as exc:
            raise RuntimeError(
                f"无法将 LabelImg 依赖目录加入 DLL 搜索路径：{DEPS_DIR}（{exc}）"
            ) from exc
        if handle is not None:
            # 保留句柄，避免其被垃圾回收后提前移除 DLL 搜索目录
            _DLL_DIR_HANDLES.append(handle)

    os.chdir(str(REPO_ROOT))
    return REPO_ROOT


def resolve_roots(sandbox_root=None) -> dict:
    """解析校园批次流水线使用的数据根目录，返回 6 个 Path 键。"""
    if sandbox_root is None:
        base = REPO_ROOT / "datasets"
    else:
        sbase = Path(sandbox_root).resolve()
        base = sbase / "datasets"
    return {
        "base": base,
        "inbox": base / "campus_inbox",
        "raw": base / "campus_raw",
        "prelabel": base / "campus_prelabel",
        "review": base / "campus_review",
        "manifests": base / "manifests" / "campus_batches",
    }


def _raise_invalid_batch(reason: str) -> None:
    raise ValueError(
        f"批次名不合法：{reason}。"
        f"格式应为“日期8位_地点_餐次/场景[_可选后缀]”，例如：{_BATCH_EXAMPLES}。"
    )


def validate_batch_name(batch: str) -> str:
    """校验批次名格式，合规时原样返回，不合规时抛出中文 ValueError。"""
    if not isinstance(batch, str) or not batch:
        _raise_invalid_batch("必须是非空字符串")
    if batch != batch.strip():
        _raise_invalid_batch("首尾不能包含空格或空白字符")
    if any(ch in batch for ch in ("/", "\\", ":", "\x00")):
        _raise_invalid_batch("不能包含路径分隔符、冒号或空字节")
    if batch.startswith("_") or batch.endswith("_"):
        _raise_invalid_batch("不能以下划线开头或结尾")
    if batch.startswith("."):
        _raise_invalid_batch("不能以点号开头")

    parts = batch.split("_")
    if len(parts) < 3:
        _raise_invalid_batch("按下划线切分后至少需要 3 段（日期_地点_场景）")
    date_part = parts[0]
    if not _BATCH_DATE_RE.fullmatch(date_part):
        _raise_invalid_batch("第 1 段必须是 8 位日期（YYYYMMDD）")
    try:
        datetime.datetime.strptime(date_part, "%Y%m%d")
    except ValueError as exc:
        _raise_invalid_batch(f"第 1 段不是真实有效日期（{date_part}）")
    for idx, part in enumerate(parts[1:], start=2):
        if not part.strip():
            _raise_invalid_batch(f"第 {idx} 段不能为空或全空白")
    return batch


def write_classes_txt(review_dir) -> None:
    """在 review_dir 及 review_dir/labels 下写入固定 4 类 classes.txt。"""
    review_root = Path(review_dir)
    labels_dir = review_root / "labels"
    review_root.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    for target in (review_root / "classes.txt", labels_dir / "classes.txt"):
        with target.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(CLASSES_TEXT)


def check_classes_txt(review_dir) -> None:
    """校验 review_dir 与 review_dir/labels 下的 classes.txt 均为固定 4 类。"""
    review_root = Path(review_dir)
    for target in (review_root / "classes.txt", review_root / "labels" / "classes.txt"):
        if not target.is_file():
            raise FileNotFoundError(
                f"缺少类别清单文件：{target}。请先运行 write_classes_txt 生成固定 4 类清单。"
            )
        text = target.read_text(encoding="utf-8-sig")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if lines != CLASSES:
            raise ValueError(
                f"类别清单内容不符合要求：{target}。"
                f"期望 {CLASSES}，实际 {lines}。"
                "必须是非空且顺序精确的 4 类 recyclable/hazardous/kitchen/other。"
            )


def find_xml_files(review_dir) -> list[str]:
    """收集 review_dir 顶层及 labels 顶层的 XML 文件，返回相对 POSIX 路径排序列表。"""
    review_root = Path(review_dir)
    found: list[str] = []
    for folder in (review_root, review_root / "labels"):
        if not folder.is_dir():
            continue
        for entry in folder.iterdir():
            if entry.is_file() and entry.suffix.lower() == ".xml":
                found.append(entry.relative_to(review_root).as_posix())
    return sorted(found)


def sha256_file(path) -> str:
    """以 1MB 分块流式计算文件 SHA-256 十六进制小写字符串。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_weights_locked(weights_path=None) -> str:
    """校验预标注权重存在且 SHA-256 与锁定值完全一致，返回该 SHA-256。"""
    target = PRELABEL_WEIGHTS if weights_path is None else Path(weights_path)
    if not target.is_file():
        raise FileNotFoundError(
            f"方案 A 预训练权重缺失：{target}。请准备锁定的预标注权重后再继续。"
        )
    actual = sha256_file(target)
    if actual != PRELABEL_SHA256:
        raise ValueError(
            f"预标注权重 SHA-256 不匹配：{target}。"
            f"实际 sha256={actual}，期望锁定 sha256={PRELABEL_SHA256}。"
            "禁止擅自更换方案 A 预训练权重。"
        )
    return actual


def read_manifest_rows(csv_path) -> list[dict]:
    """读取 UTF-8-SIG CSV 清单为字典列表；文件不存在时抛出 FileNotFoundError。"""
    target = Path(csv_path)
    if not target.is_file():
        raise FileNotFoundError(f"清单文件不存在：{target}")
    with target.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        return [dict(row) for row in reader]


def write_manifest_rows(csv_path, rows, fieldnames=None) -> None:
    """写入 CSV 清单；使用 utf-8 与 newline=''，多余键按 extrasaction='ignore' 忽略。"""
    target = Path(csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        if fieldnames is None:
            raise ValueError(
                f"写入清单失败：{target}。rows 为空时必须提供 fieldnames 才能写出表头。"
            )
        columns = list(fieldnames)
    elif fieldnames is None:
        columns = list(rows[0].keys())
    else:
        columns = list(fieldnames)

    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=columns, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)
