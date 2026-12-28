"""公开四类数据的预标注模型训练脚本（WO3a）。

用法：
    python -m src.train_prelabel prepare --manifest ...
    python -m src.train_prelabel train --manifest ...
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import time
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, NoReturn

import yaml

_REPO_ROOT_GUESS = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT_GUESS) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_GUESS))

from src.category_map import CLASS_NAMES_EN  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_NAMES = list(CLASS_NAMES_EN)
VALID_SPLITS = ("train", "val", "test")

# 单测可 monkeypatch 此符号；训练与验证统一经 _get_yolo() 获取 YOLO 类。
YOLO: Any = None

_REQUIRED_COLUMNS = (
    "image_path",
    "label_file",
    "source_label_origin",
    "review_status",
    "split",
    "sha256",
    "group_id",
    "source",
)


def _get_yolo() -> Any:
    """返回 YOLO 类：优先使用模块级符号，便于单测替换。"""
    if YOLO is not None:
        return YOLO
    from ultralytics import YOLO as _Y

    return _Y


def _resolve_path(p: str | Path, base: str | Path | None = None) -> Path:
    """展开用户目录，相对路径拼接到 base（默认仓库根）后 resolve。"""
    path = Path(p).expanduser()
    if not path.is_absolute():
        base_path = Path(base).expanduser() if base is not None else REPO_ROOT
        path = base_path / path
    return path.resolve()


def _sha256_file(path: str | Path) -> str:
    """分块计算文件 sha256 十六进制摘要。"""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _names_as_list(names: Any) -> list[str]:
    """把 dict/list/tuple 形态的类别名统一成 list[str]。"""
    if isinstance(names, dict):
        def _key(k: Any) -> int:
            try:
                return int(k)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"names 键无法转换为 int: {k!r}") from exc

        return [str(names[k]) for k in sorted(names, key=_key)]
    if isinstance(names, (list, tuple)):
        return [str(v) for v in names]
    raise ValueError(f"names 类型不受支持: {type(names).__name__}")


def _resolve_manifest_file(raw: str, cleaned_root: Path) -> Path:
    """解析 manifest 中的相对路径：依次尝试仓库根、cleaned_root。"""
    s = (raw or "").strip()
    if not s:
        raise ValueError("路径为空")
    p = Path(s).expanduser()
    if p.is_absolute():
        return p.resolve()
    for base in (REPO_ROOT, cleaned_root):
        cand = (base / p).resolve()
        if cand.exists():
            return cand
    return (REPO_ROOT / p).resolve()


def _parse_label_file(label_path: Path) -> int:
    """解析 YOLO 标签文件，返回框数量；格式非法抛 ValueError。"""
    text = label_path.read_text(encoding="utf-8-sig")
    eps = 1e-3
    n_boxes = 0
    for line_no, line in enumerate(text.splitlines(), start=1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) != 5:
            raise ValueError(f"标签第 {line_no} 行应为 5 段，实际 {len(parts)} 段")
        try:
            cls_id = int(parts[0])
        except ValueError as exc:
            raise ValueError(f"标签第 {line_no} 行类别不是整数: {parts[0]!r}") from exc
        if not 0 <= cls_id <= 3:
            raise ValueError(f"标签第 {line_no} 行类别越界: {cls_id}")
        try:
            vals = [float(x) for x in parts[1:]]
        except ValueError as exc:
            raise ValueError(f"标签第 {line_no} 行坐标不是浮点数: {parts[1:]!r}") from exc
        for v in vals:
            if not (-eps <= v <= 1.0 + eps):
                raise ValueError(f"标签第 {line_no} 行坐标越界: {v}")
        x, y, w, h = vals
        if w <= 0 or h <= 0:
            raise ValueError(f"标签第 {line_no} 行宽高必须大于 0: w={w}, h={h}")
        n_boxes += 1
    return n_boxes


def _validate_row(
    row: dict[str, Any],
    line_no: int,
    cleaned_root: Path,
    allowed: tuple[str, ...],
    groups: dict[str, list[dict[str, Any]]],
) -> None:
    def fail(reason: str) -> NoReturn:
        raise ValueError(f"manifest 第 {line_no} 行: {reason}")

    origin_raw = str(row.get("source_label_origin") or "")
    review_raw = str(row.get("review_status") or "")
    split_raw = str(row.get("split") or "")
    source_raw = str(row.get("source") or "")
    img_raw = str(row.get("image_path") or "")
    lbl_raw = str(row.get("label_file") or "")

    origin = origin_raw.strip()
    review = review_raw.strip()
    split = split_raw.strip()
    source = source_raw.strip()

    if origin != "public_gt":
        fail(f"source_label_origin 必须为 public_gt，实际 {origin!r}")
    if review != "confirmed":
        fail(f"review_status 必须为 confirmed，实际 {review!r}")
    if not split:
        fail("split 为空，请先用 split_dataset 切分")
    if split not in VALID_SPLITS:
        fail(f"split 非法: {split!r}，只允许 {VALID_SPLITS}")
    if split not in allowed:
        fail(f"split 不在允许范围 {allowed}: {split!r}")

    lowered = {
        "source": source.lower(),
        "source_label_origin": origin.lower(),
        "image_path": img_raw.lower(),
        "label_file": lbl_raw.lower(),
    }
    for field, value in lowered.items():
        if "campus" in value:
            fail(f"{field} 含 campus，拒绝校园数据混入: {value!r}")
    if "huawei" in lowered["source"] or "huawei_gt_mapped" in lowered["source_label_origin"]:
        fail(f"拒绝华为数据混入: source={source!r}, source_label_origin={origin!r}")

    img_p = _resolve_manifest_file(img_raw, cleaned_root)
    lbl_p = _resolve_manifest_file(lbl_raw, cleaned_root)
    if not img_p.is_relative_to(cleaned_root):
        fail(f"image_path 逃逸出 cleaned_root: {img_p}")
    if not lbl_p.is_relative_to(cleaned_root):
        fail(f"label_file 逃逸出 cleaned_root: {lbl_p}")
    if not img_p.is_file():
        fail(f"图片文件不存在: {img_p}")
    if not lbl_p.is_file():
        fail(f"标签文件不存在: {lbl_p}")
    if img_p.stem != lbl_p.stem:
        fail(f"图片与标签 stem 不一致: {img_p.stem!r} vs {lbl_p.stem!r}")

    try:
        n_boxes = _parse_label_file(lbl_p)
    except ValueError as exc:
        fail(f"标签内容非法 {lbl_p}: {exc}")

    row["n_boxes_parsed"] = int(n_boxes)
    row["image_path"] = str(img_p)
    row["label_file"] = str(lbl_p)
    groups.setdefault(split, []).append(row)


def load_and_validate_manifest(
    manifest_path: str | Path,
    cleaned_root: str | Path,
    allowed_splits: tuple[str, ...] | list[str] = ("train", "val", "test"),
) -> dict[str, list[dict[str, Any]]]:
    """读取并严格校验 public4 标签清单，按 split 分组返回。"""
    manifest_p = _resolve_path(manifest_path)
    if not manifest_p.is_file():
        raise FileNotFoundError(f"manifest 不存在: {manifest_p}")
    cleaned_res = _resolve_path(cleaned_root)
    allowed = tuple(allowed_splits)
    groups: dict[str, list[dict[str, Any]]] = {}

    with open(manifest_p, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = set(reader.fieldnames or [])
        missing = [c for c in _REQUIRED_COLUMNS if c not in fieldnames]
        if missing:
            raise ValueError(f"manifest 表头缺少必需列: {missing}")
        for row in reader:
            _validate_row(row, reader.line_num, cleaned_res, allowed, groups)

    present = [s for s in groups if groups[s]]
    if len(present) >= 2:
        for left, right in combinations(present, 2):
            sha_l = {str(r.get("sha256") or "").strip() for r in groups[left]} - {""}
            sha_r = {str(r.get("sha256") or "").strip() for r in groups[right]} - {""}
            inter_sha = sha_l & sha_r
            if inter_sha:
                raise ValueError(
                    f"检测到 sha256 leakage/泄漏: {left} 与 {right} 交集 {sorted(inter_sha)[:5]}"
                )
            gid_l = {str(r.get("group_id") or "").strip() for r in groups[left]} - {""}
            gid_r = {str(r.get("group_id") or "").strip() for r in groups[right]} - {""}
            inter_gid = gid_l & gid_r
            if inter_gid:
                raise ValueError(
                    f"检测到 group_id leakage/泄漏: {left} 与 {right} 交集 {sorted(inter_gid)[:5]}"
                )

    if "train" in allowed and not groups.get("train"):
        raise ValueError("manifest 缺少 train split 样本")
    if "val" in allowed and not groups.get("val"):
        raise ValueError("manifest 缺少 val split 样本")
    return groups


def _link_or_skip(src: Path, dst: Path) -> None:
    """硬链接 src->dst；已存在同一文件则跳过，其他已存在文件拒绝覆盖。"""
    if dst.exists() or dst.is_symlink():
        try:
            same = os.path.samefile(str(src), str(dst))
        except OSError:
            same = False
        if same:
            return
        raise FileExistsError(f"目标已存在且不是同一文件，拒绝覆盖: {dst}")
    try:
        os.link(str(src), str(dst))
    except OSError as exc:
        raise OSError(
            "硬链接创建失败，请确认 out_dir 与源数据在同一 NTFS 盘: "
            f"{src} -> {dst} ({exc})"
        ) from exc


def build_hardlink_dataset(
    manifest_rows_by_split: dict[str, list[dict[str, Any]]],
    cleaned_root: str | Path,
    out_dir: str | Path,
    overwrite: bool = False,
) -> Path:
    """在 out_dir 下用硬链接构建 Ultralytics 数据集并写出 data.yaml。"""
    cleaned_res = _resolve_path(cleaned_root)
    out_res = _resolve_path(out_dir)
    if out_res == cleaned_res:
        raise ValueError(f"out_dir 不能等于 cleaned_root: {out_res}")
    if out_res == REPO_ROOT:
        raise ValueError(f"out_dir 不能等于仓库根目录: {out_res}")
    if out_res.is_relative_to(cleaned_res):
        raise ValueError(f"out_dir 不能位于 cleaned_root 内部: {out_res}")
    if out_res == Path(out_res.anchor):
        raise ValueError(f"out_dir 不能是文件系统根目录: {out_res}")

    splits = [s for s in VALID_SPLITS if manifest_rows_by_split.get(s)]
    if "train" not in splits or "val" not in splits:
        raise ValueError(f"构建预标注数据集必须同时包含 train 与 val，当前: {splits}")

    for s in splits:
        (out_res / "images" / s).mkdir(parents=True, exist_ok=True)
        (out_res / "labels" / s).mkdir(parents=True, exist_ok=True)

    for s in splits:
        for row in manifest_rows_by_split[s]:
            src_img = _resolve_path(row["image_path"])
            src_lbl = _resolve_path(row["label_file"])
            _link_or_skip(src_img, out_res / "images" / s / src_img.name)
            _link_or_skip(src_lbl, out_res / "labels" / s / src_lbl.name)

    if overwrite:
        for pattern in ("labels/*.cache", "labels/*/*.cache"):
            for cache_file in out_res.glob(pattern):
                if cache_file.is_file() and cache_file.suffix == ".cache":
                    cache_file.unlink()

    cfg: dict[str, Any] = {
        "path": str(out_res),
        "train": "images/train",
        "val": "images/val",
        "nc": 4,
        "names": list(EXPECTED_NAMES),
    }
    if "test" in splits:
        cfg["test"] = "images/test"
    data_yaml = out_res / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return data_yaml.resolve()


def _split_stats(groups: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    for s in VALID_SPLITS:
        rows = groups.get(s) or []
        if rows:
            stats[s] = {
                "images": len(rows),
                "boxes": sum(int(r["n_boxes_parsed"]) for r in rows),
            }
    return stats


def _check_model_architecture(m: Any) -> None:
    """校验 best.pt 只含原生 Ultralytics 模块且 nc 覆盖 4 类。"""
    if m is None:
        return
    modules = list(m.modules()) if hasattr(m, "modules") else []
    nc_vals: list[int] = []
    for mod in modules:
        val = getattr(mod, "nc", None)
        if isinstance(val, int):
            nc_vals.append(int(val))
    own_nc = getattr(m, "nc", None)
    if isinstance(own_nc, int):
        nc_vals.append(int(own_nc))
    if nc_vals and 4 not in nc_vals:
        raise ValueError(f"模型 nc 与期望 4 不一致: {sorted(set(nc_vals))}")
    for mod in modules:
        cls = type(mod)
        mod_name = getattr(cls, "__module__", "") or ""
        if "cbam" in cls.__name__.lower() or mod_name.startswith("src"):
            raise ValueError(f"检测到非原生自定义模块: {mod_name}.{cls.__name__}")


def _pkg_version(pkg: str) -> str:
    try:
        return importlib.metadata.version(pkg)
    except Exception:
        return "unknown"


def _gpu_name() -> str | None:
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
    except Exception:
        return None
    return None


def train_prelabel(
    manifest_path: str | Path,
    cleaned_root: str | Path = "datasets/cleaned/public4",
    out_dir: str | Path = "datasets/prelabel_public4",
    init_weights: str | Path = "weights/yolo11n.pt",
    target_weights: str | Path = "weights/prelabel.pt",
    project: str | Path = "runs/prelabel",
    name: str = "prelabel_yolo11n_public4",
    epochs: int = 25,
    patience: int = 7,
    batch: int = 16,
    imgsz: int = 640,
    workers: int = 2,
    device: str = "0",
    seed: int = 42,
    lr0: float = 0.001,
    optimizer: str = "AdamW",
    amp: bool = True,
    overwrite_dataset: bool = False,
    overwrite_target: bool = False,
) -> dict[str, Any]:
    """校验数据 -> 硬链接数据集 -> 训练 -> 进程内验证 -> 原子导出权重与元数据。"""
    started_at = datetime.now().isoformat(timespec="seconds")
    t0 = time.time()

    cleaned_res = _resolve_path(cleaned_root)
    target_p = _resolve_path(target_weights)
    if target_p.exists() and not overwrite_target:
        raise FileExistsError(
            f"目标权重已存在且 overwrite_target=False，训练前拒绝: {target_p}"
        )

    groups = load_and_validate_manifest(manifest_path, cleaned_res)
    data_yaml = build_hardlink_dataset(
        groups, cleaned_res, out_dir, overwrite=overwrite_dataset
    )

    init_p = _resolve_path(init_weights)
    if not init_p.is_file():
        raise FileNotFoundError(f"初始权重不存在: {init_p}")
    project_p = _resolve_path(project)

    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": int(epochs),
        "patience": int(patience),
        "batch": int(batch),
        "imgsz": int(imgsz),
        "workers": int(workers),
        "cache": False,
        "amp": bool(amp),
        "device": device,
        "seed": int(seed),
        "optimizer": optimizer,
        "lr0": float(lr0),
        "lrf": 0.01,
        "cos_lr": True,
        "warmup_epochs": 3,
        "weight_decay": 0.0005,
        "close_mosaic": 10,
        "mosaic": 1.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "plots": False,
        "save": True,
        "exist_ok": False,
        "pretrained": True,
        "verbose": True,
        "project": str(project_p),
        "name": str(name),
    }

    yolo_cls = _get_yolo()
    model = yolo_cls(str(init_p))
    model.train(**train_kwargs)

    trainer = getattr(model, "trainer", None)
    save_dir = getattr(trainer, "save_dir", None) if trainer is not None else None
    if save_dir:
        best_pt = Path(save_dir) / "weights" / "best.pt"
    else:
        best_pt = project_p / str(name) / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"训练结束未找到 best.pt: {best_pt}")
    best_resolved = best_pt.resolve()

    best_model = yolo_cls(str(best_resolved))
    names_list = _names_as_list(getattr(best_model, "names", {}))
    if names_list != EXPECTED_NAMES:
        raise ValueError(f"权重类别名不符合预期: {names_list} != {EXPECTED_NAMES}")
    _check_model_architecture(getattr(best_model, "model", None))

    target_p.parent.mkdir(parents=True, exist_ok=True)
    if target_p.exists() and not overwrite_target:
        raise FileExistsError(f"目标权重已存在且 overwrite_target=False: {target_p}")
    tmp_target = target_p.with_name(f"{target_p.name}.tmp_{os.getpid()}")
    try:
        shutil.copyfile(str(best_resolved), str(tmp_target))
        os.replace(str(tmp_target), str(target_p))
    finally:
        if tmp_target.exists():
            tmp_target.unlink()
    if target_p.stat().st_size != best_pt.stat().st_size:
        raise OSError(
            f"导出权重大小不一致: {target_p.stat().st_size} vs {best_pt.stat().st_size}"
        )

    best_epoch: Any = None
    ckpt = getattr(best_model, "ckpt", None)
    if isinstance(ckpt, dict):
        best_epoch = ckpt.get("epoch")
    if best_epoch is None and trainer is not None:
        best_epoch = getattr(trainer, "best_epoch", None)

    manifest_p = _resolve_path(manifest_path)
    splits_stats = _split_stats(groups)
    meta_path = target_p.with_name(f"{target_p.stem}_train_meta.json")
    meta: dict[str, Any] = {
        "target_weights": str(target_p),
        "target_sha256": _sha256_file(target_p),
        "target_bytes": int(target_p.stat().st_size),
        "best_pt_source": str(best_resolved),
        "best_sha256": _sha256_file(best_resolved),
        "init_weights": str(init_p),
        "init_sha256": _sha256_file(init_p),
        "names": list(EXPECTED_NAMES),
        "nc": 4,
        "architecture_check": "native_ultralytics_no_src_modules",
        "hyperparameters": dict(train_kwargs),
        "splits": splits_stats,
        "source_manifest": str(manifest_p),
        "source_manifest_sha256": _sha256_file(manifest_p),
        "cleaned_root": str(cleaned_res),
        "data_yaml": str(data_yaml),
        "data_yaml_sha256": _sha256_file(data_yaml),
        "started_at": started_at,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "duration_seconds": round(time.time() - t0, 3),
        "best_epoch": best_epoch,
        "software": {
            "python": platform.python_version(),
            "torch": _pkg_version("torch"),
            "ultralytics": _pkg_version("ultralytics"),
            "gpu_name": _gpu_name(),
        },
        "note": "公开四类 train/val 训练的预标注草稿器；test 仅作训练后独立参考评估，不代表最终毕设模型指标。",
    }
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "target_weights": str(target_p),
        "target_sha256": meta["target_sha256"],
        "data_yaml": str(data_yaml),
        "splits": splits_stats,
        "train_kwargs": train_kwargs,
        "meta_path": str(meta_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train_prelabel.py",
        description="公开四类数据预标注模型：准备硬链接数据集或训练并导出权重。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--manifest", required=True)
    common.add_argument("--cleaned-root", default="datasets/cleaned/public4")
    common.add_argument("--out-dir", default="datasets/prelabel_public4")
    common.add_argument("--overwrite-dataset", action="store_true")

    sub.add_parser("prepare", parents=[common], help="仅校验 manifest 并构建数据集")

    train_p = sub.add_parser("train", parents=[common], help="训练预标注模型并导出")
    train_p.add_argument("--init-weights", default="weights/yolo11n.pt")
    train_p.add_argument("--target-weights", default="weights/prelabel.pt")
    train_p.add_argument("--project", default="runs/prelabel")
    train_p.add_argument("--name", default="prelabel_yolo11n_public4")
    train_p.add_argument("--epochs", type=int, default=25)
    train_p.add_argument("--patience", type=int, default=7)
    train_p.add_argument("--batch", type=int, default=16)
    train_p.add_argument("--imgsz", type=int, default=640)
    train_p.add_argument("--workers", type=int, default=2)
    train_p.add_argument("--device", default="0")
    train_p.add_argument("--seed", type=int, default=42)
    train_p.add_argument("--lr0", type=float, default=0.001)
    train_p.add_argument("--optimizer", default="AdamW")
    train_p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    train_p.add_argument("--overwrite-target", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "prepare":
        cleaned_res = _resolve_path(args.cleaned_root)
        groups = load_and_validate_manifest(args.manifest, cleaned_res)
        data_yaml = build_hardlink_dataset(
            groups, cleaned_res, args.out_dir, overwrite=bool(args.overwrite_dataset)
        )
        payload = {
            "ok": True,
            "data_yaml": str(data_yaml),
            "splits": _split_stats(groups),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.command == "train":
        result = train_prelabel(
            manifest_path=args.manifest,
            cleaned_root=args.cleaned_root,
            out_dir=args.out_dir,
            init_weights=args.init_weights,
            target_weights=args.target_weights,
            project=args.project,
            name=args.name,
            epochs=args.epochs,
            patience=args.patience,
            batch=args.batch,
            imgsz=args.imgsz,
            workers=args.workers,
            device=args.device,
            seed=args.seed,
            lr0=args.lr0,
            optimizer=args.optimizer,
            amp=args.amp,
            overwrite_dataset=bool(args.overwrite_dataset),
            overwrite_target=bool(args.overwrite_target),
        )
        print(json.dumps({"ok": True, **result}, ensure_ascii=False, indent=2))
        return 0

    raise ValueError(f"未知子命令: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
