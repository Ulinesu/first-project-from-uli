"""统一训练入口（``python -m src.train``）。

负责：
- 先导入 ``src.modules`` 注入自定义 CBAM 到 Ultralytics tasks 命名空间；
- 构建自定义架构模型并按需迁移预训练权重（按 key & shape 交集加载）；
- 按 CIoU / WIoU 切换训练期 IoU 损失并保证退出后恢复原生 ``bbox_iou``；
- 把 ``configs/data.yaml`` 相对路径解析为相对仓库根的绝对路径后再交给 Ultralytics。
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import sys
from pathlib import Path

import yaml

import src.modules  # noqa: F401  必须在任何 YOLO 构建或 checkpoint 加载之前导入
from src.losses import wiou_context

from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent

__all__ = [
    "REPO_ROOT",
    "build_model",
    "resolve_data_arg",
    "train_model",
    "build_argparser",
    "main",
]

# 是否可以直接把 dict 传给 model.train(data=...)：
# 由对安装环境 ultralytics 源码的只读核对结论决定（见下方 _supports_dict_data 自动探测，
# 若源码 check_det_dataset 不接受 dict，则回退为写唯一命名的解析后 YAML 到 .cache）。
_DICT_DATA_SUPPORTED: bool | None = None


def _supports_dict_data() -> bool:
    """只读检查当前环境 check_det_dataset 是否接受字典形式的数据配置。"""
    global _DICT_DATA_SUPPORTED
    if _DICT_DATA_SUPPORTED is not None:
        return _DICT_DATA_SUPPORTED
    supported = False
    try:
        from ultralytics.data.utils import check_det_dataset

        src = inspect.getsource(check_det_dataset)
        # 源码中若先对 dict 做 isinstance 判断并直接使用，则支持传字典
        supported = (
            "isinstance(dataset, (dict" in src
            or "isinstance(dataset, dict" in src
            or "isinstance(data, (dict" in src
            or "isinstance(data, dict" in src
        )
    except Exception:
        supported = False
    _DICT_DATA_SUPPORTED = supported
    return supported


def _resolve_repo_path(value: str | Path) -> Path:
    p = Path(value)
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p


def build_model(cfg: str, weights: str | None = None) -> YOLO:
    """按 YAML 构建模型；weights 非空时校验存在并把预训练权重迁移进模型。"""
    cfg_str = str(cfg)
    cfg_path = Path(cfg_str)
    if cfg_path.is_file():
        cfg_arg = str(cfg_path.resolve())
    elif (REPO_ROOT / cfg_path).is_file():
        cfg_arg = str((REPO_ROOT / cfg_path).resolve())
    else:
        # 交给 Ultralytics 自己的内置配置解析（如 'yolov8n.yaml'）
        cfg_arg = cfg_str

    m = YOLO(cfg_arg)

    if weights:
        wpath = _resolve_repo_path(weights)
        if not wpath.is_file():
            raise FileNotFoundError(f"预训练权重文件不存在: {weights} (解析为 {wpath})")
        # Model.load 按 state_dict key 与 shape 交集迁移权重，自动跳过通道不同的层
        m.load(str(wpath.resolve()))
    return m


def _write_resolved_yaml(dataset: dict) -> str:
    """把解析后的数据配置写到 .cache/resolved_data 下按内容哈希唯一命名的 YAML。"""
    out_dir = REPO_ROOT / ".cache" / "resolved_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(dataset, sort_keys=False, allow_unicode=True)
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    out_path = out_dir / f"resolved_data_{digest}.yaml"
    out_path.write_text(text, encoding="utf-8")
    return str(out_path.resolve())


def resolve_data_arg(data_path_or_dict):
    """读取数据 YAML/字典并解析相对 ``path`` 为相对仓库根的绝对路径。

    按 Ultralytics ``check_det_dataset`` 的真实行为决定返回字典还是 YAML 路径字符串。
    """
    if isinstance(data_path_or_dict, (str, Path)):
        p = _resolve_repo_path(data_path_or_dict)
        if not p.is_file():
            raise FileNotFoundError(f"数据配置文件不存在: {data_path_or_dict} (解析为 {p})")
        with open(p, "r", encoding="utf-8") as f:
            dataset = yaml.safe_load(f) or {}
        if not isinstance(dataset, dict):
            raise ValueError(f"数据配置文件内容不是字典: {p}")
        dataset = dict(dataset)
    elif isinstance(data_path_or_dict, dict):
        dataset = dict(data_path_or_dict)
    else:
        raise TypeError(f"不支持的数据配置类型: {type(data_path_or_dict).__name__}")

    if "path" in dataset and dataset["path"] is not None:
        pv = Path(str(dataset["path"]))
        if not pv.is_absolute():
            pv = (REPO_ROOT / pv).resolve()
        dataset["path"] = str(pv)

    if _supports_dict_data():
        return dataset
    return _write_resolved_yaml(dataset)


def train_model(
    cfg: str = "yolov8n.yaml",
    weights: str | None = None,
    data="configs/data.yaml",
    iou: str = "ciou",
    epochs: int = 120,
    imgsz: int = 640,
    batch: int = 16,
    workers: int = 4,
    device: str = "0",
    project: str = "runs/train",
    name: str = "exp",
    seed: int = 42,
    patience: int = 50,
    amp: bool = True,
    exist_ok: bool = True,
):
    """统一训练入口：CIoU 用原生损失，WIoU 通过可恢复上下文开关替换 CIoU 分支。"""
    if iou not in ("ciou", "wiou"):
        raise ValueError(f"不支持的 iou 类型: {iou!r}，仅支持 'ciou' 或 'wiou'")

    model = build_model(cfg, weights)
    data_arg = resolve_data_arg(data)

    # 预训练权重迁移路径（已只读核对本机 ultralytics 8.3.253 源码）：
    # - build_model 中的 m.load(weights) 会把 YOLO.ckpt 设为非空 dict；
    # - Model.train()（engine/model.py）先调用
    #   trainer.get_model(weights=self.model if self.ckpt else None, cfg=self.model.yaml)，
    #   而 DetectionTrainer.get_model() 构建新 DetectionModel 后执行 model.load(weights)，
    #   按 state_dict key + shape 交集迁移预训练权重（跳过通道不同的层）；
    # - BaseTrainer.setup_model() 见到 self.model 已是 nn.Module 会直接 return；
    # - 传 pretrained=False 避免 args.pretrained 为 str/Path 时走 load_checkpoint 分支覆盖权重，
    #   确保 build_model 迁移的预训练权重确实参与训练。
    with wiou_context(enabled=(iou == "wiou")):
        results = model.train(
            data=data_arg,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            workers=workers,
            device=device,
            project=project,
            name=name,
            seed=seed,
            patience=patience,
            amp=amp,
            exist_ok=exist_ok,
            pretrained=False,
            verbose=True,
        )

    # 离开 with 块后 ultralytics.utils.loss.bbox_iou 已恢复原生引用，后续 val 等步骤不受影响
    trainer = getattr(model, "trainer", None)
    save_dir = getattr(trainer, "save_dir", None) if trainer is not None else None
    if save_dir is not None:
        print(f"TRAIN_SAVE_DIR={Path(save_dir).resolve()}", flush=True)
    return results


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GB/T 19095 校园垃圾分类检测统一训练入口")
    p.add_argument("--cfg", default="yolov8n.yaml", help="模型 YAML 或权重路径")
    p.add_argument("--weights", default=None, help="预训练权重路径（可选）")
    p.add_argument("--data", default="configs/data.yaml", help="数据配置 YAML 路径或名称")
    p.add_argument("--iou", choices=["ciou", "wiou"], default="ciou", help="回归损失类型")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="0")
    p.add_argument("--project", default="runs/train")
    p.add_argument("--name", default="exp")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--exist-ok", dest="exist_ok", action=argparse.BooleanOptionalAction, default=True)
    return p


def main(argv: list[str] | None = None):
    args = build_argparser().parse_args(argv)
    return train_model(
        cfg=args.cfg,
        weights=args.weights,
        data=args.data,
        iou=args.iou,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=args.project,
        name=args.name,
        seed=args.seed,
        patience=args.patience,
        amp=args.amp,
        exist_ok=args.exist_ok,
    )


if __name__ == "__main__":
    main()
