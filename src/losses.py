"""WIoU v1 损失函数与可恢复的全局 IoU 替换开关。

适用范围说明：``wiou_context`` 通过替换 ``ultralytics.utils.loss.bbox_iou``
实现训练期 WIoU 生效，仅在**单进程训练**（单卡 ``device=0``）中有效；
若使用多卡 DDP，各子进程需要各自在训练入口内开启本开关（阶段 0 / 阶段 3
本机单卡使用，不涉及 DDP）。

数学口径（WIoU v1，``xyxy`` 输入）：

- 普通 IoU ``iou_plain`` 用 ``inter / (union + eps)`` 逐样本计算（不含 CIoU
  惩罚项），因为 ``R_WIoU`` 乘的是 ``(1 - IoU)``；
- 最小封闭框宽高平方和分母 ``diag2 = (cw^2 + ch^2 + eps).detach()``（按
  WIoU 论文 ``^*`` 规则 detach 分母）；
- 中心距平方 ``d2`` 保留梯度；
- ``r_wiou = exp(clamp(d2 / diag2, 0, 20))``，``l_wiou = r_wiou * (1 - iou_plain)``；
- 等效 IoU 返回值 ``iou_eff = 1.0 - l_wiou``（可正可负，但 ``1 - iou_eff = l_wiou >= 0``）。

返回形状约定：

- ``wiou_loss`` / ``effective_wiou_iou`` 对 ``(N, 4)`` 输入返回逐样本 ``(N,)``；
- ``wiou_context`` 替换后的 ``bbox_iou_wiou`` 为与原版 ``ultralytics.utils.metrics.bbox_iou``
  下游（如 ``BboxLoss`` 中与 ``weight`` 的逐元素相乘）完全兼容，返回形状与原生
  ``bbox_iou`` 对齐：``(N, 4)`` 输入返回 ``(N, 1)``，``(4,)`` 输入返回 ``(1,)``，
  其它维度按 ``box1.shape[:-1] + (1,)`` 与 ``box2.shape[:-1] + (1,)`` 的广播形状
  reshape（原生实现 ``chunk(4, -1)`` 后逐元素运算，末尾保留单维 1）。
"""

from __future__ import annotations

import contextlib
import math
from typing import Callable, Iterator

import torch

import ultralytics.utils.loss as _loss_module

# 模块加载时固定保存 Ultralytics 原生 bbox_iou 引用（恢复与透传基准）
_NATIVE_BBOX_IOU: Callable = _loss_module.bbox_iou
# 当前是否处于 WIoU 启用态（模块级标记，便于 is_wiou_active 查询与防嵌套混乱）
_WIOU_ACTIVE: bool = False

__all__ = [
    "wiou_loss",
    "effective_wiou_iou",
    "wiou_context",
    "is_wiou_active",
]


def _xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """把 Ultralytics 约定格式的 (cx, cy, w, h) 转为 (x1, y1, x2, y2)。"""
    cx = boxes[..., 0]
    cy = boxes[..., 1]
    w = boxes[..., 2]
    h = boxes[..., 3]
    return torch.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], dim=-1)


def wiou_loss(pred_xyxy: torch.Tensor, target_xyxy: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """计算逐样本 WIoU v1 损失 ``l_wiou``。

    参数:
        pred_xyxy: 预测框 ``(N, 4)``，格式 ``x1, y1, x2, y2``。
        target_xyxy: 目标框 ``(N, 4)``，格式 ``x1, y1, x2, y2``。
        eps: 数值稳定项。

    返回:
        形状 ``(N,)`` 的逐样本损失张量（可 ``mean()`` 后反传）。
    """
    if not pred_xyxy.is_floating_point():
        pred_xyxy = pred_xyxy.float()
    if not target_xyxy.is_floating_point():
        target_xyxy = target_xyxy.float()

    px1, py1, px2, py2 = pred_xyxy.unbind(-1)
    tx1, ty1, tx2, ty2 = target_xyxy.unbind(-1)

    # 最小封闭框宽高
    cw = torch.max(px2, tx2) - torch.min(px1, tx1)
    ch = torch.max(py2, ty2) - torch.min(py1, ty1)
    # 分母按 WIoU 论文 ^* 规则 detach，保证梯度只走分子
    diag2 = (cw ** 2 + ch ** 2 + eps).detach()

    # 中心距平方（保留梯度，不 detach）
    pcx, pcy = (px1 + px2) / 2.0, (py1 + py2) / 2.0
    tcx, tcy = (tx1 + tx2) / 2.0, (ty1 + ty2) / 2.0
    d2 = (pcx - tcx) ** 2 + (pcy - tcy) ** 2

    # 轴对齐框中心均位于封闭矩形内，ratio <= 1；clamp 防极端数值溢出
    ratio = (d2 / diag2).clamp(min=0.0, max=20.0)
    r_wiou = torch.exp(ratio)

    # 普通 IoU（可微，不使用 CIoU 惩罚项）
    inter_w = torch.min(px2, tx2) - torch.max(px1, tx1)
    inter_h = torch.min(py2, ty2) - torch.max(py1, ty1)
    inter = inter_w.clamp(min=0.0) * inter_h.clamp(min=0.0)
    area_p = (px2 - px1).clamp(min=0.0) * (py2 - py1).clamp(min=0.0)
    area_t = (tx2 - tx1).clamp(min=0.0) * (ty2 - ty1).clamp(min=0.0)
    union = area_p + area_t - inter
    iou_plain = inter / (union + eps)

    l_wiou = r_wiou * (1.0 - iou_plain)
    return l_wiou


def effective_wiou_iou(box1: torch.Tensor, box2: torch.Tensor, xywh: bool = True) -> torch.Tensor:
    """返回等效 IoU ``1 - l_wiou``，接口对齐 Ultralytics ``bbox_iou`` 的核心用法。

    当 ``xywh=True`` 时，输入按 Ultralytics 约定为中心点 + 宽高
    ``(cx, cy, w, h)``，先转换为 ``(x1, y1, x2, y2)`` 再计算。
    """
    if xywh:
        b1 = _xywh_to_xyxy(box1)
        b2 = _xywh_to_xyxy(box2)
    else:
        b1, b2 = box1, box2
    return 1.0 - wiou_loss(b1, b2)


def is_wiou_active() -> bool:
    """返回当前是否处于 WIoU 启用态。"""
    return bool(_WIOU_ACTIVE)


@contextlib.contextmanager
def wiou_context(enabled: bool = True) -> Iterator[None]:
    """临时把 ``ultralytics.utils.loss.bbox_iou`` 的 CIoU 分支替换为 WIoU v1。

    - ``enabled=False``：不替换函数，``yield`` 原样执行，``finally`` 恢复原引用；
    - ``enabled=True``：仅当 ``CIoU is True and not GIoU and not DIoU`` 时返回
      ``effective_wiou_iou(box1, box2, xywh=xywh)`` 并 reshape 成原生 ``bbox_iou``
      的输出形状（``(N,4)`` → ``(N,1)``，``(4,)`` → ``(1,)``，其它维度按广播后的
      ``shape[:-1] + (1,)`` 对齐），其余所有调用透传给进入时
      保存的原函数；退出（含异常退出）时在 ``finally`` 中恢复原引用。
    """
    global _WIOU_ACTIVE

    prev_fn = _loss_module.bbox_iou
    prev_active = _WIOU_ACTIVE

    if enabled:
        def bbox_iou_wiou(
            box1,
            box2,
            xywh: bool = True,
            GIoU: bool = False,
            DIoU: bool = False,
            CIoU: bool = False,
            eps: float = 1e-7,
            **kwargs,
        ):
            if CIoU is True and not GIoU and not DIoU:
                out = effective_wiou_iou(box1, box2, xywh=xywh)
                # 与原生 bbox_iou 返回形状严格对齐：原生 chunk(4, -1) 后逐元素运算，
                # 输出形状为 broadcast(box1.shape[:-1] + (1,), box2.shape[:-1] + (1,))
                # 即 (N,4)->(N,1)、(4,)->(1,)；这样 BboxLoss 中 (1-iou)*weight
                # (weight 形状 (n_fg,1)) 才是逐锚点相乘而非广播成 (n_fg,n_fg)。
                out_shape = torch.broadcast_shapes(
                    tuple(box1.shape[:-1]) + (1,),
                    tuple(box2.shape[:-1]) + (1,),
                )
                if math.prod(out_shape) == out.numel():
                    return out.reshape(out_shape)
                return out.reshape(-1, 1)
            return prev_fn(box1, box2, xywh=xywh, GIoU=GIoU, DIoU=DIoU, CIoU=CIoU, eps=eps, **kwargs)

        bbox_iou_wiou.__name__ = "bbox_iou_wiou"
        _loss_module.bbox_iou = bbox_iou_wiou
        _WIOU_ACTIVE = True
    else:
        _WIOU_ACTIVE = False

    try:
        yield
    finally:
        _loss_module.bbox_iou = prev_fn
        _WIOU_ACTIVE = prev_active
