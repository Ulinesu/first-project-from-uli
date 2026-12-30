"""工单 ② 核心模块与配置单元测试（纯 CPU、小张量、临时目录，不跑训练 epoch）。"""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

CFG_GHOST = REPO_ROOT / "configs" / "yolov8n-ghost.yaml"
CFG_CBAM = REPO_ROOT / "configs" / "yolov8n-cbam.yaml"
CFG_GHOST_CBAM = REPO_ROOT / "configs" / "yolov8n-ghost-cbam.yaml"
DATA_YAML = REPO_ROOT / "configs" / "data.yaml"


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------
def _iter_tensors(obj):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_tensors(v)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_tensors(v)


def _assert_nonempty_finite(out):
    tensors = list(_iter_tensors(out))
    assert len(tensors) > 0, "模型输出为空"
    for t in tensors:
        assert t.numel() > 0, "输出张量为空"
        assert torch.isfinite(t).all(), "模型输出包含 NaN/Inf"


def _first_layer_out_channels(model, in_size: int = 64) -> int:
    """用 forward hook 抓模型首层真实输出通道数（同时适用于 Conv 与 GhostConv）。"""
    first = model.model[0]
    captured: dict = {}

    def _hook(mod, inp, out):
        captured["out"] = out

    handle = first.register_forward_hook(_hook)
    try:
        with torch.no_grad():
            first(torch.randn(1, 3, in_size, in_size))
    finally:
        handle.remove()
    out = captured.get("out")
    if isinstance(out, torch.Tensor):
        return int(out.shape[1])
    tensors = list(_iter_tensors(out))
    assert tensors, "首层没有输出张量"
    return int(tensors[0].shape[1])


def _ultralytics_yolov8_yaml() -> Path:
    venv_yaml = (
        REPO_ROOT
        / ".venv"
        / "Lib"
        / "site-packages"
        / "ultralytics"
        / "cfg"
        / "models"
        / "v8"
        / "yolov8.yaml"
    )
    if venv_yaml.is_file():
        return venv_yaml
    import ultralytics

    return Path(ultralytics.__file__).resolve().parent / "cfg" / "models" / "v8" / "yolov8.yaml"


def _write_base_nc4_yaml(tmp_path: Path) -> Path:
    src_yaml = _ultralytics_yolov8_yaml()
    d = yaml.safe_load(src_yaml.read_text(encoding="utf-8"))
    d["nc"] = 4
    d["scale"] = "n"
    out = tmp_path / "yolov8n_base_nc4.yaml"
    out.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def _rand_xyxy(n: int, seed: int) -> torch.Tensor:
    """中心均匀 [0,400]、宽高均匀 [10,80]，转 xyxy（保证 x2>x1, y2>y1）。"""
    g = torch.Generator().manual_seed(seed)
    centers = torch.rand(n, 2, generator=g) * 400.0
    wh = 10.0 + torch.rand(n, 2, generator=g) * 70.0
    half = wh / 2.0
    return torch.cat([centers - half, centers + half], dim=1)


# ---------------------------------------------------------------------------
# 1. 类别映射与 data.yaml 一致性
# ---------------------------------------------------------------------------
def test_category_map_and_data_yaml():
    from src import category_map as cm

    assert list(cm.CLASS_NAMES_EN) == ["recyclable", "hazardous", "kitchen", "other"]
    assert list(cm.CLASS_NAMES_ZH) == ["可回收物", "有害垃圾", "厨余垃圾", "其他垃圾"]
    assert cm.CLASS_IDS == {"recyclable": 0, "hazardous": 1, "kitchen": 2, "other": 3}
    assert cm.LOW_CONF_THRESHOLD == 0.40
    assert cm.LOW_CONF_MESSAGE == "低置信度，请人工核对分类"

    for i in range(4):
        assert cm.resolve_class_id(i) == i
        assert cm.resolve_class_id(cm.CLASS_NAMES_EN[i]) == i
        assert cm.resolve_class_id(cm.CLASS_NAMES_ZH[i]) == i
        assert cm.get_category_info(i) is cm.CATEGORY_INFO[i]
    with pytest.raises(ValueError):
        cm.resolve_class_id(4)
    with pytest.raises(ValueError):
        cm.resolve_class_id(-1)
    with pytest.raises(ValueError):
        cm.resolve_class_id("unknown_class")

    assert set(cm.CATEGORY_INFO.keys()) == {0, 1, 2, 3}
    hexes = [cm.CATEGORY_INFO[i]["color_hex"] for i in range(4)]
    assert len(set(h.lower() for h in hexes)) == 4
    for i in range(4):
        info = cm.CATEGORY_INFO[i]
        assert info["id"] == i
        assert info["en"] == cm.CLASS_NAMES_EN[i]
        assert info["zh"] == cm.CLASS_NAMES_ZH[i]
        assert re.match(r"^#[0-9A-Fa-f]{6}$", info["color_hex"])
        r, g, b = info["color_rgb"]
        assert all(isinstance(v, int) and 0 <= v <= 255 for v in (r, g, b))
        assert info["color_hex"].upper() == f"#{r:02X}{g:02X}{b:02X}"
        assert cm.color_bgr(i) == (b, g, r)
        assert isinstance(info["sh_note"], str) and info["sh_note"]
        assert isinstance(info["advice"], str) and info["advice"]
        assert 3 <= len(info["examples"]) <= 5
        assert all(isinstance(e, str) and e for e in info["examples"])
    assert "湿垃圾" in cm.CATEGORY_INFO[2]["sh_note"]
    assert "干垃圾" in cm.CATEGORY_INFO[3]["sh_note"]

    # COMMON_MISTAKES 关键映射
    assert cm.COMMON_MISTAKES["大骨头"]["en"] == "other"
    assert cm.COMMON_MISTAKES["大骨头"]["id"] == 3
    assert cm.COMMON_MISTAKES["充电电池"]["en"] == "hazardous"
    assert cm.COMMON_MISTAKES["充电电池"]["id"] == 1
    assert cm.COMMON_MISTAKES["纽扣电池"]["en"] == "hazardous"
    assert cm.COMMON_MISTAKES["纽扣电池"]["id"] == 1
    assert cm.COMMON_MISTAKES["锂电池"]["en"] == "hazardous"
    assert cm.COMMON_MISTAKES["普通干电池"]["en"] == "other"
    assert cm.COMMON_MISTAKES["废纸巾"]["en"] == "other"
    assert cm.COMMON_MISTAKES["湿巾"]["en"] == "other"
    assert cm.COMMON_MISTAKES["外卖餐盒"]["en"] == "other"
    assert cm.COMMON_MISTAKES["塑料瓶"]["en"] == "recyclable"
    assert cm.COMMON_MISTAKES["过期药品"]["en"] == "hazardous"
    for k, v in cm.COMMON_MISTAKES.items():
        assert set(v.keys()) >= {"id", "en", "note"}
        assert v["en"] in cm.CLASS_IDS
        assert v["id"] == cm.CLASS_IDS[v["en"]]
        assert isinstance(v["note"], str) and v["note"]
    hit = cm.lookup_mistake("厨房大骨头")
    assert hit is not None and hit["en"] == "other" and hit["id"] == 3
    assert cm.lookup_mistake("大骨头") is cm.COMMON_MISTAKES["大骨头"]
    assert cm.lookup_mistake("不存在这件物品xyz") is None

    # data.yaml 一致性
    data = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
    assert data["nc"] == 4
    names = data["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    assert list(names) == cm.CLASS_NAMES_EN
    for key in ("train", "val", "test"):
        assert key in data and data[key]
    assert data["path"] == "datasets/yolo"


# ---------------------------------------------------------------------------
# 2. CBAM 模块
# ---------------------------------------------------------------------------
def test_cbam_module_forward_backward_and_tiny_channels():
    from src.modules import CBAM

    x = torch.randn(2, 32, 20, 28, requires_grad=True)
    m = CBAM(32)
    y = m(x)
    assert y.shape == x.shape == (2, 32, 20, 28)
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert (x.grad != 0).any()
    # 参数也应收到梯度
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and (p.grad != 0).any() for p in m.parameters())

    # 极小通道不崩
    m4 = CBAM(4)
    x4 = torch.randn(1, 4, 8, 8)
    y4 = m4(x4)
    assert y4.shape == x4.shape
    assert torch.isfinite(y4).all()

    # 重复 import / reload 幂等且注入 tasks 命名空间
    import importlib

    import ultralytics.nn.tasks as tasks_mod

    import src.modules as modules_mod

    assert tasks_mod.CBAM is CBAM
    importlib.reload(modules_mod)
    assert hasattr(tasks_mod, "CBAM")
    assert tasks_mod.CBAM is modules_mod.CBAM


# ---------------------------------------------------------------------------
# 3. 三份自定义模型 YAML 前向 + scale 锁定 + 参数量对比
# ---------------------------------------------------------------------------
def test_custom_model_yamls_forward_scale_and_params(tmp_path):
    import src.modules  # noqa: F401
    from ultralytics import YOLO

    try:
        from ultralytics.nn.modules import Detect, GhostConv
    except ImportError:  # 兼容不同导出层级
        from ultralytics.nn.modules.head import Detect
        from ultralytics.nn.modules.conv import GhostConv
    from src.modules import CBAM

    base_yaml = _write_base_nc4_yaml(tmp_path)
    base = YOLO(str(base_yaml)).model
    assert base is not None
    base_params = sum(p.numel() for p in base.parameters())
    assert base_params > 0

    params_report = {"base": base_params}
    for label, cfg_path, expect_ghost, expect_cbam in [
        ("ghost", CFG_GHOST, True, 0),
        ("cbam", CFG_CBAM, False, 3),
        ("ghost_cbam", CFG_GHOST_CBAM, True, 3),
    ]:
        assert cfg_path.is_file(), f"缺少模型 YAML: {cfg_path}"
        cfg_data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert isinstance(cfg_data, dict) and cfg_data.get("nc") == 4
        assert cfg_data.get("scale") == "n"
        assert "scales" in cfg_data

        model = YOLO(str(cfg_path)).model
        assert model is not None
        model.eval()
        with torch.no_grad():
            out = model(torch.randn(1, 3, 320, 320))
        _assert_nonempty_finite(out)

        detect_mods = [mod for mod in model.modules() if isinstance(mod, Detect)]
        assert len(detect_mods) == 1, f"{label}: 期望 1 个 Detect 头，实际 {len(detect_mods)}"
        detect = detect_mods[0]
        assert detect.nc == 4, f"{label}: Detect.nc={detect.nc}"
        assert len(detect.stride) == 3, f"{label}: stride 长度={len(detect.stride)}"

        # 首层卷积输出通道锁定 width=0.25 的 n 缩放（16），而非 width=1.0 的 64
        assert _first_layer_out_channels(model) == 16, f"{label}: 首层通道数不符 n 缩放"

        n_ghost = sum(1 for mod in model.modules() if isinstance(mod, GhostConv))
        n_cbam = sum(1 for mod in model.modules() if isinstance(mod, CBAM))
        if expect_ghost:
            assert n_ghost > 0, f"{label}: 未发现 GhostConv 模块"
        else:
            assert n_ghost == 0, f"{label}: 不应出现 GhostConv"
        assert n_cbam == expect_cbam, f"{label}: CBAM 数量 {n_cbam} != {expect_cbam}"

        params = sum(p.numel() for p in model.parameters())
        assert params > 0
        params_report[label] = params

    print(
        "[参数量对比 nc=4] "
        f"base={params_report['base']} "
        f"ghost={params_report['ghost']} "
        f"cbam={params_report['cbam']} "
        f"ghost_cbam={params_report['ghost_cbam']}"
    )
    assert params_report["ghost"] < params_report["base"]
    assert params_report["ghost"] < 0.85 * params_report["base"]


# ---------------------------------------------------------------------------
# 4. CBAM 层输入通道逐层核对（forward hook 严格相等）
# ---------------------------------------------------------------------------
def test_cbam_layer_input_channels_match():
    import src.modules  # noqa: F401
    from ultralytics import YOLO
    from src.modules import CBAM

    model = YOLO(str(CFG_CBAM)).model
    model.eval()
    cbams = [mod for mod in model.modules() if isinstance(mod, CBAM)]
    assert len(cbams) == 3

    seen: list[tuple] = []
    hooks = []
    for mod in cbams:
        def _hook(m, args, output, _seen=seen):
            _seen.append((m, int(args[0].shape[1]), tuple(args[0].shape)))

        hooks.append(mod.register_forward_hook(_hook))

    try:
        with torch.no_grad():
            model(torch.randn(1, 3, 320, 320))
    finally:
        for h in hooks:
            h.remove()

    assert len(seen) == 3, f"期望 3 个 CBAM 各被调用一次，实际 {len(seen)} 次"
    measured_channels = []
    for mod, actual_c, shape in seen:
        declared = int(mod.c1)
        ca_c = int(mod.channel_attention.channels)
        conv_in = int(mod.channel_attention.shared_mlp[0].in_channels)
        conv_out = int(mod.channel_attention.shared_mlp[2].out_channels)
        assert declared == ca_c == conv_in == conv_out
        assert actual_c == declared, (
            f"CBAM 声明 c1={declared} 与真实输入通道 {actual_c} 不一致（输入 shape={shape}）"
        )
        measured_channels.append(actual_c)

    print(f"[CBAM 实测输入通道] {measured_channels}")


# ---------------------------------------------------------------------------
# 5. WIoU 开关、原生一致性、梯度与异常恢复
# ---------------------------------------------------------------------------
def test_wiou_context_native_consistency_grad_and_recovery():
    import ultralytics.utils.loss as loss_mod

    from src import losses as L

    orig = loss_mod.bbox_iou

    # 默认态
    assert loss_mod.bbox_iou is orig
    assert L.is_wiou_active() is False

    # enabled=False 不替换
    with L.wiou_context(enabled=False):
        assert loss_mod.bbox_iou is orig
        assert L.is_wiou_active() is False
    assert loss_mod.bbox_iou is orig
    assert L.is_wiou_active() is False

    p1 = _rand_xyxy(64, seed=0)
    t1 = _rand_xyxy(64, seed=1)

    with L.wiou_context(enabled=True):
        assert loss_mod.bbox_iou is not orig
        assert L.is_wiou_active() is True

        p = p1.detach().clone().requires_grad_(True)
        t = t1.detach().clone()
        ret = loss_mod.bbox_iou(p, t, xywh=False, CIoU=True)
        # 包装器返回形状必须与原生 bbox_iou 一致：(N,4) 输入 -> (N,1)
        assert ret.shape == orig(p1.detach(), t1, xywh=False, CIoU=True).shape == (64, 1)
        l = (1.0 - ret).reshape(-1)
        assert l.shape == (64,)
        assert torch.isfinite(l).all()
        assert torch.isfinite(ret).all()
        assert float(l.min().detach()) >= -1e-6

        l.mean().backward()
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        assert (p.grad != 0).any()

        direct = L.wiou_loss(p1.detach(), t1)
        assert direct.shape == (64,)
        assert torch.allclose(l.detach(), direct, atol=1e-5, rtol=1e-5)

        # 1D (4,) 输入：包装器形状与原生一致，均为 (1,)
        ret_1d = loss_mod.bbox_iou(p1[0].detach(), t1[0], xywh=False, CIoU=True)
        orig_1d = orig(p1[0].detach(), t1[0], xywh=False, CIoU=True)
        assert ret_1d.shape == orig_1d.shape == (1,)
        assert torch.allclose(ret_1d.reshape(-1), 1.0 - L.wiou_loss(p1[0].detach(), t1[0]).reshape(-1), atol=1e-5)

        # 重合框损失≈0
        same = p1.detach()
        l_same = L.wiou_loss(same, same)
        assert torch.isfinite(l_same).all()
        assert (l_same < 1e-4).all()
        assert float(l_same.min()) >= -1e-6

        # 非 CIoU 调用原样透传
        ret_plain = loss_mod.bbox_iou(p1.detach(), t1, xywh=False, CIoU=False).reshape(-1)
        orig_plain = orig(p1.detach(), t1, xywh=False, CIoU=False).reshape(-1)
        assert torch.allclose(ret_plain, orig_plain, atol=1e-6, rtol=1e-6)

        # effective_wiou_iou <=> 1 - wiou_loss
        eff = L.effective_wiou_iou(p1.detach(), t1, xywh=False)
        assert torch.allclose(eff, 1.0 - direct, atol=1e-6, rtol=1e-6)
        # xywh=True 口径与中心点转 xyxy 一致（中心点+宽高格式，对齐 metrics.bbox_iou）
        xywh_p = torch.stack(
            [(p1[:, 0] + p1[:, 2]) / 2, (p1[:, 1] + p1[:, 3]) / 2, p1[:, 2] - p1[:, 0], p1[:, 3] - p1[:, 1]],
            dim=1,
        )
        xywh_t = torch.stack(
            [(t1[:, 0] + t1[:, 2]) / 2, (t1[:, 1] + t1[:, 3]) / 2, t1[:, 2] - t1[:, 0], t1[:, 3] - t1[:, 1]],
            dim=1,
        )
        eff_xywh = L.effective_wiou_iou(xywh_p, xywh_t, xywh=True)
        assert torch.allclose(eff_xywh, eff, atol=1e-4, rtol=1e-4)

    # 退出后严格恢复原生 CIoU，零污染
    assert loss_mod.bbox_iou is orig
    assert L.is_wiou_active() is False
    native_ciou = loss_mod.bbox_iou(p1, t1, xywh=False, CIoU=True)
    orig_ciou = orig(p1, t1, xywh=False, CIoU=True)
    assert float((native_ciou - orig_ciou).abs().max()) < 1e-6

    # 异常恢复
    try:
        with L.wiou_context(True):
            assert L.is_wiou_active() is True
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert loss_mod.bbox_iou is orig
    assert L.is_wiou_active() is False


# ---------------------------------------------------------------------------
# 6. 真实 BboxLoss 集成测试（CIoU vs WIoU）
# ---------------------------------------------------------------------------
def test_bboxloss_integration_ciou_vs_wiou():
    import ultralytics.utils.loss as loss_mod
    from ultralytics.utils import metrics as metrics_mod
    from ultralytics.utils.loss import BboxLoss

    from src.losses import is_wiou_active, wiou_context, wiou_loss

    orig_bbox_iou = loss_mod.bbox_iou
    box_iou_ref = metrics_mod.box_iou

    torch.manual_seed(123)
    n_fg = 8
    reg_max = 16
    loss_fn = BboxLoss(reg_max=reg_max)

    g = torch.Generator().manual_seed(7)
    pc = torch.rand(n_fg, 2, generator=g) * 300.0 + 60.0
    pw = torch.rand(n_fg, 2, generator=g) * 40.0 + 24.0
    pred_xyxy_base = torch.cat([pc - pw / 2.0, pc + pw / 2.0], dim=1)
    tc = pc + torch.tensor([18.0, -12.0]) + torch.rand(n_fg, 2, generator=g) * 8.0
    tw = torch.rand(n_fg, 2, generator=g) * 30.0 + 18.0
    target_xyxy = torch.cat([tc - tw / 2.0, tc + tw / 2.0], dim=1)
    anchor_points = torch.zeros(n_fg, 2)
    # 本版本 DFLoss(reg_max) 的 pred_dist 通道数为 4 * reg_max（每个方向 reg_max 个 bin）
    pred_dist_base = torch.rand(n_fg, 4 * reg_max, generator=g)
    target_scores = torch.zeros(n_fg, 4)
    # 逐锚点非均匀权重（各元素不相等，专门捕捉 (N,)/(N,1) 广播成外积求和的错误）
    target_scores[:, 0] = torch.linspace(0.5, 2.0, n_fg)
    target_scores_sum = target_scores.sum()  # 正数，避免除零
    fg_mask = torch.ones(n_fg, dtype=torch.bool)

    def _call(use_wiou: bool):
        pred_bb = pred_xyxy_base.detach().clone().requires_grad_(True)
        pred_dist = pred_dist_base.detach().clone().requires_grad_(True)
        ctx = wiou_context(True) if use_wiou else contextlib.nullcontext()
        with ctx:
            out = loss_fn(
                pred_dist, pred_bb, anchor_points, target_xyxy, target_scores, target_scores_sum, fg_mask
            )
        return out, pred_bb, pred_dist

    for use_wiou in (False, True):
        out, pred_bb, pred_dist = _call(use_wiou)
        loss_iou, loss_dfl = out[0], out[1]
        assert isinstance(loss_iou, torch.Tensor) and loss_iou.ndim == 0, (
            f"loss_iou 应为标量，实际 {loss_iou}"
        )
        assert torch.isfinite(loss_iou).all()
        assert torch.isfinite(loss_iou).all() and float(loss_iou.detach()) >= -1e-6, (
            f"use_wiou={use_wiou}: loss_iou={loss_iou}"
        )
        assert isinstance(loss_dfl, torch.Tensor) and torch.isfinite(loss_dfl).all()
        assert float(loss_dfl.detach()) >= -1e-6

        loss_iou.backward()
        assert pred_bb.grad is not None
        assert torch.isfinite(pred_bb.grad).all()
        assert (pred_bb.grad != 0).any()

        # 精确数值对照：用脱离替换的纯张量公式手工计算期望 loss_iou 并比对
        ref_weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        if use_wiou:
            ref_l = wiou_loss(pred_bb.detach()[fg_mask], target_xyxy[fg_mask])
            expected_loss_iou = (ref_l.unsqueeze(-1) * ref_weight).sum() / target_scores_sum
        else:
            ref_iou = loss_mod.bbox_iou(
                pred_bb.detach()[fg_mask], target_xyxy[fg_mask], xywh=False, CIoU=True
            ).detach()
            expected_loss_iou = ((1.0 - ref_iou) * ref_weight).sum() / target_scores_sum
        assert torch.allclose(
            loss_iou.detach(), expected_loss_iou.detach(), atol=1e-5, rtol=1e-5
        ), f"use_wiou={use_wiou}: loss_iou={float(loss_iou.detach())} vs expected={float(expected_loss_iou.detach())}"

        # DFL 分支单独反传检查 NaN
        out2, pred_bb2, pred_dist2 = _call(use_wiou)
        loss_dfl2 = out2[1]
        if loss_dfl2.requires_grad:
            loss_dfl2.backward()
            assert pred_dist2.grad is not None
            assert torch.isfinite(pred_dist2.grad).all()
            assert (pred_dist2.grad != 0).any()
        else:
            assert float(loss_dfl2.detach()) == 0.0

    assert loss_mod.bbox_iou is orig_bbox_iou
    assert is_wiou_active() is False
    assert metrics_mod.box_iou is box_iou_ref
    # BboxLoss 自身不缓存 bbox_iou；若存在该属性也必须指向原生函数
    if hasattr(loss_fn, "bbox_iou"):
        assert loss_fn.bbox_iou is orig_bbox_iou


# ---------------------------------------------------------------------------
# 7. CBAM checkpoint 新子进程反序列化回读
# ---------------------------------------------------------------------------
def test_cbam_checkpoint_child_process_deserialization(tmp_path):
    import src.modules  # noqa: F401
    from src.modules import CBAM
    from src.train import build_model

    model = build_model(str(CFG_CBAM), weights=None)
    assert model is not None and isinstance(model.model, torch.nn.Module)
    assert sum(1 for mod in model.model.modules() if isinstance(mod, CBAM)) == 3

    pt = tmp_path / "cbam_test.pt"
    saved = False
    save_fn = getattr(model, "save", None)
    if callable(save_fn):
        try:
            save_fn(str(pt))
            saved = pt.is_file() and pt.stat().st_size > 0
        except Exception as e:  # 记录后回退官方结构
            print(f"[model.save 回退] {type(e).__name__}: {e}")
            saved = False
    if not saved:
        ckpt = {
            "model": model.model,
            "epoch": -1,
            "best_fitness": None,
            "optimizer": None,
            "train_args": {},
        }
        torch.save(ckpt, str(pt))
    assert pt.is_file() and pt.stat().st_size > 0

    child_code = "\n".join(
        [
            "import sys",
            "import src.modules  # 注册自定义 CBAM，确保反序列化可找到类",
            "import torch",
            "from ultralytics import YOLO",
            "m = YOLO(sys.argv[1])",
            "assert m.model is not None",
            "m.model.eval()",
            "with torch.no_grad():",
            "    y = m.model(torch.randn(1, 3, 320, 320))",
            "print('CHILD_OK')",
        ]
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"

    proc = subprocess.run(
        [sys.executable, "-c", child_code, str(pt)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="backslashreplace",
        timeout=90,
    )
    if proc.returncode != 0 or "CHILD_OK" not in proc.stdout:
        print("CHILD STDOUT:", proc.stdout)
        print("CHILD STDERR:", proc.stderr)
    assert proc.returncode == 0, f"子进程加载 CBAM checkpoint 失败: {proc.stderr}"
    assert "CHILD_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 8. detector 中文/空格路径、损坏图、缺失权重与三种结果分支
# ---------------------------------------------------------------------------
def test_detector_unicode_paths_bad_image_missing_weights_and_branches(tmp_path):
    from src.category_map import LOW_CONF_MESSAGE, LOW_CONF_THRESHOLD
    from src.detector import (
        STATUS_IMAGE_READ_ERROR,
        STATUS_LOW_CONFIDENCE,
        STATUS_NO_DETECTION,
        STATUS_OK,
        Detector,
        ModelLoadError,
        build_result,
        imread_unicode,
        imwrite_unicode,
    )

    assert STATUS_OK == "ok"
    assert STATUS_LOW_CONFIDENCE == "low_confidence"
    assert STATUS_NO_DETECTION == "no_detection"
    assert STATUS_IMAGE_READ_ERROR == "image_read_error"
    assert ModelLoadError.code == "model_missing"

    d = tmp_path / "中文 目录 测试"
    img = np.random.default_rng(0).integers(0, 255, (96, 128, 3), dtype=np.uint8)
    good_path = d / "垃圾 图片.png"
    assert imwrite_unicode(str(good_path), img) is True
    back = imread_unicode(str(good_path))
    assert back is not None
    assert back.shape == img.shape
    assert np.array_equal(back, img)  # PNG 无损

    assert imread_unicode(str(tmp_path / "不存在.jpg")) is None
    bad_path = d / "坏图.jpg"
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path.write_bytes(b"broken bytes not jpeg")
    assert imread_unicode(str(bad_path)) is None

    # 不调 __init__、不加载权重；坏图/缺图路径绝不碰 self.model
    det = Detector.__new__(Detector)
    for path in (str(bad_path), str(tmp_path / "不存在.jpg")):
        res = det.predict(path)
        assert res["status"] == STATUS_IMAGE_READ_ERROR
        assert res["detections"] == []
        assert res["need_review"] is True
        assert res["annotated"] is None
    # 类型不支持也不崩
    res_bad_type = det.predict(12345)
    assert res_bad_type["status"] == STATUS_IMAGE_READ_ERROR
    assert res_bad_type["need_review"] is True

    with pytest.raises(ModelLoadError):
        Detector(tmp_path / "不存在的权重.pt")

    # build_result 三分支
    res_ok = build_result([{"cls": 1, "conf": 0.88, "bbox": [10, 12, 60, 70]}])
    assert res_ok["status"] == STATUS_OK
    assert res_ok["need_review"] is False
    assert res_ok["annotated"] is None
    assert len(res_ok["detections"]) == 1
    det0 = res_ok["detections"][0]
    assert det0["zh"] == "有害垃圾"
    assert det0["en"] == "hazardous"
    assert det0["cls"] == 1
    assert det0["bbox"] == [10.0, 12.0, 60.0, 70.0]
    assert det0["conf"] == round(0.88, 4)
    assert set(res_ok.keys()) == {"status", "message", "detections", "need_review", "annotated"}

    # 元组输入形式同样支持
    res_tuple = build_result([(0, 0.9, (10, 12, 60, 70))])
    assert res_tuple["status"] == STATUS_OK
    assert res_tuple["detections"][0]["en"] == "recyclable"

    res_low = build_result([{"cls": 0, "conf": 0.22, "bbox": [10, 12, 60, 70]}], image_bgr=img)
    assert res_low["status"] == STATUS_LOW_CONFIDENCE
    assert res_low["need_review"] is True
    assert res_low["message"] == LOW_CONF_MESSAGE
    assert 0.22 < LOW_CONF_THRESHOLD
    low_det = res_low["detections"][0]
    assert low_det["cls"] == 0, "低置信度不得篡改类别为 other"
    assert low_det["en"] == "recyclable"
    assert low_det["zh"] == "可回收物"
    assert res_low["annotated"] is not None
    assert isinstance(res_low["annotated"], np.ndarray)
    assert res_low["annotated"].dtype == np.uint8
    assert res_low["annotated"].shape == img.shape
    assert not np.array_equal(res_low["annotated"], img)

    res_empty = build_result([])
    assert res_empty["status"] == STATUS_NO_DETECTION
    assert res_empty["need_review"] is True
    assert res_empty["detections"] == []
    assert res_empty["annotated"] is None

    # 高置信度带图也能正常生成标注图
    res_ok_img = build_result([{"cls": 2, "conf": 0.77, "bbox": [20, 30, 80, 90]}], image_bgr=img)
    assert res_ok_img["status"] == STATUS_OK
    assert res_ok_img["annotated"] is not None and res_ok_img["annotated"].shape == img.shape
