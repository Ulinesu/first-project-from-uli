#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DS B1b：prelabel 草稿准备（单文件）。

职责：
1) 调用 src.prelabel 生成草稿（支持注入 predictor 假模型）；
2) 把草稿标注预填到 review/labels（绝不覆盖用户已改 .txt）；
3) 校验权重锁定 / 图片平铺 / classes.txt / 修框前门禁，可选拉起 LabelImg。

只读写约定目录，不改动其他源码文件。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import campus_common as cc  # noqa: E402
from start_labelimg import launch_labelimg  # noqa: E402


def _check_flat_raw(raw_batch_dir: Path) -> None:
    """硬校验：raw 批次目录必须平铺，子目录内不得再含图片。"""
    nested_hits = []
    for sub in sorted(raw_batch_dir.iterdir()):
        if not sub.is_dir():
            continue
        for f in sub.rglob("*"):
            if f.is_file() and f.suffix.lower() in cc.IMAGE_EXTS:
                nested_hits.append(f)
                if len(nested_hits) >= 5:
                    break
        if len(nested_hits) >= 5:
            break
    if nested_hits:
        samples = "；".join(str(p) for p in nested_hits)
        raise ValueError(
            f"原始批次目录存在嵌套子目录且含图片，会拆散 group_id，必须先平铺后再跑 prelabel："
            f"{raw_batch_dir}；示例：{samples}"
        )


def _select_device(device: str):
    """返回 (effective_device, device_fallback)。"""
    if str(device) == "cpu":
        return "cpu", False
    try:
        import torch  # 延迟导入，避免无 torch 环境直接失败

        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        cuda_ok = False
    if not cuda_ok:
        return "cpu", True
    return str(device), False


def prepare_batch(
    batch: str,
    sandbox_root=None,
    conf: float = cc.CONF_DEFAULT,
    device: str = "0",
    launch_gui: bool = True,
    predictor=None,
    verify_weight: bool = True,
) -> dict:
    """准备一个批次的 prelabel 草稿、预填修框标注并可选拉起 LabelImg。"""
    # 1) 运行时环境 / 批次名校验 / 根目录 / 延迟导入 prelabel
    cc.setup_runtime(include_labelimg=False)
    batch = cc.validate_batch_name(batch)
    roots = cc.resolve_roots(sandbox_root)
    from src.prelabel import run_prelabel, eligible_for_export

    # 2) 权重锁定校验
    if verify_weight:
        cc.assert_weights_locked()
    weights_arg = str(cc.PRELABEL_WEIGHTS)

    # 3) raw 批次目录校验（存在、直接图片、平铺硬校验）
    raw_batch_dir = roots["raw"] / batch
    if not raw_batch_dir.exists() or not raw_batch_dir.is_dir():
        raise FileNotFoundError(
            f"原始批次目录不存在或不是目录：{raw_batch_dir}；请先运行 import_photos 生成平铺图片目录。"
        )
    direct_imgs = sorted(
        [
            p
            for p in raw_batch_dir.iterdir()
            if p.is_file() and p.suffix.lower() in cc.IMAGE_EXTS
        ]
    )
    if not direct_imgs:
        raise ValueError(
            f"原始批次目录下没有直接图片文件（支持 {sorted(cc.IMAGE_EXTS)}）：{raw_batch_dir}；"
            f"请先运行 import_photos 并确认图片已平铺。"
        )
    _check_flat_raw(raw_batch_dir)

    # 4) 设备选择（无 CUDA 时回退 cpu 并标记）
    effective_device, device_fallback = _select_device(device)

    # 5) 草稿目录幂等：sha256 一致且图片仍在则复用，不重跑模型
    prelabel_dir = roots["prelabel"] / batch
    manifest_csv = prelabel_dir / "review_manifest.csv"
    current_shas = {cc.sha256_file(p) for p in direct_imgs}

    reused_draft = False
    if manifest_csv.is_file():
        old_rows = cc.read_manifest_rows(manifest_csv)
        if (
            len(old_rows) > 0
            and {str(r.get("sha256", "")) for r in old_rows} == current_shas
            and all(Path(r.get("image_path", "")).is_file() for r in old_rows)
        ):
            reused_draft = True

    if not reused_draft:
        need_overwrite = bool(prelabel_dir.exists() and any(prelabel_dir.iterdir()))
        run_prelabel(
            images_dir=raw_batch_dir,
            out_dir=prelabel_dir,
            weights=weights_arg,
            conf=float(conf),
            iou=0.45,
            imgsz=640,
            device=effective_device,
            workers=0,
            overwrite=need_overwrite,
            source_tag="campus",
            recursive=True,
            predictor=predictor,
        )

    # 6) 修框目录预填（绝不覆盖用户已改 .txt）
    review_dir = roots["review"] / batch
    cc.write_classes_txt(review_dir)

    rows = cc.read_manifest_rows(manifest_csv)
    copied = 0
    kept = 0
    for r in rows:
        stem = Path(r["image_path"]).stem
        src_txt = prelabel_dir / "labels" / f"{stem}.txt"
        dst_txt = review_dir / "labels" / f"{stem}.txt"
        if dst_txt.exists():
            kept += 1
            continue
        dst_txt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_txt, dst_txt)
        copied += 1

    # 再写一次并校验两处 classes.txt 干净精确
    cc.write_classes_txt(review_dir)
    cc.check_classes_txt(review_dir)

    xml_files = cc.find_xml_files(review_dir)
    if xml_files and launch_gui:
        listed = ", ".join(str(p) for p in xml_files)
        raise ValueError(
            f"修框目录存在 .xml 文件会劫持 LabelImg 标注优先级，拒绝启动 LabelImg；"
            f"请先把这些 .xml 移走后再重试：{listed}"
        )

    # 7) 草稿统计与修框前门禁
    _, gate_stats = eligible_for_export(rows)
    if gate_stats.get("eligible", 0) != 0:
        raise RuntimeError(
            f"草稿清单不应包含 eligible 项，但门禁统计为 {gate_stats}；请检查 prelabel 输出或清单。"
        )

    draft_boxes_by_class = {name: 0 for name in cc.CLASSES}
    draft_boxes_total = 0
    zero_draft_box_stems = []
    for r in rows:
        stem = Path(r["image_path"]).stem
        txt_path = prelabel_dir / "labels" / f"{stem}.txt"
        box_count = 0
        if txt_path.is_file():
            for line in txt_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    cls_id = int(line.split()[0])
                except (ValueError, IndexError):
                    continue
                if 0 <= cls_id < len(cc.CLASSES):
                    draft_boxes_by_class[cc.CLASSES[cls_id]] += 1
                    draft_boxes_total += 1
                    box_count += 1
        if box_count == 0:
            zero_draft_box_stems.append(stem)
    zero_draft_box_stems.sort()

    # 8) 拉起 LabelImg（非阻塞）
    if launch_gui and not xml_files:
        gui_info = launch_labelimg(
            image_dir=prelabel_dir / "images",
            save_dir=review_dir / "labels",
        )
        gui_launched = True
        gui_pid = gui_info["pid"]
    else:
        gui_launched = False
        gui_pid = None

    # 9) 返回汇总
    return {
        "batch": batch,
        "raw_dir": str(raw_batch_dir),
        "prelabel_dir": str(prelabel_dir),
        "review_dir": str(review_dir),
        "reused_draft": bool(reused_draft),
        "device_used": effective_device,
        "device_fallback": device_fallback,
        "conf": float(conf),
        "images_total": len(rows),
        "draft_boxes_total": draft_boxes_total,
        "draft_boxes_by_class": draft_boxes_by_class,
        "zero_draft_box_count": len(zero_draft_box_stems),
        "zero_draft_box_stems": zero_draft_box_stems,
        "review_labels_copied": copied,
        "review_labels_kept": kept,
        "pre_gate_stats": gate_stats,
        "xml_files": xml_files,
        "gui_launched": bool(gui_launched),
        "gui_pid": gui_pid,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="准备 campus 批次 prelabel 草稿并预填修框标注，可选拉起 LabelImg。"
    )
    parser.add_argument("--batch", required=True, help="批次名（由 import_photos 生成的平铺批次）")
    parser.add_argument("--sandbox-root", default=None, help="沙箱根目录（默认使用仓库根）")
    parser.add_argument(
        "--conf", type=float, default=cc.CONF_DEFAULT, help="预标注置信度阈值"
    )
    parser.add_argument("--device", default="0", help="推理设备，如 0 或 cpu（无 CUDA 自动回退 cpu）")
    parser.add_argument("--no-gui", action="store_true", help="不拉起 LabelImg 界面")
    args = parser.parse_args(argv)

    try:
        res = prepare_batch(
            batch=args.batch,
            sandbox_root=args.sandbox_root,
            conf=args.conf,
            device=args.device,
            launch_gui=not args.no_gui,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    print(json.dumps(res, ensure_ascii=False, indent=2))
    print(
        f"批次 {res['batch']}：共 {res['images_total']} 张图，草稿框 {res['draft_boxes_total']} 个"
        f"（0 框 {res['zero_draft_box_count']} 张）。"
    )
    print(
        f"草稿复用={res['reused_draft']}，设备={res['device_used']}（回退={res['device_fallback']}），"
        f"预填复制={res['review_labels_copied']}，保留用户已改={res['review_labels_kept']}。"
    )
    print(
        f"GUI 启动={res['gui_launched']}（pid={res['gui_pid']}）；修框目录：{res['review_dir']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
