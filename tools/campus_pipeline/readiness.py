"""Read-only preflight for campus collection. No confirmation, split or export."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .audit_confirmed import audit
from .campus_common import CLASSES
from .confirm_batch import build_progress_board


DIMENSIONS = {"images": "唯一图片", "batches": "批次", "dates": "拍摄日期", "locations": "地点"}
LABELS = {"recyclable": "可回收物", "hazardous": "有害垃圾", "kitchen": "厨余垃圾", "other": "其他垃圾"}
EXIT = {"REVIEW_REQUIRED": 0, "DATA_ISSUES": 1, "BELOW_MINIMUM": 3}
DEFAULT_ROOT = Path("datasets/manifests/campus_batches")


def check_collection(root):
    """Summarize frozen evidence. Never return filenames, digests, batch names or rows."""
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError("manifest root unavailable")
    report = audit(root, collection=True)
    board = build_progress_board(root)
    collection = report["collection"]
    counts = {"images": report["unique_valid"], **{k: collection[k] for k in ("batches", "dates", "locations")}}
    coverage = {}
    for key, count in counts.items():
        minimum = board["targets"]["target_min_" + key]
        coverage[key] = {"count": count, "minimum": minimum, "gap": max(0, minimum - count)}

    # No manifests in an existing root is expected before the first batch.
    issues = {key: n for key, n in report["errors"].items() if key != "missing_manifests"}
    missing_labels = board["missing_snapshot_labels"]
    duplicates = collection["duplicate_records"]
    unique_classes = report["unique_classes"]
    missing_classes = [cls for cls in CLASSES if unique_classes[cls] == 0]
    smallest = min(unique_classes.values())
    scarce = [cls for cls in CLASSES if unique_classes[cls] == smallest]
    if issues or missing_labels or duplicates:
        status = "DATA_ISSUES"
    elif any(d["gap"] for d in coverage.values()) or missing_classes:
        status = "BELOW_MINIMUM"
    else:
        status = "REVIEW_REQUIRED"
    return {
        "status": status, "coverage": coverage, "confirmed_records": report["confirmed"],
        "declared_unique_images": board["unique_image_count"], "valid_records": report["valid_records"],
        "boxes_by_valid_record": report["classes"], "boxes_by_unique_image": unique_classes,
        "missing_snapshot_labels": missing_labels, "duplicate_records": duplicates,
        "cross_batch_digests": collection["cross_batch_digests"], "audit_errors": issues,
        "least_represented": scarce, "unrepresented_classes": missing_classes,
        "automatic_release": False,
    }


def _describe(result):
    print("状态：" + {
        "DATA_ISSUES": "数据异常。先复核摘要重复、标注或清单问题，再谈切分。",
        "BELOW_MINIMUM": "采集未达标。按缺口补拍、修框并确认。",
        "REVIEW_REQUIRED": "可进入人工复核。仅数量与结构检查达标，尚未放行。",
    }[result["status"]])
    print(f"已确认记录：{result['confirmed_records']} 行；清单声明的不同非空摘要："
          f"{result['declared_unique_images']}；图像与标签校验有效记录：{result['valid_records']} 行。")
    for key, item in result["coverage"].items():
        print(f"{DIMENSIONS[key]}：{item['count']} / 最低 {item['minimum']}，还差 {item['gap']}。")
    print("图片按校验后的 SHA-256 去重，排除标签冲突的摘要；批次、日期、地点按有有效记录的规范批次名统计。")
    print("类别：按有效记录 / 按唯一有效图片（框数）")
    for cls in CLASSES:
        print(f"  {LABELS[cls]}：{result['boxes_by_valid_record'][cls]} / {result['boxes_by_unique_image'][cls]}")
    print(f"缺失或不可读的标签快照：{result['missing_snapshot_labels']} 行；"
          f"声明摘要重复的额外记录：{result['duplicate_records']} 行，其中跨批重复摘要："
          f"{result['cross_batch_digests']} 种。")
    if result["audit_errors"]:
        print("审计异常（类型:次数）：" + "，".join(
            f"{key}:{n}" for key, n in sorted(result["audit_errors"].items())))
    gaps = [DIMENSIONS[k] for k, v in result["coverage"].items() if v["gap"]]
    if gaps:
        print("优先补足：" + "、".join(gaps) + "；新日期或新地点单独成批，连拍不要拆批。")
    if result["unrepresented_classes"]:
        print("尚无有效框的类别：" + "、".join(LABELS[k] for k in result["unrepresented_classes"]) + "。")
    if len(result["least_represented"]) < len(CLASSES):
        print("优先补拍框数最少的类：" + "、".join(LABELS[k] for k in result["least_represented"]) + "。")
    else:
        print("四类框数相同，按场景补齐四类，不按框数推断标注质量。")
    print("仅提示采集与结构风险；未重新计算 pHash 或检查未来跨集合近重复，也不能证明人工修框质量，不确认、不切分、不导出。")


def main(argv=None):
    parser = argparse.ArgumentParser(description="校园采集与建集前只读检查（不确认、不切分）。")
    parser.add_argument("--manifests-root", type=Path, default=DEFAULT_ROOT, help="按批确认清单根目录")
    parser.add_argument("--json", action="store_true", help="只输出匿名汇总 JSON")
    args = parser.parse_args(argv)
    try:
        result = check_collection(args.manifests_root)
    except (OSError, UnicodeError, csv.Error, RuntimeError, ValueError):
        print("检查未完成：请核对清单根目录、编码及读取权限；未放行。", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    else:
        _describe(result)
    return EXIT[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
