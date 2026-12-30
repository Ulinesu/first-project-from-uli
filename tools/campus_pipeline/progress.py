"""Report aggregate campus collection progress without running batch confirmation."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from .confirm_batch import build_progress_board


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.campus_pipeline.progress",
        description="只读查询已确认校园样本的采集进度和类别分布。",
    )
    parser.add_argument(
        "--manifests-root",
        type=Path,
        default=Path("datasets/manifests/campus_batches"),
        help="已确认批次所在的清单根目录",
    )
    args, extras = parser.parse_known_args(argv)
    if extras:
        parser.error("参数无效，请用 --help 查看用法。")

    try:
        if not args.manifests_root.is_dir():
            print("无法查询：清单根目录不存在或不是目录。", file=sys.stderr)
            return 2
        board = build_progress_board(args.manifests_root)
    except (OSError, UnicodeError, csv.Error):
        # Parser/filesystem exceptions may contain private paths or row data.
        print("无法读取清单或标签，请检查权限、编码及 CSV 格式。", file=sys.stderr)
        return 1

    # Explicitly project only aggregates; the board also contains private batch names.
    targets = board["targets"]
    print(f"确认记录：{board['confirmed_rows_total']} 行")
    print(
        f"唯一图片：{board['unique_image_count']} 张"
        f"（目标 {targets['target_min_images']}-{targets['target_max_images']} 张，"
        f"距最低目标还差 {board['remaining_to_min_images']} 张）"
    )
    for title, count, target in (
        ("批次", "batch_count", "batches"),
        ("拍摄日期", "distinct_dates_count", "dates"),
        ("拍摄地点", "distinct_locations_count", "locations"),
    ):
        print(f"{title}：{board[count]}（目标 {targets['target_min_' + target]}-"
              f"{targets['target_max_' + target]}）")
    print("四类框数（按确认记录统计，重复图片不去重）：")
    for key, title in (
        ("recyclable", "可回收物"), ("hazardous", "有害垃圾"),
        ("kitchen", "厨余垃圾"), ("other", "其他垃圾"),
    ):
        print(f"  {title}：{board['boxes_by_class'][key]}")
    print(f"缺失标签：{board['missing_snapshot_labels']} 条记录")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
