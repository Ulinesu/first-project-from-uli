"""批次人工确认门禁、粘性排除与进度看板。

本模块只负责 ``confirm_batch`` 相关编排：读取预标注 ``review_manifest.csv``，
校验 LabelImg 修框目录（classes.txt 与禁止混入 PascalVOC .xml），在调用
``src.prelabel.import_review`` 前硬前置检查缺失标签/图片，确认产物通过
``eligible_for_export`` 全量门禁后才写入粘性排除状态 ``state.json``。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import campus_common as cc

__all__ = [
    "normalize_stem_set",
    "confirm_batch",
    "build_progress_board",
    "main",
]

_TARGETS = {
    "target_min_images": 800,
    "target_max_images": 1500,
    "target_min_batches": 15,
    "target_max_batches": 20,
    "target_min_dates": 8,
    "target_max_dates": 10,
    "target_min_locations": 6,
    "target_max_locations": 8,
}

_REJECTED_STAT_KEYS = (
    "rejected_not_confirmed",
    "rejected_label_origin",
    "rejected_huawei_non_train",
    "rejected_missing_label",
    "rejected_invalid_label",
)


def normalize_stem_set(items, valid_stems: set[str]) -> set[str]:
    """把用户输入的 stem/文件名归一化为 stem 集合，并拒绝未知 stem。

    支持带扩展名的文件名（如 ``a.jpg``），也支持含空格/中文的路径。
    空字符串会被跳过；任何归一化后不在 ``valid_stems`` 内的 stem 都会抛
    ``ValueError``，避免用户拼写错误被静默忽略。
    """
    if items is None:
        return set()
    if isinstance(items, str):
        items = [items]

    stems: set[str] = set()
    for x in items:
        if x is None:
            continue
        s = str(x).strip()
        if not s:
            continue
        stem = Path(s).stem
        if not stem:
            continue
        stems.add(stem)

    unknown = sorted(stems - set(valid_stems))
    if unknown:
        raise ValueError(
            f"未知的图片 stem：{unknown}（共 {len(unknown)} 个）；"
            "可能是拼写错误，或这些图片不在该批次清单中，请核对后重试"
        )
    return stems


def build_progress_board(manifests_root) -> dict:
    """汇总确认根目录下所有子批次的 ``campus_confirmed.csv`` 进度看板。"""
    root = Path(manifests_root)
    confirmed_rows_total = 0
    unique_shas: set[str] = set()
    batches: list[str] = []
    dates: set[str] = set()
    locations: set[str] = set()
    boxes_by_class = {cls: 0 for cls in cc.CLASSES}
    missing_snapshot_labels = 0

    for manifest_path in sorted(root.glob("*/campus_confirmed.csv")):
        if not manifest_path.is_file():
            continue
        try:
            if manifest_path.stat().st_size <= 0:
                continue
        except OSError:
            continue

        batch_name = manifest_path.parent.name
        batches.append(batch_name)
        parts = batch_name.split("_")
        if parts and len(parts[0]) == 8 and parts[0].isdigit():
            dates.add(parts[0])
            if len(parts) > 1 and parts[1].strip():
                locations.add(parts[1])

        rows = cc.read_manifest_rows(manifest_path)
        confirmed_rows_total += len(rows)

        for row in rows:
            sha = row.get("sha256")
            if sha is not None:
                sha_str = str(sha).strip().lower()
                if sha_str:
                    unique_shas.add(sha_str)

            label_file = row.get("label_file")
            label_str = "" if label_file is None else str(label_file).strip()
            if not label_str:
                missing_snapshot_labels += 1
                continue
            label_path = Path(label_str)
            if not label_path.is_file():
                missing_snapshot_labels += 1
                continue
            try:
                text = label_path.read_text(encoding="utf-8-sig")
            except OSError:
                missing_snapshot_labels += 1
                continue

            for raw in text.splitlines():
                line = raw.strip()
                if not line:
                    continue
                tokens = line.split()
                if not tokens:
                    continue
                try:
                    cls = int(tokens[0])
                except (TypeError, ValueError):
                    continue
                if 0 <= cls < len(cc.CLASSES):
                    boxes_by_class[cc.CLASSES[cls]] += 1

    unique_image_count = len(unique_shas)
    batches = sorted(batches)
    weakest_classes = sorted(boxes_by_class, key=lambda cls: boxes_by_class[cls])
    return {
        "confirmed_rows_total": confirmed_rows_total,
        "unique_image_count": unique_image_count,
        "batch_count": len(batches),
        "batches": batches,
        "distinct_dates_count": len(dates),
        "distinct_locations_count": len(locations),
        "boxes_by_class": boxes_by_class,
        "weakest_classes": weakest_classes,
        "missing_snapshot_labels": missing_snapshot_labels,
        "targets": dict(_TARGETS),
        "remaining_to_min_images": max(0, _TARGETS["target_min_images"] - unique_image_count),
    }


def _load_old_excluded(state_path: Path) -> set[str]:
    if not state_path.is_file():
        return set()
    try:
        raw = state_path.read_text(encoding="utf-8")
        state = json.loads(raw)
    except Exception as e:  # noqa: BLE001 损坏状态必须拒绝而非静默清空
        raise ValueError(
            f"状态文件损坏，无法读取历史排除名单：{state_path}（{e}）"
        ) from e
    if not isinstance(state, dict):
        raise ValueError(
            f"状态文件内容不是 JSON 对象，拒绝静默清空历史排除名单：{state_path}"
        )
    raw_excluded = state.get("excluded_stems", []) or []
    if not isinstance(raw_excluded, list) or any(
        not isinstance(item, str) for item in raw_excluded
    ):
        raise ValueError(
            f"状态文件 excluded_stems 字段损坏，拒绝静默清空历史排除名单：{state_path}"
        )
    return set(raw_excluded)


def confirm_batch(
    batch: str,
    exclude_stems=None,
    unexclude_stems=None,
    confirmed_by: str = cc.CONFIRMED_BY_DEFAULT,
    sandbox_root=None,
) -> dict:
    """确认指定批次，生成 ``campus_confirmed.csv`` 并维护粘性排除状态。"""
    cc.setup_runtime()
    batch = cc.validate_batch_name(batch)
    roots = cc.resolve_roots(sandbox_root)

    review_dir = roots["review"] / batch
    src_manifest = roots["prelabel"] / batch / "review_manifest.csv"
    if not src_manifest.is_file():
        raise FileNotFoundError(
            f"批次源清单不存在：{src_manifest}；请先运行 prepare_batch 生成该批次的 "
            "review_manifest.csv 后再确认"
        )
    batch_out_dir = roots["manifests"] / batch
    out_manifest = batch_out_dir / "campus_confirmed.csv"
    state_path = batch_out_dir / cc.STATE_FILENAME

    all_rows = cc.read_manifest_rows(src_manifest)
    if not all_rows:
        raise ValueError(f"批次源清单为空：{src_manifest}")

    seen_stems: set[str] = set()
    duplicate_stems: set[str] = set()
    for row in all_rows:
        raw_image_path = (row.get("image_path") or "").strip()
        if not raw_image_path:
            raise ValueError(f"批次源清单存在 image_path 为空的行：{src_manifest}")
        stem = Path(raw_image_path).stem
        if stem in seen_stems:
            duplicate_stems.add(stem)
        seen_stems.add(stem)
    if duplicate_stems:
        raise ValueError(
            f"批次源清单 image_path 的 stem 不唯一：{sorted(duplicate_stems)}；"
            "无法与 LabelImg 的 <stem>.txt 一一对应"
        )
    valid_stems = seen_stems

    cc.check_classes_txt(review_dir)
    xml_files = cc.find_xml_files(review_dir)
    if xml_files:
        xml_names = ", ".join(str(x) for x in xml_files)
        raise ValueError(
            f"修框目录中检测到 PascalVOC .xml 文件：{xml_names}；"
            "禁止混入 .xml 污染人工确认，请移出后重试"
        )

    old_excluded = _load_old_excluded(state_path)
    ex_arg = normalize_stem_set(exclude_stems or [], valid_stems)
    unex_arg = normalize_stem_set(unexclude_stems or [], valid_stems)
    conflicts = sorted(ex_arg & unex_arg)
    if conflicts:
        raise ValueError(
            f"同一 stem 同时出现在 --exclude-stems 与 --unexclude-stems 中，"
            f"选项矛盾：{conflicts}"
        )
    new_excluded = (old_excluded | ex_arg) - unex_arg

    active_rows = [
        row
        for row in all_rows
        if Path((row.get("image_path") or "").strip()).stem not in new_excluded
    ]
    if not active_rows:
        raise ValueError(
            "按当前排除名单过滤后，本批没有任何可确认图片；请检查排除名单"
        )

    missing_label_stems: list[str] = []
    missing_image_stems: list[str] = []
    for row in active_rows:
        image_raw = (row.get("image_path") or "").strip()
        stem = Path(image_raw).stem
        label_path = review_dir / "labels" / f"{stem}.txt"
        if not label_path.is_file():
            missing_label_stems.append(stem)

        image_path = Path(image_raw)
        fallback_image = review_dir / "images" / image_path.name
        if not image_path.is_file() and not fallback_image.is_file():
            missing_image_stems.append(stem)

    if missing_label_stems or missing_image_stems:
        missing_label_stems = sorted(set(missing_label_stems))
        missing_image_stems = sorted(set(missing_image_stems))
        details: list[str] = []
        if missing_label_stems:
            details.append(
                f"缺失人工修框标签（review_dir/labels/<stem>.txt）的 stem："
                f"{missing_label_stems}"
            )
        if missing_image_stems:
            details.append(f"缺失图片文件的 stem：{missing_image_stems}")
        raise ValueError(
            "确认前置校验失败：" + "；".join(details) + "。"
            "请在 LabelImg 中打开这些图片人工查看并按 Ctrl+S 保存后重试，"
            "或在确认时通过 --exclude-stems 显式排除这些未审图片；"
            "本次未写入任何确认清单或状态"
        )

    batch_out_dir.mkdir(parents=True, exist_ok=True)
    input_csv = batch_out_dir / "confirm_input_manifest.csv"
    cc.write_manifest_rows(
        input_csv, active_rows, fieldnames=list(all_rows[0].keys())
    )

    # 延迟导入：顶部 cc.setup_runtime() 已确保仓库根目录可导入。
    from src.prelabel import eligible_for_export, import_review

    report = import_review(
        review_dir,
        input_csv,
        out_manifest,
        mark_confirmed=True,
        confirmed_by=confirmed_by,
        labels_subdir="labels",
    )
    confirmed_rows_out = cc.read_manifest_rows(out_manifest)
    eligible_rows, gate_stats = eligible_for_export(confirmed_rows_out)

    rejected_keys = {
        key: value
        for key, value in gate_stats.items()
        if str(key).startswith("rejected_") and value != 0
    }
    gate_passed = (
        gate_stats.get("eligible")
        == gate_stats.get("total")
        == len(confirmed_rows_out)
        and len(confirmed_rows_out) == len(active_rows)
        and all(gate_stats.get(key) == 0 for key in _REJECTED_STAT_KEYS)
        and not rejected_keys
    )
    if not gate_passed:
        raise RuntimeError(
            "确认门禁校验失败：确认产物未全部通过导出资格检查。"
            f"期望确认行数={len(active_rows)}，实际确认清单行数="
            f"{len(confirmed_rows_out)}；gate_stats="
            f"{json.dumps(gate_stats, ensure_ascii=False)}；"
            f"非零拒绝项={json.dumps(rejected_keys, ensure_ascii=False)}"
        )

    state_payload = {
        "batch": batch,
        "excluded_stems": sorted(new_excluded),
        "confirmed_rows_last": len(confirmed_rows_out),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    state_path.write_text(
        json.dumps(state_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    progress = build_progress_board(roots["manifests"])
    return {
        "batch": batch,
        "out_manifest": str(out_manifest),
        "rows_in_source_manifest": len(all_rows),
        "confirmed_rows": len(confirmed_rows_out),
        "skipped_from_source_count": len(all_rows) - len(confirmed_rows_out),
        "excluded_total_stems": sorted(new_excluded),
        "import_report": report,
        "gate_stats": gate_stats,
        "state_path": str(state_path),
        "progress": progress,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="confirm_batch.py",
        description="批次人工确认门禁、粘性排除与进度看板",
    )
    parser.add_argument("--batch", required=True, help="批次名，例如 20260101_canteen_01")
    parser.add_argument(
        "--exclude-stems",
        nargs="*",
        default=None,
        help="要显式排除出本批确认的图片 stem/文件名（空格分隔）",
    )
    parser.add_argument(
        "--unexclude-stems",
        nargs="*",
        default=None,
        help="从历史粘性排除名单中解除排除的图片 stem/文件名（空格分隔）",
    )
    parser.add_argument(
        "--confirmed-by",
        default=cc.CONFIRMED_BY_DEFAULT,
        help="确认人署名",
    )
    parser.add_argument(
        "--sandbox-root",
        default=None,
        help="可选沙箱根目录（默认使用项目运行根）",
    )
    return parser


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        result = confirm_batch(
            batch=args.batch,
            exclude_stems=args.exclude_stems,
            unexclude_stems=args.unexclude_stems,
            confirmed_by=args.confirmed_by,
            sandbox_root=args.sandbox_root,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        print(f"错误：{e}", file=sys.stderr)
        return 2

    print(json.dumps(result, ensure_ascii=False, indent=2))
    progress = result["progress"]
    boxes = progress["boxes_by_class"]
    boxes_text = ", ".join(f"{cls}={boxes[cls]}" for cls in cc.CLASSES)
    weakest_text = ", ".join(progress["weakest_classes"])
    print(
        f"本批确认 {result['confirmed_rows']} 张；"
        f"本批跳过 {result['skipped_from_source_count']} 张；"
        f"累计排除 stem 数 {len(result['excluded_total_stems'])} 个；"
        f"累计确认 {progress['confirmed_rows_total']} 张"
        f"（去重图数 {progress['unique_image_count']}），"
        f"{progress['batch_count']} 个批次，"
        f"{progress['distinct_dates_count']} 个拍摄日期，"
        f"{progress['distinct_locations_count']} 个拍摄地点；"
        f"四类框数：{boxes_text}；"
        f"最缺类别（由少到多）：{weakest_text}；"
        f"按去重图数计算，距离 {progress['targets']['target_min_images']} 张目标还差 {progress['remaining_to_min_images']} 张。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
