"""数据工具薄兼容入口（供 ``python -m src.data_tools check`` 使用）。

不复制业务逻辑，仅转发到 :mod:`src.data_pipeline`；``check`` 是 ``audit`` 的别名。
"""

from __future__ import annotations

import sys

import src.data_pipeline as _pipeline
from src.data_pipeline import (
    MANIFEST_COLUMNS,
    assert_mapping_approved,
    assert_no_leakage,
    audit_dataset,
    clean_boxes_xyxy,
    compute_groups,
    compute_phash,
    convert_dataset,
    export_dataset,
    find_leakage,
    hamming,
    load_mapping,
    read_manifest,
    run_stats,
    split_dataset,
    validate_mapping,
    write_manifest,
)

__all__ = [
    "MANIFEST_COLUMNS",
    "audit_dataset",
    "convert_dataset",
    "split_dataset",
    "export_dataset",
    "run_stats",
    "read_manifest",
    "write_manifest",
    "compute_phash",
    "hamming",
    "compute_groups",
    "find_leakage",
    "assert_no_leakage",
    "load_mapping",
    "validate_mapping",
    "assert_mapping_approved",
    "clean_boxes_xyxy",
    "main",
]


def main(argv=None) -> int:
    """转发到 data_pipeline.main；首参 ``check`` 替换为 ``audit``，并归一化返回码。"""
    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] == "check":
        args[0] = "audit"
    rc = _pipeline.main(args)
    return 0 if rc is None else rc


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
