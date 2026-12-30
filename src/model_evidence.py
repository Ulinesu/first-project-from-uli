"""Read the published Public4 selection record, never checkpoint bytes or training data."""
from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from src.model_catalog import NAMES


REPORT_DIR = Path("docs/results/public4_eval_20261230")
LOCK_FILE = REPORT_DIR / "selection_lock.json"
SUMMARY_FILE = REPORT_DIR / "summary.csv"


@dataclass(frozen=True)
class SplitScore:
    images: int
    map50: float
    map50_95: float


@dataclass(frozen=True)
class ModelEvidence:
    selected_id: str | None = None
    val: SplitScore | None = None
    test: SplitScore | None = None
    problem: str = ""


def _score(value) -> float:
    if isinstance(value, bool):
        raise ValueError("expected a score, not a flag")
    value = float(value)
    if not 0 <= value <= 1:  # rejects NaN and infinities, too
        raise ValueError("invalid score")
    return value


def _selection(root: Path) -> tuple[str, tuple[float, float]]:
    record = json.loads((root / LOCK_FILE).read_text(encoding="utf-8-sig"))
    selected = record["selected_id"]
    candidates = record["rule"]["candidate_ids"]
    eligible = record["eligible_ids"]
    if (not isinstance(selected, str) or selected not in NAMES
            or not isinstance(candidates, list) or not isinstance(eligible, list)
            or selected not in candidates or selected not in eligible
            or record["test_inference_started"] is not False):
        raise ValueError("invalid pre-test selection")
    # Identifies the recorded experiment only; do not hash a local .pt at UI startup.
    if not re.fullmatch(r"[0-9a-fA-F]{64}", record["weights_sha256"][selected]):
        raise ValueError("invalid recorded digest")
    scores = record["val_metrics"][selected]
    return selected, (_score(scores["map50"]), _score(scores["map50_95"]))


def read_model_evidence(root: Path) -> ModelEvidence:
    """The validation lock alone determines the candidate. Test scores never choose it."""
    root = Path(root)
    try:
        selected, reference = _selection(root)
    except FileNotFoundError:
        return ModelEvidence(problem="缺少验证选型记录 selection_lock.json。")
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError):
        return ModelEvidence(problem="验证选型记录 selection_lock.json 无法读取或内容无效。")

    try:
        with (root / SUMMARY_FILE).open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            columns = reader.fieldnames or []
            if any(columns.count(k) != 1 for k in ("model", "split", "images", "mAP50", "mAP50_95")):
                raise ValueError("missing or duplicate column")
            splits = {}
            for row in reader:
                if row["model"] != selected:
                    continue
                split = row["split"]
                if split not in {"val", "test"} or split in splits:
                    raise ValueError("unexpected or duplicate split")
                images = int(row["images"])
                if images < 1:
                    raise ValueError("invalid image count")
                splits[split] = SplitScore(images, _score(row["mAP50"]), _score(row["mAP50_95"]))
        val, test = splits["val"], splits["test"]
        if not all(math.isclose(a, b, abs_tol=1e-6, rel_tol=0)
                   for a, b in zip((val.map50, val.map50_95), reference)):
            return ModelEvidence(selected, problem="summary.csv 与选型记录的验证指标不一致。")
    except FileNotFoundError:
        return ModelEvidence(selected, problem="缺少公开评估汇总 summary.csv。")
    except (OSError, csv.Error, ValueError, TypeError, KeyError, OverflowError):
        return ModelEvidence(selected, problem="summary.csv 无法读取，或缺少有效且唯一的验证 / 测试记录。")
    return ModelEvidence(selected, val, test)
