"""Discover only locally available four-class inference checkpoints."""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelEntry:
    name: str
    path: Path
    experiment_id: str | None = None  # Catalog identity, not verification of local weight bytes.


RUN_DIRS = {"E0_yolov8n","E1_ghost","E2_cbam","E3_wiou","E4_ghost_cbam","E5_cbam_wiou","E6_improved","E6_final"}

NAMES = {
    "E0": "E0 · YOLOv8n 基线",
    "E1": "E1 · Ghost",
    "E2": "E2 · CBAM",
    "E3": "E3 · WIoU",
    "E4": "E4 · Ghost + CBAM",
    "E5": "E5 · CBAM + WIoU",
    "E6": "E6 · 最终模型",
}


def _finished_run(directory: Path) -> bool:
    """A final graph and complete CSV guard against selecting a live checkpoint."""
    weights = directory / "weights" / "best.pt"
    args = directory / "args.yaml"
    csv_path = directory / "results.csv"
    try:
        if not weights.is_file() or not weights.stat().st_size or not (directory / "results.png").is_file():
            return False
        match = re.search(r"(?m)^epochs:\s*(\d+)\s*$", args.read_text(encoding="utf-8-sig"))
        if not match:
            return False
        expected = int(match.group(1))
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            epochs = [int(float(row["epoch"])) for row in csv.DictReader(f)]
        return epochs == list(range(1, expected + 1))
    except (OSError, ValueError, KeyError):
        return False


def discover_models(root: str | Path) -> list[ModelEntry]:
    root = Path(root).resolve()
    found: dict[str, Path] = {}
    for key in NAMES:
        weight = root / "weights" / f"{key}_best.pt"
        if weight.is_file() and weight.stat().st_size > 0:
            found[key] = weight
    for base in (root / "runs" / "train", root / "runs" / "detect" / "runs" / "train"):
        if not base.is_dir():
            continue
        for path in sorted(base.iterdir()):
            match = re.fullmatch(r"(E[0-6])_[A-Za-z0-9_]+", path.name)
            if not path.is_dir() or not match or path.name not in RUN_DIRS:
                continue
            key = match.group(1)
            if key not in found and _finished_run(path):
                found[key] = path / "weights" / "best.pt"
    # Excludes prelabel, raw COCO weights, old archives, legacy YOLOv5 (C1),
    # partial live training checkpoints and automatically numbered reruns.
    # Users may explicitly browse other compatible four-class YOLOv8 weights.
    return [ModelEntry(NAMES[key], found[key], key) for key in NAMES if key in found]


def tracked_training_active(root: str | Path) -> bool:
    """Read existing project's sequential-run status; no process is modified."""
    import psutil
    directory = Path(root) / ".cache" / "train_logs"
    records = [directory / "phase2_seq_status.json"]
    records.extend(directory.glob("resume_chain_*.status.json"))
    for file in records:
        try:
            value = json.loads(file.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        ids = []
        for job in value.get("jobs", []):
            if job.get("status") == "running":
                ids.append(job.get("pid"))
        if value.get("phase") in {"E2_resume", "phase2_sequence"}:
            ids.append(value.get("child_pid"))
        for pid in ids:
            if not isinstance(pid, int):
                continue
            try:
                process = psutil.Process(pid)
                if process.is_running() and process.name().lower().startswith("python"):
                    return True
            except psutil.AccessDenied:
                return True  # if a reported live training PID can't be inspected, keep GPU free
            except psutil.NoSuchProcess:
                continue
    return False
