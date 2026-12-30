"""Read-only audit of confirmed manifests and their image/label snapshots."""
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from . import campus_common as cc

FIELDS = {"image_path", "label_file", "review_status", "sha256", "n_boxes", "verified_empty"}


def boxes_from(path):
    boxes = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5 or fields[0] not in {"0", "1", "2", "3"}:
            raise ValueError("invalid_yolo")
        try:
            x, y, w, h = map(float, fields[1:])
        except ValueError:
            raise ValueError("invalid_yolo") from None
        if not (all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, w, h))
                and w > 0 and h > 0
                and w/2 - 1e-6 <= x <= 1 - w/2 + 1e-6
                and h/2 - 1e-6 <= y <= 1 - h/2 + 1e-6):
            raise ValueError("invalid_yolo")
        boxes.append((int(fields[0]), x, y, w, h))
    return tuple(sorted(boxes))


def validate(row, batch_dir):
    if row.get("review_status") != "confirmed":
        raise ValueError("not_confirmed")
    image = Path(row.get("image_path") or "")
    label = Path(row.get("label_file") or "")
    if not image.is_file():
        raise ValueError("missing_image")
    if not label.is_file():
        raise ValueError("missing_label")
    if label.stem != image.stem or label.suffix.lower() != ".txt":
        raise ValueError("label_pair_mismatch")
    frozen = batch_dir.resolve() / "reviewed_labels"
    if not label.resolve().is_relative_to(frozen):
        raise ValueError("label_outside_batch_snapshot")
    digest = cc.sha256_file(image)
    if digest != (row.get("sha256") or "").strip().lower():
        raise ValueError("sha256_mismatch")
    boxes = boxes_from(label)
    if row.get("verified_empty") not in ({"1"} if not boxes else {"0"}):
        raise ValueError("empty_approval_mismatch")
    if str(len(boxes)) != (row.get("n_boxes") or "").strip():
        raise ValueError("box_count_mismatch")
    return digest, boxes


def report_errors(manifest, rows):
    path = manifest.with_suffix(".import_report.json")
    try:
        report = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return Counter({"missing_import_report": 1})
    except (OSError, ValueError):
        return Counter({"invalid_import_report": 1})
    expected = {
        "total_rows": len(rows),
        "confirmed_rows": sum(r.get("review_status") == "confirmed" for r in rows),
        "verified_empty_rows": sum(r.get("verified_empty") == "1" for r in rows),
        "pending_rows": sum(r.get("review_status") == "pending" for r in rows),
        "rejected_rows": sum(r.get("review_status") == "rejected" for r in rows),
    }
    if not isinstance(report, dict):
        return Counter({"invalid_import_report": 1})
    errors = Counter()
    for field, value in expected.items():
        if field not in report:
            errors["missing_report_field"] += 1
        elif type(report[field]) is not int or report[field] != value:
            errors["report_count_mismatch"] += 1
    return errors


def summarize(records, confirmed, groups, errors):
    raw_counts = Counter()
    unique_counts = Counter()
    valid = empty = unique = unique_empty = 0
    errors = errors.copy()
    for annotations in groups.values():
        valid += len(annotations)
        for boxes in annotations:
            empty += not boxes
            raw_counts.update(box[0] for box in boxes)
        if len(set(annotations)) > 1:
            errors["conflicting_duplicate_labels"] += 1
            continue
        boxes = annotations[0]
        unique += 1
        unique_empty += not boxes
        unique_counts.update(box[0] for box in boxes)

    def classes(counts):
        return {name: counts[i] for i, name in enumerate(cc.CLASSES)}

    return dict(records=records, confirmed=confirmed,
                valid_records=valid, unique_valid=unique, duplicates=valid-len(groups),
                approved_empty=empty, unique_empty=unique_empty,
                boxes=sum(raw_counts.values()), classes=classes(raw_counts),
                unique_boxes=sum(unique_counts.values()), unique_classes=classes(unique_counts),
                error_count=sum(errors.values()), errors=dict(errors))


def _collection_fields(row, batch_name):
    # Extra build prerequisites for the per-batch campus workflow, not the legacy audit.
    errors = Counter()
    if (row.get("source") != "campus"
            or row.get("source_label_origin") not in {"human_manual", "model_prelabel_human_reviewed"}):
        errors["invalid_campus_provenance"] += 1
    if row.get("group_id") != f"campus/{batch_name}":
        errors["batch_group_mismatch"] += 1
    if not re.fullmatch(r"[0-9a-fA-F]{16}", row.get("phash") or ""):
        errors["invalid_phash"] += 1
    if not (row.get("rel_path") or "").strip():
        errors["missing_rel_path"] += 1
    return errors


def audit(root, *, collection=False):
    manifests = sorted(Path(root).glob("*/campus_confirmed.csv"))
    global_errors = Counter()
    global_groups = defaultdict(list)
    batches = []
    first_batch = {}
    repeated_across_batches = set()
    declared_repeats = valid_batch_count = 0
    dates, locations = set(), set()
    if not manifests:
        global_errors["missing_manifests"] += 1
    for ordinal, manifest in enumerate(manifests, 1):
        errors = Counter()
        groups = defaultdict(list)
        rows = []
        try:
            with manifest.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle, strict=True)
                if not FIELDS.issubset(reader.fieldnames or []):
                    errors["manifest_schema"] += 1
                else:
                    rows = list(reader)
                    if not rows:
                        errors["empty_manifest"] += 1
                    errors.update(report_errors(manifest, rows))
        except (OSError, UnicodeError, csv.Error):
            errors["unreadable_manifest"] += 1
        confirmed = sum(row.get("review_status") == "confirmed" for row in rows)
        batch_name = manifest.parent.name
        named = False
        if collection:
            try:
                cc.validate_batch_name(batch_name)
                named = True
            except ValueError:
                errors["invalid_batch_name"] += 1
        for row in rows:
            if collection and row.get("review_status") == "confirmed":
                errors.update(_collection_fields(row, batch_name))
                declared = (row.get("sha256") or "").strip().lower()
                if re.fullmatch(r"[0-9a-f]{64}", declared):
                    if declared in first_batch:
                        declared_repeats += 1
                        if first_batch[declared] != ordinal:
                            repeated_across_batches.add(declared)
                    else:
                        first_batch[declared] = ordinal
            try:
                digest, boxes = validate(row, manifest.parent)
            except (OSError, UnicodeError, RuntimeError):
                errors["unreadable_file"] += 1
                continue
            except ValueError as exc:
                # Never include paths from filesystem errors in public output.
                known = {"not_confirmed", "missing_image", "missing_label",
                         "label_pair_mismatch", "label_outside_batch_snapshot",
                         "sha256_mismatch", "empty_approval_mismatch",
                         "box_count_mismatch", "invalid_yolo"}
                errors[str(exc) if str(exc) in known else "unreadable_file"] += 1
                continue
            groups[digest].append(boxes)
            global_groups[digest].append(boxes)
        if collection and named and groups:
            valid_batch_count += 1
            date, location, _ = batch_name.split("_", 2)
            dates.add(date)
            locations.add(location)
        batches.append(dict(batch=ordinal, **summarize(len(rows), confirmed, groups, errors)))
        global_errors.update(errors)
    overall = summarize(sum(b["records"] for b in batches),
                        sum(b["confirmed"] for b in batches), global_groups, global_errors)
    result = dict(batches=len(batches), per_batch=batches, **overall)
    if collection:
        result["collection"] = dict(
            batches=valid_batch_count, dates=len(dates), locations=len(locations),
            duplicate_records=declared_repeats, cross_batch_digests=len(repeated_across_batches),
        )
    return result


def main(root=None):
    result = audit(cc.resolve_roots()["manifests"] if root is None else root)
    print(json.dumps(result, sort_keys=True))
    return int(bool(result["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
