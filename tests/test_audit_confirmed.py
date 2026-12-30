import csv
import hashlib
import json

import pytest

from tools.campus_pipeline import audit_confirmed as ac


def batch(tmp, name="a", content="0 .5 .5 .4 .4", image=b"one", **overrides):
    folder = tmp / name
    folder.mkdir()
    photo = folder / "private.jpg"
    (folder / "reviewed_labels").mkdir()
    label = folder / "reviewed_labels" / "private.txt"
    photo.write_bytes(image)
    label.write_text(content, encoding="utf8")
    row = dict(image_path=str(photo), label_file=str(label), review_status="confirmed",
               verified_empty="0", sha256=hashlib.sha256(image).hexdigest(),
               n_boxes=str(len(content.splitlines())))
    row.update(overrides)
    with (folder / "campus_confirmed.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    report = dict(total_rows=1, confirmed_rows=int(row["review_status"] == "confirmed"),
                  verified_empty_rows=int(row["verified_empty"] == "1"),
                  pending_rows=int(row["review_status"] == "pending"),
                  rejected_rows=int(row["review_status"] == "rejected"))
    (folder / "campus_confirmed.import_report.json").write_text(json.dumps(report))
    return photo, label


def test_normal_and_duplicate(tmp_path, capsys):
    batch(tmp_path)
    batch(tmp_path, "b")
    assert ac.main(tmp_path) == 0
    output = capsys.readouterr().out
    assert "private" not in output and str(tmp_path) not in output
    r = json.loads(output)
    assert (r["confirmed"], r["duplicates"], r["unique_valid"]) == (2, 1, 1)
    assert r["classes"]["recyclable"] == 2 and r["unique_boxes"] == 1


def test_conflicting_duplicates(tmp_path):
    batch(tmp_path)
    batch(tmp_path, "b", content="1 .5 .5 .4 .4")
    r = ac.audit(tmp_path)
    assert r["errors"] == {"conflicting_duplicate_labels": 1}
    assert r["unique_valid"] == 0


@pytest.mark.parametrize(("overrides", "err"), [
    ({"n_boxes": "2"}, "box_count_mismatch"),
    ({"sha256": "0" * 64}, "sha256_mismatch"),
    ({"review_status": "pending"}, "not_confirmed"),
    ({"content": ""}, "empty_approval_mismatch"),
    ({"content": "4 .5 .5 .2 .2"}, "invalid_yolo"),
    ({"content": "0 nan .5 .2 .2"}, "invalid_yolo"),
    ({"content": "0 .5 .5 0 .2"}, "invalid_yolo"),
    ({"content": "0 .95 .5 .2 .2"}, "invalid_yolo"),
])
def test_invalid(tmp_path, overrides, err):
    batch(tmp_path, **overrides)
    assert ac.audit(tmp_path)["errors"] == {err: 1}
    assert ac.main(tmp_path) != 0


@pytest.mark.parametrize(("idx", "error"), [(0, "missing_image"), (1, "missing_label")])
def test_missing(tmp_path, idx, error):
    batch(tmp_path)[idx].unlink()
    assert ac.audit(tmp_path)["errors"] == {error: 1}


def test_approved_empty(tmp_path):
    batch(tmp_path, content="", verified_empty="1")
    r = ac.audit(tmp_path)
    assert not r["errors"] and r["unique_empty"] == 1 and r["unique_boxes"] == 0



def test_batch_totals_and_privacy(tmp_path, capsys):
    batch(tmp_path, "sensitive_alpha")
    batch(tmp_path, "sensitive_beta")
    f = tmp_path / "sensitive_alpha" / "campus_confirmed.csv"
    lines = f.read_bytes().splitlines(keepends=True)
    f.write_bytes(b"".join(lines + lines[1:]))
    report = f.with_suffix(".import_report.json")
    d = json.loads(report.read_text())
    d.update(total_rows=2, confirmed_rows=2)
    report.write_text(json.dumps(d))
    assert ac.main(tmp_path) == 0
    out = capsys.readouterr().out
    assert "sensitive_" not in out and "private" not in out and str(tmp_path) not in out
    r = json.loads(out)
    assert (r["confirmed"], r["unique_valid"], r["duplicates"], r["unique_boxes"]) == (3, 1, 2, 1)
    assert [(b["batch"], b["confirmed"], b["unique_valid"], b["duplicates"],
             b["boxes"], b["unique_classes"]["recyclable"], b["error_count"])
            for b in r["per_batch"]] == [(1, 2, 1, 1, 2, 1, 0), (2, 1, 1, 0, 1, 1, 0)]


@pytest.mark.parametrize(("case", "error"), [
    ("absent", "missing_import_report"), ("bad_json", "invalid_import_report"),
    ("missing_field", "missing_report_field"), ("empty_count", "report_count_mismatch"),
    ("bool_count", "report_count_mismatch"), ("pending_count", "report_count_mismatch"),
])
def test_report_errors(tmp_path, case, error, capsys):
    batch(tmp_path)
    p = tmp_path / "a" / "campus_confirmed.import_report.json"
    d = json.loads(p.read_text())
    if case == "absent":
        p.unlink()
    elif case == "bad_json":
        p.write_text("{")
    else:
        if case == "missing_field":
            del d["confirmed_rows"]
        elif case == "bool_count":
            d["total_rows"] = True
        elif case == "pending_count":
            d["pending_rows"] = 1
        else:
            d["verified_empty_rows"] = 1
        p.write_text(json.dumps(d))
    assert ac.main(tmp_path) != 0
    r = json.loads(capsys.readouterr().out)
    assert r["errors"] == r["per_batch"][0]["errors"] == {error: 1}


@pytest.mark.parametrize("other", ["draft", "another_batch", "traversal"])
def test_snapshot_provenance(tmp_path, other):
    _, label = batch(tmp_path)
    if other == "another_batch":
        _, bad = batch(tmp_path, "b")
    else:
        draft = label.parent.parent / "draft"
        draft.mkdir()
        bad = draft / label.name
        bad.write_bytes(label.read_bytes())
        if other == "traversal":
            bad = label.parent / ".." / "draft" / label.name
    p = label.parent.parent / "campus_confirmed.csv"
    with p.open(newline="", encoding="utf8") as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["label_file"] = str(bad)
    with p.open("w", newline="", encoding="utf8") as handle:
        w = csv.DictWriter(handle, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    assert ac.audit(tmp_path)["errors"] == {"label_outside_batch_snapshot": 1}
    assert ac.main(tmp_path) != 0
