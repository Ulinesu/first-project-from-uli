"""Isolated selection/evidence tests; only temporary reports and dummy weights."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.model_evidence import LOCK_FILE, SUMMARY_FILE, read_model_evidence


VAL = "E0,val,9,0.70,0.45\n"
TEST = "E0,test,4,0.55,0.35\n"
HEADER = "model,split,images,mAP50,mAP50_95\n"


@pytest.fixture
def reports(tmp_path):
    lock = {
        "selected_id": "E0", "eligible_ids": ["E0"], "rule": {"candidate_ids": ["E0", "E3"]},
        "test_inference_started": False, "weights_sha256": {"E0": "a" * 64},
        "val_metrics": {"E0": {"map50": 0.70, "map50_95": 0.45}},
    }
    (tmp_path / LOCK_FILE).parent.mkdir(parents=True)
    (tmp_path / LOCK_FILE).write_text(json.dumps(lock), encoding="utf-8")
    # A higher test score for a competitor must not change the selected model.
    (tmp_path / SUMMARY_FILE).write_text(HEADER + VAL + TEST + "E3,test,4,.99,.98\n", encoding="utf-8")
    return lock


def test_reads_only_published_aggregates(tmp_path, reports, monkeypatch):
    opened = []
    original = Path.open

    def read_report(path, mode="r", *args, **kwargs):
        assert mode == "r" and path in (tmp_path / LOCK_FILE, tmp_path / SUMMARY_FILE)
        opened.append(path)
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", read_report)
    e = read_model_evidence(tmp_path)
    assert opened == [tmp_path / LOCK_FILE, tmp_path / SUMMARY_FILE]
    assert e.selected_id == "E0" and not e.problem
    assert (e.val.images, e.val.map50, e.val.map50_95) == (9, 0.70, 0.45)
    assert (e.test.images, e.test.map50, e.test.map50_95) == (4, 0.55, 0.35)


@pytest.mark.parametrize("replacement", [
    None, "{", "[]", {"selected_id": "unknown"}, {"eligible_ids": []},
    {"test_inference_started": True}, {"weights_sha256": {"E0": "not-a-digest"}},
    {"val_metrics": {"E0": {"map50": float("nan"), "map50_95": 0.45}}},
])
def test_bad_lock_never_falls_back_to_test_ranking(tmp_path, reports, replacement):
    path = tmp_path / LOCK_FILE
    if replacement is None:
        path.unlink()
    elif isinstance(replacement, str):
        path.write_text(replacement, encoding="utf-8")
    else:
        path.write_text(json.dumps({**reports, **replacement}), encoding="utf-8")
    e = read_model_evidence(tmp_path)
    assert e.selected_id is None and e.val is None and e.test is None
    assert "selection_lock.json" in e.problem


@pytest.mark.parametrize("rows", [
    None, VAL, VAL + VAL + TEST, VAL + "E0,test,4,inf,.35\n",
    "E0,val,9,.70,.19\n" + TEST, VAL + "E0,test,0,0.50,.40\n",
])
def test_incomplete_or_conflicting_summary_never_shows_figures(tmp_path, reports, rows):
    path = tmp_path / SUMMARY_FILE
    if rows is None:
        path.unlink()
    else:
        path.write_text(HEADER + rows, encoding="utf-8")
    e = read_model_evidence(tmp_path)
    assert e.selected_id == "E0"  # independently attested by the lock
    assert e.val is None and e.test is None and "summary.csv" in e.problem


@pytest.fixture
def qt_app():
    from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def weight(root, relative):
    path = root / relative
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"fixture, not a real weight")
    return path


def test_app_entry_uses_selection_not_catalog_order(tmp_path, reports, qt_app, monkeypatch):
    """Run the real GUI main/event loop with an isolated repository and database."""
    from PyQt5.QtCore import QTimer
    from src import app
    from src.model_catalog import discover_models

    e0 = weight(tmp_path, "weights/E0_best.pt")
    other = weight(tmp_path, "weights/E3_best.pt")
    # Both weights are discoverable; leave E0 last to exercise explicit preference.
    monkeypatch.setattr(app, "discover_models", lambda root: list(reversed(discover_models(root))))
    real_window = app.MainWindow
    seen = {}
    errors = []

    def inspect(w):
        try:
            w.resize(1024, 700)
            w.nav_buttons[3].click()
            qt_app.processEvents()
            a, b = w.compare.model_a, w.compare.model_b
            seen["initial"] = (w.detection.model.currentData().path, a.currentData().path, b.currentData().path)
            seen["card"] = w.compare.evidence_note.text()
            seen["source"] = w.compare.evidence_note.toolTip()
            seen["visible"] = w.compare.evidence_note.isVisible() and w.pages.count() == 5
            from PyQt5.QtCore import QPoint
            r = w.compare.evidence_note.mapTo(w.compare.scroller.viewport(), QPoint(0, 0))
            seen["fits"] = (r.y() >= 0 and r.y()+w.compare.evidence_note.height() <= w.compare.scroller.viewport().height()
                            and w.width() <= 1024 and w.height() <= 700)
            for combo, index in ((w.detection.model, 0), (a, 0), (b, 1)):
                combo.setCurrentIndex(index)
            w.refresh_models()
            seen["after"] = (w.detection.model.currentData().path, a.currentData().path, b.currentData().path)
            seen["actual"] = w.detection.model_note.text()
            seen["card_after"] = w.compare.evidence_note.text()
        except Exception as error:  # pass Qt callback exceptions to pytest
            errors.append(error)
        finally:
            w.close()
            qt_app.quit()

    def make_window(**kwargs):
        w = real_window(repo_root=tmp_path, **kwargs)
        QTimer.singleShot(0, lambda: inspect(w))
        return w

    monkeypatch.setattr(app, "MainWindow", make_window)
    assert app.main(["--db", str(tmp_path / "demo.db")]) == 0
    assert not errors, errors
    assert seen["initial"] == (e0, e0, other) and seen["after"] == (other, other, e0)
    assert seen["visible"] and seen["fits"] and seen["card_after"] == seen["card"]
    assert all(text in seen["card"] for text in (
        "部署候选 E0", "验证集 9 张：70.00% / 45.00%", "测试集 4 张：55.00% / 35.00%", "不是校园实拍精度",
    ))
    assert all(p.as_posix() in seen["source"] for p in (LOCK_FILE, SUMMARY_FILE))
    assert all(text in seen["actual"] for text in ("部署候选：E0", "本次选择：E3", other.name, "哈希未核验"))


def test_missing_candidate_manual_override_and_stale_evidence(tmp_path, reports, qt_app, monkeypatch):
    from PyQt5.QtTest import QTest
    from src import app

    other = weight(tmp_path, "weights/E3_best.pt")
    manual = weight(tmp_path, "manual/E0_best.pt")  # same filename, unverified contents
    loaded = []
    def factory(path, conf, device):
        loaded.append((path, device))
        return SimpleNamespace(predict=lambda image, conf: {
            "status": "no_detection", "message": "fixture", "detections": [],
            "need_review": False, "annotated": image,
        })
    w = app.MainWindow(repo_root=tmp_path, database=tmp_path / "stale.db", detector_factory=factory)
    try:
        assert "未发现 E0" in w.detection.model_note.text() and w.detection.model.currentData() is None
        assert not w.detection.image_btn.isEnabled() and w.detection.model.itemData(0).path == other
        monkeypatch.setattr(app.QFileDialog, "getOpenFileName", lambda *a: (str(manual), ""))
        w.pick_model()
        w.refresh_models()
        assert w.detection.model.currentData().experiment_id is None and w.detection.model.currentData().path == manual
        assert "手选文件" in w.detection.model_note.text() and "未发现 E0" in w.detection.model_note.text()
        assert w.detection.image_btn.isEnabled()
        image = tmp_path / "one.ppm"
        image.write_bytes(b"P6\n2 2\n255\n" + b"\x00\x80\xff" * 4)
        assert w.start_images([image])
        from time import monotonic
        until = monotonic() + 8
        while w.worker is not None and monotonic() < until:
            QTest.qWait(15)
        assert w.worker is None and loaded == [(manual, "cpu")]
        assert w.last_result and w.last_result["model_path"] == str(manual)
        assert w.last_result["result"]["status"] == "no_detection" and len(w.store.list_runs()) == 1
        (tmp_path / SUMMARY_FILE).unlink()
        w.refresh_models()
        assert "未显示正式指标" in w.compare.evidence_note.text() and "%" not in w.compare.evidence_note.text()
        assert "部署候选 E0" in w.compare.evidence_note.text()
        (tmp_path / LOCK_FILE).unlink()
        w.refresh_models()
        assert "正式候选未确认" in w.detection.model_note.text() and "部署候选 E0" not in w.compare.evidence_note.text()
        assert w.detection.model.currentData().path == manual
    finally:
        w.close()
        qt_app.processEvents()
