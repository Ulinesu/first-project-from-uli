"""Desktop app tests: CPU mock/offscreen; never train or open a physical camera."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Qt5Agg")
import csv
import time
import cv2
import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication
from PyQt5.QtTest import QTest
from src.app import MainWindow
from src.category_map import CATEGORY_INFO
from src.inference_worker import InferenceThread, Job, read_color, save_color
from src.model_catalog import ModelEntry, discover_models
from src.records import RecordFilter, Records

@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])

def sample(path):
    im = np.zeros((120, 180, 3), dtype=np.uint8)
    cv2.rectangle(im,(20,20),(100,90),(0,110,220),-1)
    assert save_color(path, im) and read_color(path).shape == im.shape
    return im

class FakeDetector:
    def __init__(self, model, conf, device):
        assert device == "cpu"
    def predict(self, image, conf=None):
        info=CATEGORY_INFO[0]
        drawn=image.copy()
        cv2.rectangle(drawn,(20,20),(100,90),(0,255,0),2)
        return {"status":"ok","message":"mock","need_review":False,"annotated":drawn,
                "detections":[{"cls":0,"en":info["en"],"zh":info["zh"],"conf":.91,
                               "bbox":[20,20,100,90],"advice":info["advice"]}]}

class FakeCapture:
    def __init__(self, source, frames=3, opened=True):
        self.remaining=frames; self.opened=opened; self.released=False
    def isOpened(self):
        return self.opened
    def get(self, key):
        return 120
    def read(self):
        if self.remaining:
            self.remaining-=1
            return True,np.zeros((100,120,3),dtype=np.uint8)
        return False,None
    def release(self):
        self.released=True

def entry(tmp,name="mock"):
    path=tmp/(name+".pt")
    path.write_bytes(b"mock-not-weights")
    return ModelEntry(name,path)

def payload(source_type="image", objects=True):
    return {"created_at":"2026-12-29T12:00:00+08:00","source_type":source_type,
            "source_name":"测试图.png","model_name":"E0","model_path":"model.pt","conf":.25,
            "elapsed_ms":18.5,"frame_index":3 if source_type=="video" else None,
            "result":{"status":"ok" if objects else "no_detection","message":"mock",
                      "need_review":not objects,"detections":[{"cls":0,"conf":.9,"bbox":[0,0,10,10]}] if objects else []}}

def test_sqlite_records_filters_detail_export(tmp_path):
    store=Records(tmp_path/"records.db")
    a=store.save(payload())
    store.save(payload("video",False))
    assert len(store.list_runs())==2 and len(store.details(a))==1
    assert store.statistics()=={"runs":2,"counts":{0:1,1:0,2:0,3:0},"objects":1}
    assert store.statistics(RecordFilter(cls_id=0))["runs"]==1
    assert not store.list_runs(RecordFilter(start_date="2027-01-01"))
    assert len(store.list_runs(RecordFilter(source_type="video")))==1
    dest=tmp_path/"历史.csv"
    assert store.export_csv(dest)==2 and dest.read_bytes().startswith(b"\xef\xbb\xbf")
    with dest.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    assert rows[0]["类别"]=="" and rows[1]["类别"]=="可回收物"
    assert store.export_csv(tmp_path/"category.csv",RecordFilter(cls_id=0))==1

def test_sqlite_reject_invalid_detection(tmp_path):
    store=Records(tmp_path/"records.db")
    bad=payload()
    bad["result"]["detections"][0]["cls"]=9
    with pytest.raises(ValueError): store.save(bad)
    assert not store.list_runs()

def test_discover_only_completed_or_curated(tmp_path):
    weights=tmp_path/"weights"; weights.mkdir()
    for name in ("E0_best.pt","prelabel.pt","yolov8n.pt"): (weights/name).write_bytes(b"checkpoint")
    for name,completed in (("E2_cbam",True),("E4_ghost_cbam",False),("E2_cbam2",True),("C1_yolov5s",True)):
        d=tmp_path/"runs"/"train"/name
        (d/"weights").mkdir(parents=True)
        (d/"weights"/"best.pt").write_bytes(b"checkpoint")
        (d/"args.yaml").write_text("epochs: 2\n",encoding="utf-8")
        (d/"results.csv").write_text("epoch,mAP\n1,.2\n"+("2,.3\n" if completed else ""),encoding="utf-8")
        if completed: (d/"results.png").write_bytes(b"final")
    assert [x.name.split()[0] for x in discover_models(tmp_path)]==["E0","E2"]

def test_worker_batch_compare_mock(tmp_path,qapp):
    one=tmp_path/"校园图.jpg"; two=tmp_path/"第二图.png"
    sample(one); sample(two)
    good=entry(tmp_path,"first"); other=entry(tmp_path,"second")
    loaded=[]
    def factory(path,conf,device):
        loaded.append(path); return FakeDetector(path,conf,device)
    output=[]
    worker=InferenceThread(Job("batch",(good,),(str(one),str(tmp_path/"missing.png"),str(two))),factory)
    worker.result_ready.connect(output.append)
    worker.run()
    assert worker.outcome=="completed" and len(output)==3 and len(loaded)==1
    assert output[1]["result"]["status"]=="image_read_error"
    output.clear()
    compare=InferenceThread(Job("compare",(good,other),(str(one),)),factory)
    compare.result_ready.connect(output.append);compare.run()
    assert compare.outcome=="completed" and [x["side"] for x in output]==["A","B"]
    assert len(loaded)==3

def test_worker_stream_stop_and_release(tmp_path,qapp):
    good=entry(tmp_path);cap=FakeCapture("video",frames=3);output=[]
    worker=InferenceThread(Job("video",(good,),("video.mp4",)),FakeDetector,lambda _:cap)
    worker.result_ready.connect(output.append);worker.run()
    assert worker.outcome=="completed" and cap.released
    assert [x["frame_index"] for x in output]==[1,2,3] and output[0]["fps"]>0
    cap=FakeCapture(0,frames=10)
    worker=InferenceThread(Job("camera",(good,),(0,)),FakeDetector,lambda _:cap)
    worker.result_ready.connect(lambda _:worker.stop());worker.run()
    assert worker.outcome=="stopped" and cap.released and cap.remaining==9
    cap=FakeCapture(0,opened=False);failed=[]
    worker=InferenceThread(Job("camera",(good,),(0,)),FakeDetector,lambda _:cap)
    worker.failed.connect(failed.append);worker.run()
    assert worker.outcome=="failed" and cap.released and "摄像头" in failed[0]

def wait_window(window,qapp,seconds=8):
    until=time.monotonic()+seconds
    while window.worker is not None and time.monotonic()<until:
        qapp.processEvents(); QTest.qWait(15)
    assert window.worker is None
    qapp.processEvents()

def test_full_window_smoke_offscreen(tmp_path,qapp):
    weights=tmp_path/"weights"; weights.mkdir()
    (weights/"E0_best.pt").write_bytes(b"mock"); (weights/"E6_best.pt").write_bytes(b"mock")
    img=tmp_path/"原图.png";sample(img)
    w=MainWindow(repo_root=tmp_path,database=tmp_path/"history.db",detector_factory=FakeDetector,
                 capture_factory=lambda source:FakeCapture(source,frames=3))
    w.show()
    try:
        assert w.pages.count()==5 and w.detection.model.count()==2
        assert w.start_images([img]); wait_window(w,qapp)
        assert w.detection.details.rowCount()==1 and w.detection.save_img_btn.isEnabled()
        assert len(w.store.list_runs())==1
        assert w.start_images([img,img],"batch"); wait_window(w,qapp)
        assert len(w.store.list_runs())==3
        assert w.start_media("video","demo.mp4"); wait_window(w,qapp)
        assert len(w.store.list_runs())==3 and w.detection.snapshot_btn.isEnabled()
        w.save_snapshot(); w.save_snapshot(); assert len(w.store.list_runs())==4
        w.compare.input_path=str(img)
        assert w.start_compare(); wait_window(w,qapp)
        assert w.compare.detail_tables["A"].rowCount()==1 and w.compare.detail_tables["B"].rowCount()==1
        assert len(w.store.list_runs())==4
        w.select_page(1); assert w.history.records.rowCount()==4 and w.history.objects.rowCount()==1
        w.select_page(2); assert "4" in w.statistics.summary.text()
        w.select_page(4); assert w.knowledge.isVisible()
    finally:
        w.close();qapp.processEvents()


def test_worker_real_video_decode_cpu_mock(tmp_path,qapp):
    good=entry(tmp_path)
    path=tmp_path/"sample.avi"
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),12,(160,120))
    if not writer.isOpened():
        pytest.skip("Local OpenCV MJPG encoder is unavailable")
    try:
        for _ in range(3):
            writer.write(np.zeros((120,160,3),dtype=np.uint8))
    finally:
        writer.release()
    results=[]
    failed=[]
    worker=InferenceThread(Job("video",(good,),(str(path),)),FakeDetector)
    worker.result_ready.connect(results.append)
    worker.failed.connect(failed.append)
    worker.run()
    assert worker.outcome=="completed" and not failed
    assert [x["frame_index"] for x in results]==[1,2,3]

def test_no_model_disables_detection_controls(tmp_path,qapp):
    w=MainWindow(repo_root=tmp_path,database=tmp_path/"empty.db",detector_factory=FakeDetector)
    try:
        assert w.detection.model.count()==0
        assert not w.detection.image_btn.isEnabled() and not w.compare.run.isEnabled()
        assert not w.start_images([tmp_path/"no.png"])
    finally:
        w.close()


def test_gpu_selection_respects_tracked_training(tmp_path,qapp,monkeypatch):
    weights=tmp_path/"weights"; weights.mkdir()
    (weights/"E0_best.pt").write_bytes(b"mock")
    monkeypatch.setattr("src.app.tracked_training_active", lambda root:True)
    w=MainWindow(repo_root=tmp_path,database=tmp_path/"gpu_guard.db",detector_factory=FakeDetector)
    try:
        w.detection.device.setCurrentIndex(1)
        assert not w.start_images([tmp_path/"not-opened.png"])
        assert w.worker is None and "训练进程" in w.statusBar().currentMessage()
    finally:
        w.close()


def test_editorial_visual_shell_compact_and_accessible(tmp_path, qapp):
    """Top navigation adapts to width while preserving all five page actions."""
    w = MainWindow(repo_root=tmp_path, database=tmp_path/"visual.db",
                   detector_factory=FakeDetector)
    w.resize(1024, 700)
    w.show()
    qapp.processEvents()
    try:
        assert w.pages.count() == 5
        assert w._nav_compact and w.nav.height() == 64
        assert w.compact_menu.isVisible() and all(not b.isVisible() for b in w.nav_buttons)
        assert all(a.text() and not a.icon().isNull() for a in w.nav_actions)
        w.nav_actions[1].trigger()
        assert w.pages.currentWidget() is w.history
        assert w.nav_buttons[1].isChecked() and w.nav_actions[1].isChecked()
        w.history.date_on.setChecked(True)
        assert w.history.start.isEnabled() and w.history.end.isEnabled()
        w.history.date_on.setChecked(False)
        assert not w.history.start.isEnabled() and not w.history.end.isEnabled()
        w.resize(1320, 830)
        qapp.processEvents()
        assert not w._nav_compact and w.nav.height() == 64
        assert all(b.isVisible() and b.text() for b in w.nav_buttons)
        w.nav_buttons[4].click()
        qapp.processEvents()
        assert w.knowledge._columns == 3
        assert w.knowledge.tips.rowCount() > 0
        assert w.knowledge.tips.textElideMode() == Qt.ElideNone
        w.resize(1024, 700)
        qapp.processEvents()
        assert w.knowledge._columns == 2
    finally:
        w.close()
        qapp.processEvents()


@pytest.mark.parametrize("size", [(1320, 830), (1024, 700)])
def test_editorial_sections_fit_and_remain_interactive(tmp_path, qapp, size):
    from PyQt5.QtCore import QPoint
    from PyQt5.QtWidgets import QLabel
    from src.app import SECTIONS, fill_table, jump_to
    w = MainWindow(repo_root=tmp_path, database=tmp_path / "layout.db",
                   detector_factory=FakeDetector)
    try:
        w.resize(*size)
        w.show()
        for i, (title, _) in enumerate(SECTIONS.items()):
            w.nav_actions[i].trigger()
            qapp.processEvents()
            page = w.pages.currentWidget()
            assert (w.width(), w.height()) == size
            assert w.nav.height() == 64
            assert page.content.width() <= 1200
            assert page.content.width() <= page.scroller.viewport().width()
            if i:
                assert page.findChild(QLabel, "heading").text() == title
            else:
                assert page.hero_title.objectName() == "heroTitle"
                assert page.hero_cta.height() >= 40
        w.nav_actions[0].trigger()
        qapp.processEvents()
        w.detection.hero_cta.click()
        qapp.processEvents()
        scroll = w.detection.scroller
        assert scroll.verticalScrollBar().value() > 0
        point = w.detection.workflow_anchor.mapTo(scroll.viewport(), QPoint(0, 0))
        assert 0 <= point.y() < 60
        assert w.detection.model.height() >= 40
        grid = w.detection.details
        assert grid.empty_message and grid.accessibleDescription() == grid.empty_message
        fill_table(grid, [("可回收物", "90%", "1, 2, 3, 4", "测试夹具")])
        assert not grid.accessibleDescription() and grid.rowCount() == 1
        fill_table(grid, [])
        assert grid.empty_message and grid.accessibleDescription() == grid.empty_message
        assert w.detection.original.mode == w.detection.annotated.mode == "dark"
        assert w.detection.original.rect().height() >= w.detection.original.minimumHeight()
        jump_to(w.detection, w.detection.result_anchor)
        pos = w.detection.result_anchor.mapTo(scroll.viewport(), QPoint(0, 0))
        # Near the end of the page Qt clamps the anchor to the available scroll range.
        assert 0 <= pos.y() < 60 or (scroll.verticalScrollBar().value() == scroll.verticalScrollBar().maximum()
                                    and 0 <= pos.y() < scroll.viewport().height() // 3)
        w.nav_actions[3].trigger()
        qapp.processEvents()
        assert w.compare.evidence_note.isVisible() and w.compare.evidence_note.objectName() == "evidence"
        pos = w.compare.evidence_note.mapTo(w.compare.scroller.viewport(), QPoint(0, 0))
        assert 0 <= pos.y() and pos.y()+w.compare.evidence_note.height() <= w.compare.scroller.viewport().height()
        w.nav_start.click()
        qapp.processEvents()
        assert w.pages.currentWidget() is w.detection and scroll.verticalScrollBar().value() > 0
    finally:
        w.close()
        qapp.processEvents()


# Local-file transport: actual MJPG bytes, per-frame pixel identity and temporary
# SQLite records. No physical camera, real checkpoint, training or user database.
def _video_until(app, predicate, message):
    deadline = time.monotonic() + 8
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        QTest.qWait(3)
    assert predicate(), message


class _FrameDetector:
    def __init__(self, gates):
        self.gates = gates

    def predict(self, image, conf=None):
        # Each fixture frame has a unique grayscale index; deliberately do not
        # infer its identity from OpenCV's cursor nor from the GUI's frame label.
        index = round(float(image.mean()) / 12)
        gate = self.gates.pop(index, None)  # block one chosen in-flight inference
        if gate is not None:
            entered, release = gate
            entered.set()
            assert release.wait(8), "test failed to release controlled inference"
        drawn = image.copy()
        drawn[0:8, 0:8] = (0, 0, 200 + index)
        return {
            "status": "ok", "message": f"marker:{index}", "need_review": False, "annotated": drawn,
            "detections": [{"cls": 0, "en": "recyclable", "zh": "可回收物", "conf": .9,
                            "bbox": [index, 2, index + 12, 24], "advice": "临时夹具"}],
        }


class _ObservedCapture:
    def __init__(self, source, mode, calls):
        import threading
        self.device = cv2.VideoCapture(str(source))
        self.mode, self.calls = mode, calls
        self.released = False
        self.did_seek = False
        self.after_seek_read = False
        self.calls.append(("open", threading.get_ident()))

    def mark(self, op):
        import threading
        self.calls.append((op, threading.get_ident()))

    def isOpened(self):
        return self.device.isOpened()

    def get(self, key):
        self.mark("get")
        if key == cv2.CAP_PROP_FRAME_COUNT and self.mode == "unknown":
            return float("nan")
        value = self.device.get(key)
        if self.mode == "wrong-after" and self.after_seek_read and key == cv2.CAP_PROP_POS_FRAMES:
            return value - 1
        return value

    def set(self, key, value):
        self.mark("seek")
        self.did_seek, self.after_seek_read = True, False
        if self.mode in {"reject", "wrong-before"}:
            self.device.set(key, 2)  # even a failed set can have moved the decoder!
            return self.mode == "wrong-before"
        return self.device.set(key, value)

    def read(self):
        self.mark("read")
        out = self.device.read()
        self.after_seek_read = self.did_seek
        return out

    def release(self):
        self.mark("release")
        self.released = True
        self.device.release()


@pytest.fixture
def video_fixture(tmp_path, qapp):
    from contextlib import contextmanager
    import threading
    path = tmp_path / "transport.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8, (96, 64))
    assert writer.isOpened(), "This test requires a working local OpenCV MJPG encoder"
    try:
        for idx in range(1, 13):
            writer.write(np.full((64, 96, 3), idx * 12, dtype=np.uint8))
    finally:
        writer.release()
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "E0_best.pt").write_bytes(b"synthetic mock model")

    @contextmanager
    def open_window(size=(1320, 830), *, mode="normal", gates=None):
        gates = gates or {}
        cleanup_gates = list(gates.values())
        calls, captures = [], []
        def factory(source):
            cap = _ObservedCapture(source, mode, calls)
            captures.append(cap)
            return cap
        def detector(*_):
            return _FrameDetector(gates)

        w = MainWindow(repo_root=tmp_path, database=tmp_path / "only-test.db",
                       capture_factory=factory, detector_factory=detector)
        try:
            w.resize(*size)
            w.show()
            qapp.processEvents()
            assert w.start_media("video", str(path))
            _video_until(qapp, lambda: w._displayed_video_index() >= 1, "first video frame not displayed")
            yield w, calls, captures
        finally:
            for _, release in cleanup_gates:
                release.set()
            if w.worker is not None:
                w.stop_job()
                wait_window(w, qapp)
            w.close()
            qapp.processEvents()
            assert captures and all(cap.released for cap in captures)
            assert {thread for _, thread in calls}.isdisjoint({threading.get_ident()})
    return open_window


def _shown(window, index):
    page, payload = window.detection, window.last_result
    assert payload["frame_index"] == index and payload["result"]["message"] == f"marker:{index}"
    assert round(float(payload["original"].mean()) / 12) == index
    assert round(page.original._stored.toImage().pixelColor(10, 10).red() / 12) == index
    assert page.annotated._stored.toImage().pixelColor(2, 2).red() == 200 + index
    assert page.details.item(0, 2).text().split(",")[0].strip(" (") == str(index)


@pytest.mark.parametrize("size", [(1320, 830), (1024, 700)])
def test_real_video_pause_scrub_step_snapshot_eof(video_fixture, qapp, size, monkeypatch):
    from datetime import datetime as ActualTime, timedelta, timezone
    from itertools import count
    from src.app import jump_to
    # Make duplicate seek predictions have different timestamps deterministically.
    ticks = count()
    class Clock:
        @staticmethod
        def now():
            return ActualTime(2020, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=next(ticks))
    monkeypatch.setattr("src.inference_worker.datetime", Clock)

    with video_fixture(size) as (w, calls, _):
        d = w.detection
        d.pause_btn.click()
        first = w._displayed_video_index()
        assert d.pause_btn.text() == "继续" and 1 <= first < 9
        assert d.timeline.maximum() == 12 and d.timeline.value() == first
        jump_to(d, d.media_strip)
        qapp.processEvents()
        assert w.size().width() == size[0] and d.media_strip.isVisible()
        view = d.scroller.viewport().rect()
        for ctrl in (d.pause_btn, d.prev_btn, d.timeline, d.next_btn, d.frame_label, d.snapshot_btn):
            assert view.contains(ctrl.mapTo(d.scroller.viewport(), ctrl.rect().center()))
        assert d.timeline.width() >= 100

        def seek(index):
            d.timeline.setSliderDown(True)
            d.timeline.setSliderPosition(index)
            assert not d.snapshot_btn.isEnabled() and not d.save_img_btn.isEnabled()
            d.timeline.setSliderDown(False)
            _video_until(qapp, lambda: w._video_pending is None and w._displayed_video_index() == index,
                         f"seek {index} did not present")
            assert d.pause_btn.text() == "继续" and d.snapshot_btn.isEnabled()
            _shown(w, index)

        seek(8)
        assert "8 / 12" in d.frame_label.text()
        d.snapshot_btn.click()
        run = w.store.list_runs()[0]
        assert run["frame_index"] == 8 and run["message"] == "marker:8"
        assert w.store.details(run["id"])[0]["x1"] == 8
        d.prev_btn.click()
        _video_until(qapp, lambda: w._displayed_video_index() == 7, "prev frame")
        d.next_btn.click()
        _video_until(qapp, lambda: w._displayed_video_index() == 8, "next frame")
        assert w.last_result["created_at"] != run["created_at"]
        d.snapshot_btn.click()
        assert len(w.store.list_runs()) == 1
        seek(1)
        assert not d.prev_btn.isEnabled()
        seek(12)
        assert not d.next_btn.isEnabled()
        d.pause_btn.click()
        wait_window(w, qapp)
        assert "已完成" in d.progress.text() and not d.timeline.isEnabled()
        assert d.snapshot_btn.isEnabled()
        d.snapshot_btn.click()
        assert {r["frame_index"] for r in w.store.list_runs()} == {8, 12}
        assert any(op == "seek" for op, _ in calls)


def test_superseded_prediction_drag_and_exact_resume(video_fixture, qapp):
    from threading import Event
    from PyQt5.QtWidgets import QStyle, QStyleOptionSlider
    gates = {n: (Event(), Event()) for n in (2, 5)}
    second_enter, release_second = gates[2]
    fifth_enter, release_fifth = gates[5]
    with video_fixture(gates=gates) as (w, _, _):
        d = w.detection
        _video_until(qapp, second_enter.is_set, "second inference not in flight")
        _shown(w, 1)
        # Press the real slider handle; unlike tapping a button, this must freeze
        # on press and must not submit a seek for intermediate thumb positions.
        slider = d.timeline
        opt = QStyleOptionSlider()
        slider.initStyleOption(opt)
        handle = slider.style().subControlRect(QStyle.CC_Slider, opt, QStyle.SC_SliderHandle, slider)
        QTest.mousePress(slider, Qt.LeftButton, pos=handle.center())
        assert slider.isSliderDown() and w._video_dragging
        slider.setSliderPosition(4)
        slider.setSliderPosition(5)
        assert w._video_pending is None and w._displayed_video_index() == 1
        assert not d.snapshot_btn.isEnabled()
        w.save_snapshot()
        release_second.set()
        QTest.mouseRelease(slider, Qt.LeftButton, pos=handle.center())
        _video_until(qapp, fifth_enter.is_set, "release did not infer target frame")
        assert w._video_pending == 5 and not d.save_img_btn.isEnabled()
        w.save_snapshot()
        assert not w.store.list_runs()
        # Another command supersedes the still-in-flight prediction for 5.
        d.next_btn.click()
        assert w._video_pending == 6
        release_fifth.set()
        _video_until(qapp, lambda: w._displayed_video_index() == 6, "latest intent not shown")
        _shown(w, 6)
        d.snapshot_btn.click()
        assert [(r["frame_index"], r["message"]) for r in w.store.list_runs()] == [(6, "marker:6")]
        received = []
        def displayed(p):
            if w.last_result is p:
                received.append((p["frame_index"], p["result"]["message"]))
        w.worker.result_ready.connect(displayed)
        d.pause_btn.click()
        wait_window(w, qapp)
        assert received == [(i, f"marker:{i}") for i in range(7, 13)]
        assert len(w.store.list_runs()) == 1


def test_already_queued_video_result_cannot_replace_paused_snapshot(video_fixture, qapp):
    from threading import Event
    entered, release = Event(), Event()
    sent = Event()
    with video_fixture(gates={2: (entered, release)}) as (w, _, _):
        # Direct notification runs in the worker. Block only the test thread until
        # frame two is definitely queued for the GUI, without processing that queue.
        _video_until(qapp, entered.is_set, "second inference never entered")
        def after_emit(payload):
            if payload["frame_index"] == 2:
                sent.set()
        w.worker.result_ready.connect(after_emit, type=Qt.DirectConnection)
        release.set()
        assert sent.wait(5), "worker did not enqueue its result"
        _shown(w, 1)
        w.detection.pause_btn.click()
        assert w._video_paused
        qapp.processEvents()  # deliver the queued, now superseded frame
        _shown(w, 1)
        w.detection.snapshot_btn.click()
        assert [(r["frame_index"], r["message"]) for r in w.store.list_runs()] == [(1, "marker:1")]


@pytest.mark.parametrize("mode", ["unknown", "reject", "wrong-before", "wrong-after"])
def test_unseekable_video_preserves_display_and_linear_resume(video_fixture, qapp, mode):
    with video_fixture(mode=mode) as (w, calls, _):
        d = w.detection
        d.pause_btn.click()
        index = w._displayed_video_index()
        if mode == "unknown":
            assert "/ 未知" in d.frame_label.text() and not d.timeline.isEnabled()
        else:
            d.timeline.setValue(9)
            _video_until(qapp, lambda: "无法精确定位" in d.progress.text(), "no honest seek failure")
            assert not d.timeline.isEnabled() and d.pause_btn.text() == "继续"
            assert any(op == "seek" for op, _ in calls)
        assert not d.prev_btn.isEnabled() and not d.next_btn.isEnabled()
        _shown(w, index)
        d.snapshot_btn.click()
        assert w.store.list_runs()[0]["frame_index"] == index
        shown = []
        def observe(p):
            if w.last_result is p:
                shown.append((p["frame_index"], p["result"]["message"]))
        w.worker.result_ready.connect(observe)
        d.pause_btn.click()
        wait_window(w, qapp)
        assert shown == [(i, f"marker:{i}") for i in range(index + 1, 13)]
        assert len(w.store.list_runs()) == 1


@pytest.mark.parametrize("action", ["stop", "close"])
def test_paused_video_stop_or_close_releases_capture(video_fixture, qapp, action):
    with video_fixture() as (w, _, captures):
        d = w.detection
        d.pause_btn.click()
        assert w._video_paused and not captures[0].released
        if action == "stop":
            d.stop_btn.click()
        else:
            w.close()
        _video_until(qapp, lambda: w.worker is None and all(c.released for c in captures),
                     "paused decoder did not wake and close")
        if action == "close":
            _video_until(qapp, lambda: not w.isVisible(), "deferred close not honored")
        else:
            assert "已停止" in d.progress.text() and not d.pause_btn.isEnabled()
        assert not w.store.list_runs()
