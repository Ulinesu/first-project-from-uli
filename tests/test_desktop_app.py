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
