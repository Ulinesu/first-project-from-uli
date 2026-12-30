"""Qt background inference jobs. Train/data pipelines remain separate."""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

from src.category_map import CLASS_NAMES_EN
from src.model_catalog import ModelEntry


def read_color(path: str | Path):
    """Read Windows Unicode/space filenames without requiring torch at import."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except (OSError, ValueError, cv2.error):
        return None


def save_color(path: str | Path, frame: np.ndarray) -> bool:
    try:
        p = Path(path)
        ok, data = cv2.imencode(p.suffix.lower() or ".png", frame)
        if not ok:
            return False
        data.tofile(str(p))
        return True
    except (OSError, ValueError, cv2.error):
        return False


def default_detector_factory(weights: Path, confidence: float, device: str):
    # Lazy import: the main Qt GUI never imports torch or initializes a GPU.
    # Detector imports src.modules to register custom CBAM checkpoints.
    from src.detector import Detector

    detector = Detector(weights, conf=confidence, device=device)
    actual = detector.model.names
    if isinstance(actual, dict):
        actual = [actual.get(i, actual.get(str(i))) for i in range(len(actual))]
    if list(actual) != CLASS_NAMES_EN:
        raise ValueError("权重不是本项目四类模型，类别顺序必须为 recyclable, hazardous, kitchen, other")
    return detector


def default_capture(source):
    return cv2.VideoCapture(source)


@dataclass(frozen=True)
class Job:
    mode: str
    models: tuple[ModelEntry, ...]
    sources: tuple[str | int, ...]
    conf: float = 0.25
    device: str = "cpu"

    def __post_init__(self):
        if self.mode not in {"image", "batch", "video", "camera", "compare"}:
            raise ValueError("Invalid job mode")
        if len(self.models) != (2 if self.mode == "compare" else 1):
            raise ValueError("Invalid model count")
        if not self.sources or (self.mode != "batch" and len(self.sources) != 1):
            raise ValueError("Invalid source count")
        if not 0 < self.conf <= 1:
            raise ValueError("Invalid confidence")
        if self.device not in {"cpu", "0"}:
            raise ValueError("Invalid device")


def _error_result(message):
    return {
        "status": "image_read_error", "message": str(message),
        "need_review": True, "detections": [], "annotated": None,
    }


def _source_name(source):
    return f"摄像头 {source}" if isinstance(source, int) else Path(source).name


class _SeekError(Exception):
    """No bitmap can be certified to represent the requested ordinal."""


class _VideoReader:
    """Owned exclusively by the decoding thread. All external indices are 1-based."""

    def __init__(self, source, factory):
        self.source, self.factory = source, factory
        self.cap = factory(source)
        self.next_index = 1
        self.cached_index, self.cached = 0, None

    def property(self, prop):
        try:
            value = float(self.cap.get(prop))
            return value if math.isfinite(value) else None
        except (AttributeError, TypeError, ValueError, OverflowError, cv2.error):
            return None

    def metadata(self):
        n = self.property(cv2.CAP_PROP_FRAME_COUNT)
        total = round(n) if n is not None and 1 <= n <= 2**31 - 1 and abs(n-round(n)) < 0.01 else 0
        fps = self.property(cv2.CAP_PROP_FPS)
        return total, 1.0 / fps if fps is not None and 1 <= fps <= 120 else 1/30

    def at_position(self, position):
        reported = self.property(cv2.CAP_PROP_POS_FRAMES)
        return reported is not None and abs(reported - position) < 0.1

    def seek(self, index):
        # set() can return False after disturbing the cursor, or True but snap to a
        # different keyframe. Verify *both* the before- and after-read positions.
        self.next_index = None
        try:
            if not self.cap.set(cv2.CAP_PROP_POS_FRAMES, index - 1) or not self.at_position(index - 1):
                raise _SeekError
            ok, frame = self.cap.read()
            if not ok or frame is None or not self.at_position(index):
                raise _SeekError
        except (AttributeError, TypeError, ValueError, cv2.error) as exc:
            raise _SeekError from exc
        return self.remember(index, frame)

    def remember(self, index, frame):
        self.cached_index, self.cached = index, frame
        self.next_index = index + 1
        return frame

    def read(self, index, *, seeking, cancelled):
        if index == self.cached_index and self.cached is not None:
            return self.cached
        if index != self.next_index:
            if seeking:
                return self.seek(index)
            # Continue after an unsupported seek from the *displayed* frame, not
            # from an unknown decoder cursor. Reopen+count only on this recovery path.
            if self.next_index is None or self.next_index > index:
                self.cap.release()
                self.cap = self.factory(self.source)
                self.next_index = 1
                if not self.cap.isOpened():
                    raise OSError("无法恢复视频顺序播放；请重新打开文件。")
            while self.next_index < index:
                if cancelled():
                    return None
                ok, frame = self.cap.read()
                if not ok or frame is None:
                    raise OSError("无法恢复到先前显示的位置；请重新打开视频。")
                self.next_index += 1
        ok, frame = self.cap.read()
        if not ok or frame is None:
            if seeking:
                self.next_index = None
                raise _SeekError
            return None
        return self.remember(index, frame)


class InferenceThread(QThread):
    """One job runs at a time, models loaded once per job.

    UI never calls cv2.VideoCapture/read or Detector.predict directly. Stop is
    cooperative; a current decoder/inference call may need to finish first.
    """
    result_ready = pyqtSignal(object)
    progress = pyqtSignal(str)
    video_opened = pyqtSignal(int)              # 0 = unknown or unsuitable for a Qt slider
    video_seek_failed = pyqtSignal(int, str)    # epoch, explanation (no invented frame number)
    failed = pyqtSignal(str)

    def __init__(self, job: Job, detector_factory: Callable = default_detector_factory,
                 capture_factory: Callable = default_capture, parent=None, *, sync_video=False):
        super().__init__(parent)
        self.job = job
        self._factory = detector_factory
        self._capture = capture_factory
        self._stop = threading.Event()
        self.outcome = "not_started"
        # UI commands only update this mailbox; even set(POS_FRAMES) belongs to run().
        self._cv = threading.Condition()
        self._epoch = 0
        self._paused = False
        self._target = None
        self._presented = None
        self._sync_video = sync_video

    def stop(self):
        self._stop.set()
        self.requestInterruption()
        with self._cv:
            self._cv.notify_all()

    def video_command(self, *, paused, target=None):
        """Invalidate all older queued results. target is a 1-based frame ordinal."""
        with self._cv:
            self._epoch += 1
            self._paused = paused
            self._target = target
            self._presented = None
            self._cv.notify_all()
            return self._epoch

    def video_presented(self, epoch, index):
        # Bound the GUI queue to one unpresented frame, also on a sluggish display.
        with self._cv:
            if self._epoch == epoch:
                self._presented = (epoch, index)
                self._cv.notify_all()

    def _superseded(self, epoch):
        with self._cv:
            return self._stopping() or self._epoch != epoch

    def _stopping(self):
        return self._stop.is_set() or self.isInterruptionRequested()

    def _load(self, model: ModelEntry):
        if not model.path.is_file() or not model.path.stat().st_size:
            raise FileNotFoundError(f"模型权重缺失或为空：{model.path.name}")
        self.progress.emit(f"正在加载 {model.name}（{self.job.device}）…")
        return self._factory(model.path, self.job.conf, self.job.device)

    def _emit_result(self, model, source, original, result, elapsed, *, frame_index=None, side=None, epoch=None):
        self.result_ready.emit({
            "source_type": self.job.mode, "source_name": _source_name(source),
            "source": str(source), "model_name": model.name, "model_path": str(model.path),
            "conf": self.job.conf, "device": self.job.device,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "elapsed_ms": elapsed, "fps": 1000.0 / elapsed if elapsed > 0 else 0.0,
            "frame_index": frame_index, "side": side, "video_epoch": epoch,
            "original": original, "result": result,
        })

    def _predict(self, detector, model, source, image, *, frame_index=None, side=None, epoch=None):
        if image is None:
            self._emit_result(model, source, None, _error_result("图像无法读取或文件已损坏。"), 0.0,
                              frame_index=frame_index, side=side)
            return
        started = time.perf_counter()
        result = detector.predict(image, conf=self.job.conf)
        elapsed = (time.perf_counter() - started) * 1000.0
        if epoch is None or not self._superseded(epoch):
            self._emit_result(model, source, image, result, elapsed, frame_index=frame_index, side=side, epoch=epoch)

    def _images(self):
        model = self.job.models[0]
        detector = self._load(model)
        for index, source in enumerate(self.job.sources, 1):
            if self._stopping():
                return
            self.progress.emit(f"识别 {index}/{len(self.job.sources)}：{_source_name(source)}")
            image = read_color(source)
            try:
                self._predict(detector, model, source, image)
            except Exception as exc:
                if self.job.mode != "batch":
                    raise
                # A bad image must not silently abort the rest of a batch.
                self._emit_result(model, source, image, _error_result(f"本图推理失败：{exc}"), 0.0)

    def _compare(self):
        source = self.job.sources[0]
        image = read_color(source)
        if image is None:
            raise ValueError("对比图片无法读取或已损坏。")
        for side, model in zip(("A", "B"), self.job.models):
            if self._stopping():
                return
            detector = self._load(model)
            try:
                self._predict(detector, model, source, image.copy(), side=side)
            finally:
                del detector  # do not keep two inference models loaded unnecessarily

    def _video(self):
        model, source = self.job.models[0], self.job.sources[0]
        detector = self._load(model)
        if self._stopping():
            return
        reader = _VideoReader(source, self._capture)
        try:
            if not reader.cap.isOpened():
                raise OSError(f"无法打开{_source_name(source)}；检查视频路径、格式或编码。")
            total, period = reader.metadata()
            self.video_opened.emit(total)
            self.progress.emit("本地视频播放中；仅手动记录的帧进入历史。"
                               if total else "总帧数未知，可暂停／继续顺序播放；不提供随机定位。")
            following = 1
            while True:
                with self._cv:
                    self._cv.wait_for(lambda: self._stopping() or not self._paused or self._target is not None)
                    if self._stopping():
                        return
                    epoch, target, seeking = self._epoch, self._target, self._paused
                    self._target = None
                index = target if target is not None else following
                start = time.monotonic()
                try:
                    image = reader.read(index, seeking=seeking, cancelled=lambda: self._superseded(epoch))
                except _SeekError:
                    if not self._superseded(epoch):
                        self.video_seek_failed.emit(epoch, "此视频无法精确定位，已暂停；可继续顺序播放。")
                    continue
                if self._superseded(epoch):
                    continue
                if image is None:
                    if index == 1:
                        raise OSError("未能读取首帧；检查视频文件或编码。")
                    return  # normal file EOF, including resume after the final frame
                self._predict(detector, model, source, image, frame_index=index, epoch=epoch)
                following = index + 1
                with self._cv:
                    if self._sync_video:
                        self._cv.wait_for(lambda: self._stopping() or self._epoch != epoch
                                          or self._presented == (epoch, index))
                    self._cv.wait_for(lambda: self._stopping() or self._epoch != epoch,
                                      max(0.0, period - (time.monotonic() - start)))
        finally:
            reader.cap.release()

    def _stream(self):
        model = self.job.models[0]
        source = self.job.sources[0]
        detector = self._load(model)
        if self._stopping():
            return
        cap = self._capture(source)
        index = 0
        try:
            if not cap.isOpened():
                hint = "检查设备是否被其他程序占用。" if self.job.mode == "camera" else "检查视频路径、格式与编码。"
                raise OSError(f"无法打开{_source_name(source)}；{hint}")
            try:
                fps = float(cap.get(cv2.CAP_PROP_FPS))
            except Exception:
                fps = 0.0
            period = (1.0 / fps) if 1.0 <= fps <= 120.0 else 1.0 / 30.0
            self.progress.emit("实时识别中；仅手动保存的帧计入历史与统计。")
            while not self._stopping():
                start = time.perf_counter()
                ok, image = cap.read()
                if not ok or image is None:
                    if index == 0:
                        raise OSError("未能读取首帧；检查视频或摄像头连接。")
                    if self.job.mode == "camera" and not self._stopping():
                        raise OSError("摄像头画面已中断，请重新连接。")
                    break
                index += 1
                self._predict(detector, model, source, image, frame_index=index)
                # Prevent an unbounded Qt event backlog at high inference FPS.
                # Slow hardware simply processes sequential frames; no frame-count
                # claim of unique physical garbage is made.
                self._stop.wait(max(0.0, period - (time.perf_counter() - start)))
        finally:
            cap.release()

    def run(self):
        self.outcome = "running"
        try:
            if self._stopping():
                self.outcome = "stopped"
                return
            if self.job.mode == "compare":
                self._compare()
            elif self.job.mode == "video":
                self._video()
            elif self.job.mode == "camera":
                self._stream()
            else:
                self._images()
            self.outcome = "stopped" if self._stopping() else "completed"
        except Exception as exc:
            self.outcome = "failed"
            self.failed.emit(str(exc))
