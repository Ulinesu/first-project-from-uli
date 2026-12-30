"""Desktop application for the campus four-class garbage detection system.

Launch from the repository root: python -m src.app
All image/video inference is delegated to InferenceThread, not the GUI thread.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QDate, QSize, QTimer
from PyQt5.QtGui import QFont, QFontDatabase, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDateEdit, QDoubleSpinBox, QFileDialog,
    QFrame, QGridLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QMainWindow,
    QPushButton, QSizePolicy, QSplitter, QStackedWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget, QAbstractItemView,
)

from src.category_map import CATEGORY_INFO, CLASS_NAMES_ZH, COMMON_MISTAKES
from src.inference_worker import (
    InferenceThread, Job, default_capture, default_detector_factory, save_color,
)
from src.model_catalog import ModelEntry, discover_models, tracked_training_active
from src.model_evidence import LOCK_FILE, SUMMARY_FILE, read_model_evidence
from src.records import RecordFilter, Records
from src.ui_theme import STYLE, card, icon, polish

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE_FILTER = "图像 (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff);;所有文件 (*)"
VIDEO_FILTER = "视频 (*.mp4 *.avi *.mov *.mkv *.wmv *.m4v);;所有文件 (*)"
STATUS_LABELS = {
    "ok": "识别完成", "low_confidence": "低置信度，请人工核对",
    "no_detection": "未识别到目标", "image_read_error": "读取或推理失败", "error": "失败",
}
SOURCE_LABELS = {"image": "单图", "batch": "批量图片", "video": "视频快照", "camera": "摄像头快照"}

def configure_ui_font(app):
    """Register a real Windows CJK font, including in Qt offscreen mode."""
    if app is None or app.property("campusFontConfigured"):
        return
    family = "Microsoft YaHei"
    for path in (Path(r"C:\Windows\Fonts\msyh.ttc"), Path(r"C:\Windows\Fonts\simsun.ttc")):
        if path.is_file():
            font_id = QFontDatabase.addApplicationFont(str(path))
            families = QFontDatabase.applicationFontFamilies(font_id) if font_id >= 0 else []
            if families:
                family = families[0]
                break
    app.setFont(QFont(family, 10))
    app.setProperty("campusFontConfigured", True)


def label(text, name=""):
    widget = QLabel(text)
    if name:
        widget.setObjectName(name)
    widget.setWordWrap(True)
    return widget


def button(text, name="", glyph=None):
    widget = QPushButton(text)
    if name:
        widget.setObjectName(name)
    if glyph:
        widget.setIcon(icon(glyph))
        widget.setIconSize(QSize(18, 18))
    widget.setCursor(Qt.PointingHandCursor)
    return widget


def heading(title, subtitle, hero=False):
    frame = QFrame()
    if hero:
        frame.setObjectName("intro")
    block = QVBoxLayout(frame)
    block.setContentsMargins(10 if hero else 0, 6, 10 if hero else 0, 5)
    block.setSpacing(3)
    block.addWidget(label(title, "heading"))
    block.addWidget(label(subtitle, "subheading"))
    return frame


def page_layout(page):
    page.setObjectName("page")
    outer = QVBoxLayout(page)
    outer.setContentsMargins(22, 15, 22, 12)
    outer.setSpacing(12)
    return outer


def metric_tile(title, value="—"):
    frame, inner = card(name="metricCard", margins=(15, 10, 15, 10), spacing=3)
    inner.addWidget(label(title, "field"))
    counter = label(value, "value")
    inner.addWidget(counter)
    return frame, counter


class WrappedTable(QTableWidget):
    """Keep wrapped advice readable when a splitter or window is resized."""
    def __init__(self, rows, columns):
        super().__init__(rows, columns)
        self.setTextElideMode(Qt.ElideNone)
        self._fit_timer = QTimer(self)
        self._fit_timer.setSingleShot(True)
        self._fit_timer.timeout.connect(self.fit_rows)
        self.horizontalHeader().sectionResized.connect(self.schedule_fit)

    def schedule_fit(self, *args):
        self._fit_timer.start(0)

    def fit_rows(self):
        self.resizeRowsToContents()
        metrics = self.fontMetrics()
        for row in range(self.rowCount()):
            # Qt's delegated sizeHint can overlook QSS cell padding. Measure
            # wrapped text against the actual usable column width as well.
            height = max(38, self.rowHeight(row) + 9)
            for column in range(self.columnCount()):
                item = self.item(row, column)
                if item is None:
                    continue
                width = max(12, self.columnWidth(column) - 24)
                rect = metrics.boundingRect(0, 0, width, 10000,
                                            int(Qt.TextWordWrap | Qt.AlignLeft), item.text())
                height = max(height, rect.height() + 20)
            self.setRowHeight(row, height)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "_fit_timer"):
            self.schedule_fit()


def table(headers, wrapped=False):
    widget = (WrappedTable if wrapped else QTableWidget)(0, len(headers))
    widget.setHorizontalHeaderLabels(headers)
    widget.setAlternatingRowColors(True)
    widget.setShowGrid(False)
    widget.setWordWrap(True)
    widget.verticalHeader().setDefaultSectionSize(38)
    widget.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
    widget.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
    widget.setEditTriggers(QAbstractItemView.NoEditTriggers)
    widget.setSelectionBehavior(QAbstractItemView.SelectRows)
    widget.setSelectionMode(QAbstractItemView.SingleSelection)
    widget.verticalHeader().setVisible(False)
    widget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    widget.horizontalHeader().setStretchLastSection(True)
    return widget


def fill_table(widget, rows):
    widget.setSortingEnabled(False)
    widget.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = QTableWidgetItem(str(value if value is not None else ""))
            cell.setToolTip(cell.text())
            widget.setItem(i, j, cell)
    if isinstance(widget, WrappedTable):
        widget.schedule_fit()


def bbox_text(bbox):
    return ", ".join(f"{float(x):.0f}" for x in bbox)


def status_text(result):
    return STATUS_LABELS.get(result.get("status"), str(result.get("status", "")))


class Preview(QLabel):
    """Keep aspect ratio when resized; own QImage bytes before leaving result slot."""
    def __init__(self, placeholder):
        super().__init__(placeholder)
        self.placeholder = placeholder
        self._stored = None
        self.setObjectName("preview")
        self.setProperty("hasImage", False)
        self.setAccessibleName(placeholder)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(148, 148)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def display(self, frame):
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            self._stored = None
            if self.property("hasImage"):
                self.setProperty("hasImage", False)
                polish(self)
            self.clear()
            self.setText(self.placeholder)
            return
        h, w = frame.shape[:2]
        if max(h, w) > 1600:
            ratio = 1600.0 / max(h, w)
            frame = cv2.resize(frame, (max(1, round(w * ratio)), max(1, round(h * ratio))),
                               interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        h, w = rgb.shape[:2]
        image = QImage(rgb.data, w, h, int(rgb.strides[0]), QImage.Format_RGB888).copy()
        self._stored = QPixmap.fromImage(image)
        if not self.property("hasImage"):
            self.setProperty("hasImage", True)
            polish(self)
        self._rescale()

    def _rescale(self):
        if self._stored is not None:
            self.setPixmap(self._stored.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()


class DetectionPage(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        outer = page_layout(self)
        outer.addWidget(heading("智能检测", "识别四类校园垃圾、查看置信度与投放建议", hero=True))

        config, config_layout = card(margins=(14, 9, 14, 12), spacing=5)
        settings = QGridLayout()
        settings.setHorizontalSpacing(9)
        settings.setVerticalSpacing(4)
        self.model = QComboBox()
        self.model.setMinimumWidth(138)
        self.model.setToolTip("选择已完成训练的本地模型")
        self.browse = button("选权重", glyph="folder")
        self.refresh = button("刷新", glyph="refresh")
        self.browse.setToolTip("选择其他本地 YOLOv8 四分类权重")
        self.refresh.setToolTip("刷新可用模型列表")
        self.conf = QDoubleSpinBox()
        self.conf.setDecimals(2)
        self.conf.setRange(0.05, 0.95)
        self.conf.setSingleStep(0.05)
        self.conf.setValue(0.25)
        self.conf.setMinimumWidth(75)
        self.device = QComboBox()
        self.device.addItem("CPU", "cpu")
        self.device.addItem("CUDA · GPU 0", "0")
        settings.addWidget(label("模型权重", "field"), 0, 0, 1, 3)
        settings.addWidget(label("置信度阈值", "field"), 0, 3)
        settings.addWidget(label("计算设备", "field"), 0, 4)
        settings.addWidget(self.model, 1, 0)
        settings.addWidget(self.browse, 1, 1)
        settings.addWidget(self.refresh, 1, 2)
        settings.addWidget(self.conf, 1, 3)
        settings.addWidget(self.device, 1, 4)
        settings.setColumnStretch(0, 1)
        config_layout.addLayout(settings)
        self.model_note = label("", "caption")
        self.model_note.setTextFormat(Qt.PlainText)
        config_layout.addWidget(self.model_note)
        outer.addWidget(config)

        row = QHBoxLayout()
        row.setSpacing(7)
        self.image_btn = button("单张图片", "primary", "image")
        self.batch_btn = button("批量图片", glyph="batch")
        self.video_btn = button("视频", glyph="video")
        self.camera_btn = button("摄像头", glyph="camera")
        self.stop_btn = button("停止", "stop", "stop")
        self.save_img_btn = button("保存结果图", glyph="save")
        self.snapshot_btn = button("记录当前帧", glyph="snapshot")
        for control in (self.image_btn, self.batch_btn, self.video_btn, self.camera_btn, self.stop_btn):
            row.addWidget(control)
        row.addStretch(1)
        row.addWidget(self.save_img_btn)
        row.addWidget(self.snapshot_btn)
        outer.addLayout(row)

        body = QSplitter(Qt.Horizontal)
        body.setChildrenCollapsible(False)
        previews = QWidget()
        preview_layout = QVBoxLayout(previews)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setSpacing(9)
        vision = QSplitter(Qt.Horizontal)
        vision.setChildrenCollapsible(False)
        self.original = Preview("等待导入图像")
        self.annotated = Preview("等待识别结果")
        for title, pane in (("原始画面", self.original), ("识别结果", self.annotated)):
            frame, layout = card(title, margins=(11, 12, 11, 11))
            layout.addWidget(pane, 1)
            vision.addWidget(frame)
        vision.setSizes([330, 330])
        preview_layout.addWidget(vision, 1)

        metrics = QHBoxLayout()
        metrics.setSpacing(8)
        latency_card, self.latency_value = metric_tile("推理耗时")
        fps_card, self.fps_value = metric_tile("处理 FPS")
        count_card, self.count_value = metric_tile("当前检测数")
        for panel in (latency_card, fps_card, count_card):
            metrics.addWidget(panel, 1)
        preview_layout.addLayout(metrics)
        # Keep the summary available for tools and accessibility, while the
        # three number cards are the visible presentation.
        self.metric = label("耗时 — ms · 处理 FPS — · 检测数 —")
        self.metric.setParent(self)
        self.metric.hide()
        body.addWidget(previews)

        detail, detail_layout = card("检测结果与投放建议", margins=(13, 13, 13, 12))
        detail.setMinimumWidth(392)
        self.status = label("尚未检测", "status")
        self.details = table(["类别", "置信度", "坐标(px)", "投放建议"], wrapped=True)
        self.details.horizontalHeaderItem(2).setToolTip("边界框坐标：x1, y1, x2, y2（像素）")
        for column, width in ((0, 84), (1, 70), (2, 88)):
            self.details.horizontalHeader().setSectionResizeMode(column, QHeaderView.Interactive)
            self.details.setColumnWidth(column, width)
        self.details.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        detail_layout.addWidget(self.status)
        detail_layout.addWidget(self.details, 1)
        body.addWidget(detail)
        body.setStretchFactor(0, 2)
        body.setStretchFactor(1, 1)
        body.setSizes([600, 436])
        outer.addWidget(body, 1)

        self.progress = label("就绪 · 默认使用 CPU", "notice")
        outer.addWidget(self.progress)
        outer.addWidget(label("单图和批量图片自动记录历史。视频／摄像头仅保存选定帧；检测数不等于去重后的垃圾实物数。", "caption"))

        self.image_btn.clicked.connect(host.pick_image)
        self.batch_btn.clicked.connect(host.pick_batch)
        self.video_btn.clicked.connect(host.pick_video)
        self.camera_btn.clicked.connect(host.pick_camera)
        self.stop_btn.clicked.connect(host.stop_job)
        self.save_img_btn.clicked.connect(host.save_image)
        self.snapshot_btn.clicked.connect(host.save_snapshot)
        self.browse.clicked.connect(host.pick_model)
        self.refresh.clicked.connect(host.refresh_models)
        self.set_busy(False)

    def reset_metrics(self):
        self.metric.setText("耗时 — ms · 处理 FPS — · 检测数 —")
        for value in (self.latency_value, self.fps_value, self.count_value):
            value.setText("—")

    def set_busy(self, busy):
        for widget in (self.image_btn, self.batch_btn, self.video_btn, self.camera_btn, self.model,
                       self.browse, self.refresh, self.conf, self.device):
            widget.setEnabled(not busy)
        self.stop_btn.setEnabled(busy)
        self.save_img_btn.setEnabled(False)
        self.snapshot_btn.setEnabled(False)

    def show_result(self, payload):
        result = payload["result"]
        self.original.display(payload["original"])
        self.annotated.display(result.get("annotated"))
        self.status.setText(status_text(result) + "\n" + str(result.get("message", "")))
        self.status.setStyleSheet("color:#9a5800" if result.get("need_review") else "color:#2a6252")
        self.metric.setText(
            f"耗时 {payload['elapsed_ms']:.1f} ms　处理 FPS {payload['fps']:.1f}　"
            f"检测数 {len(result.get('detections', []))}"
        )
        self.latency_value.setText(f"{payload['elapsed_ms']:.1f} ms")
        self.fps_value.setText(f"{payload['fps']:.1f}")
        self.count_value.setText(str(len(result.get("detections", []))))
        rows = []
        for det in result.get("detections", []):
            rows.append((det["zh"], f"{det['conf']:.2%}", bbox_text(det["bbox"]), det["advice"]))
        fill_table(self.details, rows)
        self.details.schedule_fit()
        self.save_img_btn.setEnabled(result.get("annotated") is not None)
        self.snapshot_btn.setEnabled(payload["source_type"] in {"video", "camera"} and
                                     payload.get("frame_index") is not None)


class HistoryPage(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        outer = page_layout(self)
        outer.addWidget(heading("检测记录", "按日期、类别和来源查询本地识别记录，支持 CSV 导出"))

        filters, filter_layout = card(margins=(14, 10, 14, 12), spacing=5)
        controls = QGridLayout()
        controls.setHorizontalSpacing(8)
        controls.setVerticalSpacing(4)
        self.date_on = QCheckBox("启用")
        self.start = QDateEdit(QDate.currentDate().addDays(-30))
        self.end = QDateEdit(QDate.currentDate())
        for field in (self.start, self.end):
            field.setCalendarPopup(True)
            field.setDisplayFormat("yyyy-MM-dd")
            field.setMinimumWidth(151)
            field.setEnabled(False)
        self.date_on.toggled.connect(self.start.setEnabled)
        self.date_on.toggled.connect(self.end.setEnabled)
        self.category = QComboBox()
        self.category.addItem("全部类别", None)
        for cid, name in enumerate(CLASS_NAMES_ZH):
            self.category.addItem(name, cid)
        self.source = QComboBox()
        self.source.addItem("全部来源", None)
        for key, name in SOURCE_LABELS.items():
            self.source.addItem(name, key)
        refresh = button("查询", "primary", "search")
        export = button("导出 CSV", glyph="save")
        dates = QWidget()
        date_row = QHBoxLayout(dates)
        date_row.setContentsMargins(0, 0, 0, 0)
        date_row.setSpacing(5)
        for widget in (self.date_on, self.start, label("至", "caption"), self.end):
            date_row.addWidget(widget)
        controls.addWidget(label("日期范围", "field"), 0, 0)
        controls.addWidget(label("垃圾类别", "field"), 0, 1)
        controls.addWidget(label("数据来源", "field"), 0, 2)
        controls.addWidget(dates, 1, 0)
        controls.addWidget(self.category, 1, 1)
        controls.addWidget(self.source, 1, 2)
        controls.addWidget(refresh, 1, 3)
        controls.addWidget(export, 1, 4)
        controls.setColumnStretch(1, 1)
        controls.setColumnStretch(2, 1)
        filter_layout.addLayout(controls)
        outer.addWidget(filters)
        self.hint = label("暂无记录", "notice")
        outer.addWidget(self.hint)
        self.records = table(["编号", "时间", "来源", "文件", "模型", "状态", "耗时(ms)", "检测数"])
        self.objects = table(["类别", "置信度", "x1", "y1", "x2", "y2"])
        self.records.horizontalHeader().setStretchLastSection(False)
        self.records.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.objects.horizontalHeader().setStretchLastSection(False)
        self.objects.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        history_card, history_layout = card("历史任务")
        history_layout.addWidget(self.records, 1)
        detail, detail_layout = card("所选记录 · 目标明细")
        detail_layout.addWidget(self.objects, 1)
        split = QSplitter(Qt.Vertical)
        split.setChildrenCollapsible(False)
        split.addWidget(history_card)
        split.addWidget(detail)
        split.setSizes([420, 225])
        outer.addWidget(split, 1)
        refresh.clicked.connect(self.refresh)
        export.clicked.connect(self.export)
        self.records.itemSelectionChanged.connect(self.select_record)
        self._rows = []
        self.active_filter = RecordFilter()

    def filters(self):
        start = self.start.date().toString("yyyy-MM-dd") if self.date_on.isChecked() else None
        end = self.end.date().toString("yyyy-MM-dd") if self.date_on.isChecked() else None
        if start and end and start > end:
            raise ValueError("起始日期不能晚于结束日期")
        return RecordFilter(start, end, self.category.currentData(), self.source.currentData())

    def refresh(self):
        try:
            self.active_filter = self.filters()
            self._rows = self.host.store.list_runs(self.active_filter)
            stats = self.host.store.statistics(self.active_filter)
        except Exception as exc:
            self.hint.setText(f"查询失败：{exc}")
            return
        rows = [
            (r["id"], r["created_at"].replace("T", " "), SOURCE_LABELS.get(r["source_type"], r["source_type"]),
             r["source_name"], r["model_name"], STATUS_LABELS.get(r["status"], r["status"]),
             f"{r['elapsed_ms']:.1f}", r["result_count"])
            for r in self._rows
        ]
        fill_table(self.records, rows)
        fill_table(self.objects, [])
        self.hint.setText(f"匹配记录 {stats['runs']} 条｜匹配检测框 {stats['objects']} 个｜显示最近 {len(rows)} 条")
        if rows:
            self.records.selectRow(0)
            self.select_record()

    def select_record(self):
        index = self.records.currentRow()
        if not 0 <= index < len(self._rows):
            fill_table(self.objects, [])
            return
        try:
            details = self.host.store.details(self._rows[index]["id"])
        except Exception as exc:
            self.hint.setText(f"读取明细失败：{exc}")
            fill_table(self.objects, [])
            return
        fill_table(self.objects, [
            (CLASS_NAMES_ZH[x["cls_id"]], f"{x['confidence']:.2%}", f"{x['x1']:.0f}",
             f"{x['y1']:.0f}", f"{x['x2']:.0f}", f"{x['y2']:.0f}") for x in details
        ])

    def export(self):
        try:
            filters = self.filters()
        except ValueError as exc:
            self.hint.setText(str(exc))
            return
        path, _ = QFileDialog.getSaveFileName(self, "选择 CSV 保存位置", "检测记录.csv", "CSV (*.csv)")
        if not path:
            return
        if not Path(path).suffix:
            path += ".csv"
        try:
            count = self.host.store.export_csv(path, filters)
            self.hint.setText(f"已导出 {count} 行：{Path(path).name}")
        except (OSError, ValueError) as exc:
            self.hint.setText(f"导出失败：{exc}")


class StatsPage(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        # QtAgg renders on CPU; no inference or training is started here.
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        from matplotlib.font_manager import FontProperties
        self.fig = Figure(figsize=(9, 4.7), facecolor="white")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumHeight(235)
        fontpath = Path(r"C:\Windows\Fonts\msyh.ttc")
        self.font = FontProperties(fname=str(fontpath)) if fontpath.exists() else FontProperties()

        outer = page_layout(self)
        outer.addWidget(heading("数据统计", "概览已保存的识别记录及四类目标分布"))
        controls = QHBoxLayout()
        self.follow_history = QCheckBox("应用记录页日期／来源／类别筛选")
        refresh = button("刷新统计", "primary", "refresh")
        controls.addWidget(self.follow_history)
        controls.addStretch()
        controls.addWidget(refresh)
        outer.addLayout(controls)

        metrics = QHBoxLayout()
        metrics.setSpacing(12)
        a, self.summary = metric_tile("匹配检测记录", "0")
        b, self.objects_value = metric_tile("检测目标合计", "0")
        c, self.classes_value = metric_tile("已出现垃圾类别", "0 / 4")
        for frame in (a, b, c):
            metrics.addWidget(frame, 1)
        outer.addLayout(metrics)
        chart, chart_layout = card("分类分布", margins=(16, 12, 16, 9))
        chart_layout.addWidget(self.canvas, 1)
        outer.addWidget(chart, 1)
        outer.addWidget(label("统计口径：仅计入已保存记录。视频／摄像头选择保存的不同帧可能重复包含同一目标，不能视为去重后的垃圾件数。", "notice"))
        refresh.clicked.connect(self.refresh)
        self.follow_history.toggled.connect(self.refresh)

    def refresh(self):
        filters = self.host.history.active_filter if self.follow_history.isChecked() else RecordFilter()
        values = self.host.store.statistics(filters)
        self.summary.setText(f"{values['runs']:,}")
        self.objects_value.setText(f"{values['objects']:,}")
        counts = [values["counts"][i] for i in range(4)]
        self.classes_value.setText(f"{sum(n > 0 for n in counts)} / 4")
        self.fig.clear()
        left, right = self.fig.subplots(1, 2)
        labels = CLASS_NAMES_ZH
        colors = [CATEGORY_INFO[i]["color_hex"] for i in range(4)]
        bars = left.barh(list(range(4)), counts, color=colors, height=.52, zorder=3)
        left.set_yticks(list(range(4)), labels=labels, fontproperties=self.font)
        left.invert_yaxis()
        left.set_title("各类别检测数量", loc="left", fontproperties=self.font, fontsize=12, color="#303b44", pad=15)
        left.set_xlim(0, max(1, max(counts) * 1.32))
        from matplotlib.ticker import MaxNLocator
        left.xaxis.set_major_locator(MaxNLocator(integer=True))
        left.grid(axis="x", color="#e9edf0", linewidth=.8, zorder=0)
        left.set_axisbelow(True)
        left.tick_params(axis="both", colors="#5f666b", length=0, labelsize=10, pad=7)
        for spine in left.spines.values():
            spine.set_visible(False)
        for rect, count in zip(bars, counts):
            left.text(count, rect.get_y() + rect.get_height() / 2, f"  {count}", va="center", color="#35424b", fontsize=10)
        total = sum(counts)
        if total:
            visible = [i for i, n in enumerate(counts) if n]
            wedges, _ = right.pie([counts[i] for i in visible], colors=[colors[i] for i in visible],
                                  startangle=90, counterclock=False,
                                  wedgeprops={"width": .34, "edgecolor": "white", "linewidth": 2})
            right.text(0, .10, f"{total:,}", ha="center", va="center", color="#202426", fontsize=24)
            right.text(0, -.18, "检测总数", ha="center", va="center", color="#5f666b", fontproperties=self.font, fontsize=10)
            legend = [f"{labels[i]} {counts[i] / total:.1%}" for i in visible]
            right.legend(wedges, legend, loc="upper center", bbox_to_anchor=(.5,-.06), ncol=2,
                         frameon=False, prop=self.font, labelcolor="#46535c", fontsize=10,
                         handlelength=1.1, columnspacing=1.2)
        else:
            right.pie([1], colors=["#e8edf0"], wedgeprops={"width": .28, "edgecolor": "white"})
            right.text(0, 0, "暂无数据", ha="center", va="center", color="#5f666b", fontproperties=self.font)
        right.set_title("类别占比", loc="left", fontproperties=self.font, fontsize=12, color="#303b44", pad=15)
        self.fig.subplots_adjust(left=.16, right=.96, top=.82, bottom=.19, wspace=.32)
        self.canvas.draw_idle()


class ComparePage(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.input_path = None
        outer = page_layout(self)
        outer.addWidget(heading("模型对比", "同一图片、阈值与设备下顺序推理，对比当前结果与单次耗时"))

        config, config_layout = card(margins=(14, 10, 14, 12), spacing=5)
        row = QGridLayout()
        row.setHorizontalSpacing(10)
        row.setVerticalSpacing(4)
        self.model_a = QComboBox()
        self.model_b = QComboBox()
        self.conf = QDoubleSpinBox()
        self.conf.setDecimals(2)
        self.conf.setRange(.05, .95)
        self.conf.setValue(.25)
        self.conf.setMinimumWidth(75)
        self.device = QComboBox()
        self.device.addItem("CPU", "cpu")
        self.device.addItem("CUDA · GPU 0", "0")
        for i, (title, widget) in enumerate((("模型 A", self.model_a), ("模型 B", self.model_b),
                                              ("置信度阈值", self.conf), ("计算设备", self.device))):
            row.addWidget(label(title, "field"), 0, i)
            row.addWidget(widget, 1, i)
        row.setColumnStretch(0, 2)
        row.setColumnStretch(1, 2)
        config_layout.addLayout(row)
        outer.addWidget(config)

        controls = QHBoxLayout()
        controls.setSpacing(8)
        self.pick = button("选择图片", glyph="image")
        self.run = button("开始对比", "primary", "compare")
        self.stop = button("停止", "stop", "stop")
        self.file_label = label("未选择图片", "badge")
        self.file_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        controls.addWidget(self.pick)
        controls.addWidget(self.run)
        controls.addWidget(self.stop)
        controls.addWidget(self.file_label, 1)
        outer.addLayout(controls)
        self.displays = {}
        self.metrics = {}
        self.detail_tables = {}
        panes = QSplitter(Qt.Horizontal)
        panes.setChildrenCollapsible(False)
        for side in ("A", "B"):
            box, group = card(f"模型 {side}", margins=(14, 13, 14, 12))
            self.displays[side] = Preview("等待推理结果")
            self.metrics[side] = label("尚未开始对比", "metric")
            self.detail_tables[side] = table(["类别", "置信度", "边界框"])
            self.detail_tables[side].setMinimumHeight(150)
            group.addWidget(self.displays[side], 3)
            group.addWidget(self.metrics[side])
            group.addWidget(self.detail_tables[side], 2)
            panes.addWidget(box)
        panes.setSizes([500, 500])
        outer.addWidget(panes, 1)
        self.evidence_note = label("", "notice")
        self.evidence_note.setTextFormat(Qt.PlainText)
        sources = f"选型依据：{LOCK_FILE.as_posix()}\n评估汇总：{SUMMARY_FILE.as_posix()}"
        self.evidence_note.setToolTip(sources)
        self.evidence_note.setAccessibleDescription(sources)
        outer.addWidget(self.evidence_note)
        self.pick.clicked.connect(self.pick_input)
        self.run.clicked.connect(host.start_compare)
        self.stop.clicked.connect(host.stop_job)
        self.set_busy(False)

    def show_evidence(self, evidence):
        heading = (f"公开四分类评估 · 部署候选 {evidence.selected_id} 由验证集锁定，测试集不参与选型。"
                   if evidence.selected_id else "公开四分类评估 · 正式候选未确认。")
        if evidence.val and evidence.test:
            def scores(split):
                return f"{split.images} 张：{split.map50:.2%} / {split.map50_95:.2%}"
            detail = (f"mAP50 / mAP50-95    验证集 {scores(evidence.val)}"
                      f"    |    测试集 {scores(evidence.test)}")
        else:
            detail = "未显示正式指标：" + evidence.problem
        self.evidence_note.setText(
            f"{heading}\n{detail}\n这些指标不是本次单图结果，也不是校园实拍精度。悬停可查看评估文件路径。"
        )

    def pick_input(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择同一张图片", "", IMAGE_FILTER)
        if path:
            self.input_path = path
            self.file_label.setText(Path(path).name)
            self.file_label.setToolTip(path)

    def set_busy(self, busy):
        for widget in (self.model_a, self.model_b, self.conf, self.device, self.pick, self.run):
            widget.setEnabled(not busy)
        self.stop.setEnabled(busy)

    def reset(self):
        for side in self.displays:
            self.displays[side].display(None)
            self.metrics[side].setText("等待识别")
            fill_table(self.detail_tables[side], [])
    def show_result(self, payload):
        side = payload["side"]
        result = payload["result"]
        self.displays[side].display(result.get("annotated"))
        self.metrics[side].setText(
            f"{payload['model_name']}｜{status_text(result)}｜"
            f"{len(result.get('detections', []))} 框｜{payload['elapsed_ms']:.1f} ms"
        )
        fill_table(self.detail_tables[side], [
            (x["zh"], f"{x['conf']:.2%}", bbox_text(x["bbox"])) for x in result.get("detections", [])
        ])


class KnowledgePage(QWidget):
    def __init__(self):
        super().__init__()
        outer = page_layout(self)
        outer.addWidget(heading("分类知识", "四类垃圾的识别范围、常见示例与正确投放方式"))
        categories = QGridLayout()
        categories.setHorizontalSpacing(12)
        categories.setVerticalSpacing(10)
        for cid, info in CATEGORY_INFO.items():
            tile, inner = card(name="categoryCard", margins=(15, 12, 15, 12), spacing=4)
            top = QHBoxLayout()
            marker = QFrame()
            marker.setFixedSize(11, 11)
            marker.setStyleSheet(f"background:{info['color_hex']}; border-radius:5px;")
            top.addWidget(marker)
            top.addWidget(label(info["zh"], "cardTitle"))
            top.addStretch()
            top.addWidget(label(f"类别 {cid}", "caption"))
            inner.addLayout(top)
            inner.addWidget(label("示例 · " + "、".join(info["examples"]), "caption"))
            inner.addWidget(label(info["advice"]))
            categories.addWidget(tile, cid // 2, cid % 2)
        categories.setColumnStretch(0, 1)
        categories.setColumnStretch(1, 1)
        outer.addLayout(categories)
        outer.addWidget(label("易错物品参考 · 仅供人工分类判断，不代表模型能够自动识别这些具体物品。", "notice"))
        tips_card, tips_layout = card("常见易错物品")
        self.tips = table(["物品", "参考类别", "判断说明"], wrapped=True)
        fill_table(self.tips, [(key, CLASS_NAMES_ZH[val["id"]], val["note"]) for key, val in COMMON_MISTAKES.items()])
        self.tips.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.tips.schedule_fit()
        tips_layout.addWidget(self.tips, 1)
        outer.addWidget(tips_card, 1)

class MainWindow(QMainWindow):
    def __init__(self, repo_root=REPO_ROOT, database=None, detector_factory=default_detector_factory,
                 capture_factory=default_capture):
        super().__init__()
        configure_ui_font(QApplication.instance())
        self.root = Path(repo_root).resolve()
        self.store = Records(database if database is not None else self.root / "records.db")
        self.detector_factory = detector_factory
        self.capture_factory = capture_factory
        self.worker = None
        self.last_result = None
        self.saved_frames = set()
        self.manual_models = []
        self._close_pending = False

        self.setWindowTitle("校园垃圾智能分类识别系统")
        self.setWindowIcon(icon("brand", "#0b57d0", 34))
        self.resize(1320, 830)
        self.setMinimumSize(980, 660)
        central = QWidget()
        central.setObjectName("shell")
        shell = QHBoxLayout(central)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        self.nav = QWidget()
        self.nav.setObjectName("nav")
        self.nav.setFixedWidth(212)
        nav_layout = QVBoxLayout(self.nav)
        nav_layout.setContentsMargins(13, 22, 13, 18)
        nav_layout.setSpacing(7)
        brand_row = QHBoxLayout()
        brand_row.setSpacing(7)
        self.logo = QLabel()
        self.logo.setPixmap(icon("brand", "#0b57d0", 31).pixmap(31, 31))
        self.logo.setFixedSize(34, 35)
        self.logo.setAlignment(Qt.AlignCenter)
        brand_row.addWidget(self.logo)
        self.brand = label("校园智分", "navBrand")
        self.brand.setWordWrap(False)
        brand_row.addWidget(self.brand, 1)
        self.rail_toggle = button("", "railToggle", "rail")
        self.rail_toggle.setFixedSize(34, 34)
        self.rail_toggle.setToolTip("折叠／展开导航")
        self.rail_toggle.setAccessibleName("折叠／展开导航")
        brand_row.addWidget(self.rail_toggle)
        nav_layout.addLayout(brand_row)
        self.brand_sub = label("Campus Waste AI", "navSub")
        self.brand_sub.setContentsMargins(7, 0, 0, 0)
        nav_layout.addWidget(self.brand_sub)
        nav_layout.addSpacing(20)

        self.pages = QStackedWidget()
        self.pages.setObjectName("pages")
        self.detection = DetectionPage(self)
        self.history = HistoryPage(self)
        self.statistics = StatsPage(self)
        self.compare = ComparePage(self)
        self.knowledge = KnowledgePage()
        self.nav_buttons = []
        self.nav_labels = []
        for title, glyph, pane in (("智能检测", "scan", self.detection), ("检测记录", "history", self.history),
                                    ("数据统计", "stats", self.statistics), ("模型对比", "compare", self.compare),
                                    ("分类知识", "book", self.knowledge)):
            index = self.pages.addWidget(pane)
            btn = button(title, "navButton", glyph)
            btn.setIconSize(QSize(21, 21))
            btn.setCheckable(True)
            btn.setToolTip(title)
            btn.setAccessibleName(title)
            btn.clicked.connect(lambda checked=False, i=index: self.select_page(i))
            self.nav_buttons.append(btn)
            self.nav_labels.append(title)
            nav_layout.addWidget(btn)
        nav_layout.addStretch(1)
        self.local_badge = label("●  本地运行", "badge")
        self.local_badge.setAlignment(Qt.AlignCenter)
        nav_layout.addWidget(self.local_badge)
        self.footer = label("四类垃圾 · 记录保存在本机", "navSub")
        self.footer.setAlignment(Qt.AlignCenter)
        nav_layout.addWidget(self.footer)
        self._nav_compact = False
        self._nav_manual = None
        self.rail_toggle.clicked.connect(self.toggle_navigation)
        shell.addWidget(self.nav)
        shell.addWidget(self.pages, 1)
        self.setCentralWidget(central)
        self.setStyleSheet(STYLE)
        for combo in (self.detection.model, self.compare.model_a, self.compare.model_b):
            combo.currentIndexChanged.connect(self._model_changed)
        self.refresh_models()
        self.select_page(0)
        if self.detection.image_btn.isEnabled():
            self.detection.image_btn.setFocus(Qt.OtherFocusReason)
        self.statusBar().showMessage("就绪 · 默认 CPU 推理；训练期间请勿选择 CUDA。")

    def set_navigation_compact(self, compact):
        compact = bool(compact)
        if compact == self._nav_compact:
            return
        self._nav_compact = compact
        self.nav.setFixedWidth(72 if compact else 212)
        for widget in (self.logo, self.brand, self.brand_sub, self.local_badge, self.footer):
            widget.setVisible(not compact)
        for btn, title in zip(self.nav_buttons, self.nav_labels):
            btn.setText("" if compact else title)
            btn.setProperty("compact", compact)
            polish(btn)

    def toggle_navigation(self):
        self._nav_manual = not self._nav_compact
        self.set_navigation_compact(self._nav_manual)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "_nav_manual") and self._nav_manual is None:
            self.set_navigation_compact(event.size().width() < 1120)

    def select_page(self, index):
        self.pages.setCurrentIndex(index)
        for i, btn in enumerate(self.nav_buttons):
            btn.setChecked(i == index)
        if self.pages.currentWidget() is self.history:
            self.history.refresh()
        elif self.pages.currentWidget() is self.statistics:
            self.statistics.refresh()

    @staticmethod
    def _entry(combo):
        entry = combo.currentData()
        return entry if isinstance(entry, ModelEntry) else None

    def refresh_models(self):
        self.evidence = read_model_evidence(self.root)
        models = discover_models(self.root)
        known = {entry.path for entry in models}
        models.extend(entry for entry in self.manual_models
                      if entry.path not in known and entry.path.is_file())
        candidate = self.evidence.selected_id
        preferred = next((i for i, m in enumerate(models)
                          if candidate and m.experiment_id == candidate), -1)
        self.candidate_available = preferred != -1
        for combo in (self.detection.model, self.compare.model_a, self.compare.model_b):
            previous = self._entry(combo)
            index = next((i for i, m in enumerate(models) if previous and m.path == previous.path), None)
            if index is None:
                if combo is self.compare.model_b:
                    index = next((i for i in reversed(range(len(models)))
                                  if i != self.compare.model_a.currentIndex()), -1)
                else:
                    # If the locked experiment is missing, let the user opt into another.
                    index = preferred if candidate else (0 if models else -1)
            blocked = combo.blockSignals(True)
            try:
                combo.clear()
                for i, entry in enumerate(models):
                    combo.addItem(entry.name, entry)
                    combo.setItemData(i, str(entry.path), Qt.ToolTipRole)
                combo.setCurrentIndex(index)
            finally:
                combo.blockSignals(blocked)

        self.compare.show_evidence(self.evidence)
        self._model_changed()
        empty = "暂无已完成的四类模型，请通过“选权重”选择兼容模型。"
        if not models:
            self.detection.progress.setText(empty)
        elif self.detection.progress.text() == empty:
            self.detection.progress.setText("模型列表已更新。")

    def _model_changed(self):
        candidate = self.evidence.selected_id
        if candidate:
            decision = f"部署候选：{candidate}（公开验证集锁定）"
            if not self.candidate_available:
                decision += f"；本机未发现 {candidate} 目录权重"
        else:
            decision = "正式候选未确认：" + self.evidence.problem
        selected = self._entry(self.detection.model)
        actual = (f"本次选择：{selected.experiment_id or '手选文件'} / {selected.path.name}（文件哈希未核验）"
                  if selected else "本次未选择权重，请选择本地文件后再检测。")
        self.detection.model_note.setText(f"{decision}  |  {actual}")
        for combo in (self.detection.model, self.compare.model_a, self.compare.model_b):
            entry = self._entry(combo)
            combo.setToolTip(str(entry.path) if entry else "请选择本地四类模型权重")
        self._sync_model_availability()

    def _sync_model_availability(self):
        if self.worker is not None:
            return
        valid = self._entry(self.detection.model) is not None
        for control in (self.detection.image_btn, self.detection.batch_btn,
                        self.detection.video_btn, self.detection.camera_btn):
            control.setEnabled(valid)
        a, b = self._entry(self.compare.model_a), self._entry(self.compare.model_b)
        self.compare.run.setEnabled(bool(a and b and a.path != b.path))

    def pick_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择四类 YOLOv8 权重", str(self.root / "weights"), "模型 (*.pt)")
        if not path:
            return
        entry = ModelEntry(f"自选 · {Path(path).stem}", Path(path).resolve())
        if all(x.path != entry.path for x in self.manual_models):
            self.manual_models.append(entry)
        self.refresh_models()
        for i in range(self.detection.model.count()):
            if self.detection.model.itemData(i).path == entry.path:
                self.detection.model.setCurrentIndex(i)
                break

    def pick_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择单张图片", "", IMAGE_FILTER)
        if path:
            self.start_images([path], "image")

    def pick_batch(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "选择批量图片", "", IMAGE_FILTER)
        if paths:
            self.start_images(paths, "batch")

    def pick_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", VIDEO_FILTER)
        if path:
            self.start_media("video", path)

    def pick_camera(self):
        index, ok = QInputDialog.getInt(self, "摄像头", "设备编号（通常为 0）", 0, 0, 9)
        if ok:
            self.start_media("camera", index)

    def _detection_job(self, mode, sources):
        model = self._entry(self.detection.model)
        if model is None:
            self.report_error("请先选择有效四类模型权重。")
            return False
        return self._start(Job(mode, (model,), tuple(sources), self.detection.conf.value(),
                               self.detection.device.currentData()))

    def start_images(self, paths, mode="image"):
        return self._detection_job(mode, tuple(str(p) for p in paths))

    def start_media(self, mode, source):
        return self._detection_job(mode, (source,))

    def start_compare(self):
        a, b = self._entry(self.compare.model_a), self._entry(self.compare.model_b)
        if not a or not b or a.path == b.path:
            self.report_error("请为对比选择两个不同的兼容模型。")
            return False
        if not self.compare.input_path:
            self.report_error("请先选择要对比的图片。")
            return False
        return self._start(Job("compare", (a, b), (self.compare.input_path,),
                               self.compare.conf.value(), self.compare.device.currentData()))

    def _start(self, job):
        if self.worker is not None:
            self.report_error("已有推理任务在运行，请先停止或等待完成。")
            return False
        if job.device == "0" and tracked_training_active(self.root):
            self.report_error("本项目的顺序训练进程仍在运行。请使用 CPU，避免占用训练 GPU。")
            return False
        self.worker = InferenceThread(job, self.detector_factory, self.capture_factory, self)
        self.detection.set_busy(True)
        self.compare.set_busy(True)
        self.detection.stop_btn.setEnabled(job.mode != "compare")
        self.compare.stop.setEnabled(job.mode == "compare")
        if job.mode == "compare":
            self.compare.reset()
        else:
            self.last_result = None
            self.saved_frames.clear()
            self.detection.original.display(None)
            self.detection.annotated.display(None)
            self.detection.reset_metrics()
            fill_table(self.detection.details, [])
            self.detection.status.setText("正在运行…")
        self.worker.result_ready.connect(self.receive_result)
        self.worker.progress.connect(self.report_progress)
        self.worker.failed.connect(self.report_error)
        self.worker.finished.connect(self.job_finished)
        self.worker.start()
        return True

    def report_progress(self, message):
        self.detection.progress.setText(message)
        self.statusBar().showMessage(message)

    def report_error(self, message):
        self.detection.progress.setText(f"错误：{message}")
        self.statusBar().showMessage(f"错误：{message}", 15000)

    def receive_result(self, payload):
        if payload["source_type"] == "compare":
            self.compare.show_result(payload)
            return
        self.last_result = payload
        self.detection.show_result(payload)
        if payload["source_type"] in {"image", "batch"}:
            try:
                self.store.save(payload)
            except Exception as exc:
                self.report_error(f"结果已生成，但历史记录写入失败：{exc}")

    def stop_job(self):
        if self.worker is not None:
            self.worker.stop()
            self.report_progress("正在停止，请等待当前帧/推理结束…")
            self.detection.stop_btn.setEnabled(False)
            self.compare.stop.setEnabled(False)

    def job_finished(self):
        finished = self.worker
        if finished is None:
            return
        self.worker = None
        self.detection.set_busy(False)
        self.compare.set_busy(False)
        self._sync_model_availability()
        if self.last_result:
            self.detection.save_img_btn.setEnabled(self.last_result["result"].get("annotated") is not None)
            self.detection.snapshot_btn.setEnabled(self.last_result["source_type"] in {"video", "camera"})
        if finished.outcome == "completed":
            self.report_progress("任务已完成")
        elif finished.outcome == "stopped":
            self.report_progress("任务已停止")
        self.history.refresh()
        self.statistics.refresh()
        finished.deleteLater()
        if self._close_pending:
            QTimer.singleShot(0, self.close)

    def save_snapshot(self):
        payload = self.last_result
        if payload is None or payload["source_type"] not in {"video", "camera"}:
            return
        key = (payload["source"], payload["frame_index"], payload["created_at"])
        if key in self.saved_frames:
            self.report_progress("当前帧已记录，避免重复保存。")
            return
        try:
            run_id = self.store.save(payload)
            self.saved_frames.add(key)
            self.report_progress(f"已保存当前帧，记录 #{run_id}（未跨帧去重）")
            if self.pages.currentWidget() is self.history:
                self.history.refresh()
        except Exception as exc:
            self.report_error(f"当前帧记录失败：{exc}")

    def save_image(self):
        payload = self.last_result
        if payload is None or payload["result"].get("annotated") is None:
            return
        # User chooses location; inference never automatically stores original photos.
        path, _ = QFileDialog.getSaveFileName(self, "保存识别结果图", "检测结果.png", "PNG (*.png);;JPEG (*.jpg)")
        if not path:
            return
        if not Path(path).suffix:
            path += ".png"
        if save_color(path, payload["result"]["annotated"]):
            self.report_progress(f"已保存结果图：{Path(path).name}")
        else:
            self.report_error("结果图保存失败，请检查文件格式及目录权限。")

    def closeEvent(self, event):
        if self.worker is not None:
            self._close_pending = True
            self.stop_job()
            event.ignore()
            return
        super().closeEvent(event)


def main(argv=None):
    parser = argparse.ArgumentParser(description="校园垃圾分类桌面系统")
    parser.add_argument("--db", default=None, help="本地历史记录数据库，默认仓库根目录 records.db")
    args = parser.parse_args(argv)
    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setApplicationName("校园垃圾智能分类")
    configure_ui_font(app)
    window = MainWindow(database=args.db)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
