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
from PyQt5.QtCore import Qt, QDate, QSize, QTimer, QRectF, QPoint
from PyQt5.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDateEdit, QDoubleSpinBox, QFileDialog,
    QFrame, QGridLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QMainWindow,
    QPushButton, QSlider, QSizePolicy, QSplitter, QStackedWidget, QTableWidget, QScrollArea, QMenu,
    QTableWidgetItem, QVBoxLayout, QWidget, QAbstractItemView,
)

from src.category_map import CATEGORY_INFO, CLASS_NAMES_ZH, COMMON_MISTAKES
from src.inference_worker import (
    InferenceThread, Job, default_capture, default_detector_factory, save_color,
)
from src.model_catalog import ModelEntry, discover_models, tracked_training_active
from src.model_evidence import LOCK_FILE, SUMMARY_FILE, read_model_evidence
from src.records import RecordFilter, Records
from src.ui_theme import PALETTE, STYLE, card, icon, polish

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
    # Register a local CJK serif explicitly: offscreen Qt cannot always discover
    # system fonts. Never fetch a proprietary display face or ship its files.
    serif_path = Path(r"C:\Windows\Fonts\simsun.ttc")
    if serif_path.is_file():
        QFontDatabase.addApplicationFont(str(serif_path))
    families = set(QFontDatabase().families())
    display = next((f for f in ("SimSun", "宋体", "Noto Serif CJK SC", "Source Han Serif SC")
                    if f in families), family)
    app.setProperty("campusDisplayFamily", display)
    app.setProperty("campusFontConfigured", True)


def label(text, name=""):
    widget = QLabel(text)
    if name:
        widget.setObjectName(name)
    if name in {"heading", "heroTitle", "sectionTitle", "navBrand", "value", "folio", "featureTitle", "heroScore"}:
        app = QApplication.instance()
        family = app.property("campusDisplayFamily") if app else None
        if family:
            font = QFont(str(family))
            font.setWeight(QFont.Normal)
            if name in {"heading", "heroTitle", "sectionTitle", "featureTitle"}:
                font.setLetterSpacing(QFont.AbsoluteSpacing, -.7)
            widget.setFont(font)
    # Running heads are deliberately one line; Qt otherwise shrinks them to a
    # three-line column in front of an expanding spacer, even in wide windows.
    widget.setWordWrap(name not in {"sectionLabel", "folio", "darkCaption"})
    return widget


def button(text, name="", glyph=None):
    widget = QPushButton(text)
    if name:
        widget.setObjectName(name)
    if glyph:
        widget.setIcon(icon(glyph))
        widget.setIconSize(QSize(18, 18))
    widget.setMinimumHeight(40)
    widget.setCursor(Qt.PointingHandCursor)
    return widget


# Running heads and page numbers unify the screens like sections in a field guide.
SECTIONS = {
    "智能检测": ("01", "DETECTION"), "检测记录": ("02", "HISTORY"),
    "数据统计": ("03", "STATISTICS"), "模型对比": ("04", "COMPARISON"),
    "分类知识": ("05", "FIELD GUIDE"),
}


def heading(title, subtitle):
    number, section = SECTIONS[title]
    frame = QFrame()
    frame.setObjectName("intro")
    block = QVBoxLayout(frame)
    block.setContentsMargins(0, 0, 0, 0)
    block.setSpacing(8)
    index = QHBoxLayout()
    index.addWidget(label("CAMPUS FIELDNOTES   /   " + section, "sectionLabel"))
    index.addStretch()
    index.addWidget(label(number + "  /  05", "folio"))
    block.addLayout(index)
    block.addWidget(label(title, "heading"))
    block.addWidget(label(subtitle, "subheading"))
    return frame


def page_layout(page):
    """Editorial pages: 1200px centered column, independent vertical scrolling."""
    page.setObjectName("page")
    shell = QVBoxLayout(page)
    shell.setContentsMargins(0, 0, 0, 0)
    page.scroller = QScrollArea()
    page.scroller.setObjectName("editorialScroll")
    page.scroller.setFrameShape(QFrame.NoFrame)
    page.scroller.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    page.scroller.setWidgetResizable(True)
    viewport = QWidget()
    viewport.setObjectName("scrollCanvas")
    centering = QHBoxLayout(viewport)
    centering.setContentsMargins(24, 0, 24, 0)
    page.content = QWidget()
    page.content.setObjectName("content")
    page.content.setMaximumWidth(1200)
    outer = QVBoxLayout(page.content)
    outer.setContentsMargins(0, 48, 0, 48)
    outer.setSpacing(32)
    centering.addWidget(page.content, 1, Qt.AlignTop)
    page.scroller.setWidget(viewport)
    shell.addWidget(page.scroller)
    return outer


def section_title(index, title, subtitle=""):
    frame = QWidget()
    row = QHBoxLayout(frame)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(16)
    row.addWidget(label(index, "sectionLabel"), 0, Qt.AlignVCenter)
    row.addWidget(label(title, "sectionTitle"), 0, Qt.AlignVCenter)
    if subtitle:
        row.addWidget(label(subtitle, "caption"), 1, Qt.AlignVCenter)
    else:
        row.addStretch()
    return frame


def jump_to(page, widget):
    # Use the real local scroll extent; no screen-specific pixel assumptions.
    position = widget.mapTo(page.scroller.widget(), QPoint(0, 0)).y()
    page.scroller.verticalScrollBar().setValue(max(0, position - 24))


def footer_band(text):
    box, inner = card(name="footerBand", margins=(32, 24, 32, 24), spacing=8)
    inner.addWidget(label("校园智分   /   LOCAL WORKSPACE", "darkTitle"))
    inner.addWidget(label(text, "darkCaption"))
    return box


def metric_tile(title, value="—"):
    frame, inner = card(name="metricCard", margins=(15, 10, 15, 10), spacing=3)
    inner.addWidget(label(title, "field"))
    counter = label(value, "value")
    inner.addWidget(counter)
    return frame, counter


class DataTable(QTableWidget):
    """Paint a passive empty state in the viewport without changing interaction."""
    empty_message = ""

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.empty_message and not self.rowCount() and self.viewport().height() >= 34:
            painter = QPainter(self.viewport())
            painter.setPen(QColor(PALETTE["muted"]))
            painter.drawText(self.viewport().rect().adjusted(8, 2, -8, -2),
                             Qt.AlignCenter | Qt.TextWordWrap, self.empty_message)
            painter.end()


class WrappedTable(DataTable):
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


def table(headers, wrapped=False, empty=""):
    widget = (WrappedTable if wrapped else DataTable)(0, len(headers))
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
    widget.empty_message = empty
    widget.setAccessibleDescription(empty)
    return widget


def fill_table(widget, rows):
    widget.setSortingEnabled(False)
    widget.setRowCount(len(rows))
    widget.setAccessibleDescription(widget.empty_message if not rows else "")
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
    def __init__(self, placeholder, mode="light", glyph="image"):
        super().__init__(placeholder)
        self.mode = mode
        self.glyph = glyph
        self.symbol = icon(glyph, PALETTE["dim" if mode == "dark" else "muted"], 60)
        self.placeholder = placeholder
        self._stored = None
        self.setObjectName("preview")
        self.setProperty("hasImage", False)
        self.setAccessibleName(placeholder)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(132, 116)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def paintEvent(self, event):
        if self._stored is not None:
            return super().paintEvent(event)
        # The registration grid and original vector symbol denote an empty
        # viewfinder. Never fabricate a frame, detection, confidence or score.
        dark = self.mode == "dark"
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        bounds = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        painter.setBrush(QColor(PALETTE["raised" if dark else "soft"]))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(bounds, 8, 8)
        edge = QColor(PALETTE["darkrule" if dark else "rule"])
        painter.setPen(QPen(edge, 1))
        cx, cy = bounds.center().x(), bounds.center().y()
        # A sparse dot field scales with the actual pane, not with a bitmap.
        for x in range(16, self.width()-8, 20):
            for y in range(16, self.height()-8, 20):
                painter.drawPoint(x, y)
        size = min(52, max(30, int(self.height() * .24)))
        self.symbol.paint(painter, int(cx-size/2), int(cy-size/2-10), size, size)
        painter.setPen(QColor(PALETTE["ondark" if dark else "body"]))
        painter.drawText(QRectF(4, cy+size/2-4, self.width()-8, 25),
                         Qt.AlignCenter, self.placeholder)
        painter.end()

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
        # 6:6 hero: actual model/evidence data, never invented demo scores.
        hero = QWidget()
        hero.setObjectName("hero")
        hero_row = QHBoxLayout(hero)
        hero_row.setContentsMargins(0, 16, 0, 16)
        hero_row.setSpacing(48)
        left = QWidget()
        left_column = QVBoxLayout(left)
        left_column.setContentsMargins(0, 24, 0, 24)
        left_column.setSpacing(16)
        left_column.addWidget(label("01  /  智能检测", "sectionLabel"))
        self.hero_title = label("每一件垃圾，\n都有正确去处。", "heroTitle")
        left_column.addWidget(self.hero_title)
        left_column.addWidget(label("识别校园中的四类垃圾。查看原图、目标位置与置信度，并获得投放建议。全程在本机处理。", "heroBody"))
        self.hero_cta = button("打开检测工作台", "primary")
        self.hero_cta.setMinimumWidth(166)
        self.hero_cta.clicked.connect(lambda: jump_to(self, self.workflow_anchor))
        left_column.addWidget(self.hero_cta, 0, Qt.AlignLeft)
        left_column.addStretch()
        hero_row.addWidget(left, 1)
        featured, featured_layout = card(name="heroFeature", margins=(32, 32, 32, 32), spacing=16)
        featured.setMinimumHeight(292)
        featured_layout.addWidget(label("DEPLOYMENT   /   当前部署候选", "darkCaption"))
        self.hero_model = label("正在读取选型记录", "heroScore")
        featured_layout.addWidget(self.hero_model)
        self.hero_metrics = label("等待评估证据", "darkTitle")
        featured_layout.addWidget(self.hero_metrics)
        rule = QFrame()
        rule.setObjectName("darkRule")
        rule.setFixedHeight(1)
        featured_layout.addWidget(rule)
        self.hero_state = label("未选择权重", "darkCaption")
        featured_layout.addWidget(self.hero_state)
        featured_layout.addWidget(label("公开四分类评估 · 不代表校园实拍精度", "darkCaption"))
        featured_layout.addStretch()
        featured.setToolTip(f"选型依据：{LOCK_FILE.as_posix()}\n评估汇总：{SUMMARY_FILE.as_posix()}")
        hero_row.addWidget(featured, 1)
        outer.addWidget(hero)

        strip = QHBoxLayout()
        strip.setSpacing(16)
        for no, title, detail in (("01", "导入素材", "支持图片、批量、视频及摄像头"),
                                  ("02", "本地识别", "自选权重、阈值与计算设备"),
                                  ("03", "查看结果", "目标框、类别和投放建议")):
            feature, contents = card(name="featureCard", margins=(24, 20, 24, 20), spacing=8)
            contents.addWidget(label(no, "sectionLabel"))
            contents.addWidget(label(title, "featureTitle"))
            contents.addWidget(label(detail, "caption"))
            strip.addWidget(feature, 1)
        outer.addLayout(strip)
        outer.addSpacing(16)

        self.workflow_anchor = section_title("01", "检测工作台", "配置模型后，选择输入来源即可识别")
        outer.addWidget(self.workflow_anchor)
        config, config_layout = card(name="settingsCard", margins=(24, 20, 24, 20), spacing=12)
        settings = QGridLayout()
        settings.setHorizontalSpacing(12)
        settings.setVerticalSpacing(8)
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
        row = QHBoxLayout()
        row.setSpacing(8)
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
        go_result = button("查看结果 ↓", "textButton")
        go_result.clicked.connect(lambda: jump_to(self, self.result_anchor))
        row.addWidget(go_result)
        config_layout.addLayout(row)
        self.progress = label("就绪 · 默认使用 CPU", "notice")
        config_layout.addWidget(self.progress)
        outer.addWidget(config)

        spread, spread_layout = card(name="visionSpread", margins=(24, 20, 24, 24), spacing=16)
        spread_title = QHBoxLayout()
        spread_title.addWidget(label("实时视觉工作区", "darkTitle"))
        spread_title.addStretch()
        spread_title.addWidget(label("LOCAL  /  ORIGINAL + DETECTION", "darkCaption"))
        spread_layout.addLayout(spread_title)
        vision = QSplitter(Qt.Horizontal)
        vision.setChildrenCollapsible(False)
        self.original = Preview("等待导入图像", "dark", "image")
        self.annotated = Preview("等待识别结果", "dark", "scan")
        for no, title, pane in (("01 / INPUT", "原始画面", self.original),
                                ("02 / OUTPUT", "识别结果", self.annotated)):
            frame, layout = card(name="previewLeaf", margins=(0, 0, 0, 0), spacing=8)
            strip = QHBoxLayout()
            strip.addWidget(label(title, "darkTitle"))
            strip.addStretch()
            strip.addWidget(label(no, "darkCaption"))
            layout.addLayout(strip)
            pane.setMinimumHeight(236)
            layout.addWidget(pane, 1)
            vision.addWidget(frame)
        vision.setSizes([450, 450])
        spread_layout.addWidget(vision, 1)
        # Media controls live immediately under the two previews, never in the
        # summary table. Numbers refer to *displayed* frames, not decoder offsets.
        self.media_strip = QFrame()
        self.media_strip.setObjectName("settingsCard")
        media = QHBoxLayout(self.media_strip)
        media.setContentsMargins(12, 8, 12, 8)
        media.setSpacing(8)
        self.video_controls = QWidget()
        transport = QHBoxLayout(self.video_controls)
        transport.setContentsMargins(0, 0, 0, 0)
        transport.setSpacing(8)
        self.pause_btn = button("暂停")
        self.prev_btn = button("上一帧")
        self.next_btn = button("下一帧")
        self.timeline = QSlider(Qt.Horizontal)
        self.timeline.setAccessibleName("视频帧进度")
        self.timeline.setToolTip("拖动时冻结画面；松开后定位并保持暂停。也可用方向键选帧。")
        self.timeline.setRange(1, 1)
        self.timeline.setSingleStep(1)
        self.frame_label = label("— / — 帧", "field")
        self.frame_label.setWordWrap(False)
        for control in (self.pause_btn, self.prev_btn, self.timeline, self.next_btn, self.frame_label):
            transport.addWidget(control, int(control is self.timeline))
        media.addWidget(self.video_controls, 1)
        media.addWidget(self.snapshot_btn)
        spread_layout.addWidget(self.media_strip)
        self.media_strip.hide()
        self.pause_btn.clicked.connect(host.toggle_video_pause)
        self.prev_btn.clicked.connect(lambda: host.step_video(-1))
        self.next_btn.clicked.connect(lambda: host.step_video(1))
        self.timeline.sliderPressed.connect(host.begin_video_drag)
        self.timeline.valueChanged.connect(host.video_slider_changed)
        self.timeline.sliderReleased.connect(host.end_video_drag)
        outer.addWidget(spread)
        self.result_anchor = section_title("02", "检测结果与投放建议", "查看当前输入的目标与处理速率")
        outer.addWidget(self.result_anchor)
        metrics = QHBoxLayout()
        metrics.setSpacing(24)
        latency_card, self.latency_value = metric_tile("推理耗时")
        fps_card, self.fps_value = metric_tile("处理 FPS")
        count_card, self.count_value = metric_tile("当前检测数")
        for panel in (latency_card, fps_card, count_card):
            metrics.addWidget(panel, 1)
        outer.addLayout(metrics)
        self.metric = label("耗时 — ms · 处理 FPS — · 检测数 —")
        self.metric.setParent(self)
        self.metric.hide()

        detail, detail_layout = card(name="card", margins=(24, 20, 24, 24), spacing=16)
        result_header = QHBoxLayout()
        self.status = label("尚未检测", "status")
        result_header.addWidget(self.status, 1)
        result_header.addWidget(self.save_img_btn)
        detail_layout.addLayout(result_header)
        self.details = table(["类别", "置信度", "坐标(px)", "投放建议"], wrapped=True,
                             empty="暂无检测目标 · 识别后查看投放建议")
        self.details.horizontalHeaderItem(2).setToolTip("边界框坐标：x1, y1, x2, y2（像素）")
        self.details.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.details.setMinimumHeight(180)
        detail_layout.addWidget(self.details, 1)
        outer.addWidget(detail)
        outer.addWidget(footer_band("单图和批量图片自动记录历史。视频／摄像头仅保存选定帧；检测数不等于去重后的垃圾实物数。"))
        outer.addStretch()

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
        self.status.setProperty("review", bool(result.get("need_review")))
        polish(self.status)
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

        filters, filter_layout = card(name="settingsCard", margins=(24, 24, 24, 24), spacing=16)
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
        actions = QHBoxLayout()
        actions.addWidget(refresh)
        actions.addWidget(export)
        actions.addStretch()
        filter_layout.addLayout(controls)
        filter_layout.addLayout(actions)
        controls.setColumnStretch(1, 1)
        controls.setColumnStretch(2, 1)
        outer.addWidget(filters)
        self.hint = label("暂无记录", "notice")
        outer.addWidget(section_title("01", "本地记录档案"))
        outer.addWidget(self.hint)
        self.records = table(["编号", "时间", "来源", "文件", "模型", "状态", "耗时(ms)", "检测数"],
                             empty="没有匹配记录 · 完成一次图片检测，或调整筛选条件")
        self.objects = table(["类别", "置信度", "x1", "y1", "x2", "y2"],
                             empty="选中有检测框的记录后显示目标明细")
        self.records.horizontalHeader().setStretchLastSection(False)
        self.records.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.objects.horizontalHeader().setStretchLastSection(False)
        self.objects.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        history_card, history_layout = card(name="card", margins=(24, 24, 24, 24))
        self.records.setMinimumHeight(302)
        history_layout.addWidget(self.records, 1)
        detail_link = button("查看所选明细 ↓", "textButton")
        detail_link.clicked.connect(lambda: jump_to(self, self.detail_anchor))
        history_layout.addWidget(detail_link, 0, Qt.AlignRight)
        outer.addWidget(history_card)
        self.detail_anchor = section_title("02", "所选记录 · 目标明细", "点击上方记录行，查看边界框和置信度")
        outer.addWidget(self.detail_anchor)
        detail, detail_layout = card(name="card", margins=(24, 24, 24, 24))
        self.objects.setMinimumHeight(176)
        detail_layout.addWidget(self.objects, 1)
        outer.addWidget(detail)
        outer.addWidget(footer_band("本地 SQLite 保存识别记录，支持按筛选范围导出 CSV，不自动上传。"))
        outer.addStretch()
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
        self.fig = Figure(figsize=(9, 4.7), facecolor=PALETTE["canvas"])
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumHeight(410)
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

        summary_band, summary_layout = card(name="featureCard", margins=(32, 24, 32, 24), spacing=16)
        summary_layout.addWidget(label("01  /  RECORDS OVERVIEW", "sectionLabel"))
        metrics = QHBoxLayout()
        metrics.setSpacing(32)
        values = []
        for title, initial in (("匹配检测记录", "0"), ("检测目标合计", "0"), ("已出现垃圾类别", "0 / 4")):
            panel = QWidget()
            col = QVBoxLayout(panel)
            col.setContentsMargins(0, 0, 0, 0)
            col.setSpacing(8)
            value = label(initial, "heading")
            values.append(value)
            col.addWidget(value)
            col.addWidget(label(title, "caption"))
            metrics.addWidget(panel, 1)
        self.summary, self.objects_value, self.classes_value = values
        summary_layout.addLayout(metrics)
        outer.addWidget(summary_band)
        outer.addWidget(section_title("02", "四类检测分布", "以已保存记录中的检测框为单位"))
        chart, chart_layout = card(name="card", margins=(32, 24, 32, 24))
        chart_layout.addWidget(self.canvas, 1)
        outer.addWidget(chart)
        outer.addWidget(footer_band("统计口径：仅计入已保存记录。视频／摄像头选择保存的不同帧可能重复包含同一目标，不能视为去重后的垃圾件数。"))
        outer.addStretch()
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
        for axis in (left, right):
            axis.set_facecolor(PALETTE["canvas"])
        labels = CLASS_NAMES_ZH
        colors = [CATEGORY_INFO[i]["color_hex"] for i in range(4)]
        bars = left.barh(list(range(4)), counts, color=colors, height=.52, zorder=3)
        left.set_yticks(list(range(4)), labels=labels, fontproperties=self.font)
        left.invert_yaxis()
        left.set_title("各类别检测数量", loc="left", fontproperties=self.font, fontsize=12, color=PALETTE["ink"], pad=15)
        left.set_xlim(0, max(1, max(counts) * 1.32))
        from matplotlib.ticker import MaxNLocator
        left.xaxis.set_major_locator(MaxNLocator(integer=True))
        left.grid(axis="x", color=PALETTE["rule"], linewidth=.8, zorder=0)
        left.set_axisbelow(True)
        left.tick_params(axis="both", colors=PALETTE["muted"], length=0, labelsize=10, pad=7)
        for spine in left.spines.values():
            spine.set_visible(False)
        for rect, count in zip(bars, counts):
            left.text(count, rect.get_y() + rect.get_height() / 2, f"  {count}", va="center", color=PALETTE["body"], fontsize=10)
        total = sum(counts)
        if total:
            visible = [i for i, n in enumerate(counts) if n]
            wedges, _ = right.pie([counts[i] for i in visible], colors=[colors[i] for i in visible],
                                  startangle=90, counterclock=False,
                                  wedgeprops={"width": .34, "edgecolor": PALETTE["canvas"], "linewidth": 2})
            right.text(0, .10, f"{total:,}", ha="center", va="center", color=PALETTE["ink"], fontsize=24)
            right.text(0, -.18, "检测总数", ha="center", va="center", color=PALETTE["muted"], fontproperties=self.font, fontsize=10)
            legend = [f"{labels[i]} {counts[i] / total:.1%}" for i in visible]
            right.legend(wedges, legend, loc="upper center", bbox_to_anchor=(.5,-.06), ncol=2,
                         frameon=False, prop=self.font, labelcolor=PALETTE["body"], fontsize=10,
                         handlelength=1.1, columnspacing=1.2)
        else:
            right.pie([1], colors=[PALETTE["card"]], wedgeprops={"width": .28, "edgecolor": PALETTE["canvas"]})
            right.text(0, 0, "暂无数据", ha="center", va="center", color=PALETTE["muted"], fontproperties=self.font)
        right.set_title("类别占比", loc="left", fontproperties=self.font, fontsize=12, color=PALETTE["ink"], pad=15)
        self.fig.subplots_adjust(left=.16, right=.96, top=.82, bottom=.19, wspace=.32)
        self.canvas.draw_idle()


class ComparePage(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.input_path = None
        outer = page_layout(self)
        outer.addWidget(heading("模型对比", "同一图片、阈值与设备下顺序推理，对比当前结果与单次耗时"))
        feature, feature_layout = card(name="heroFeature", margins=(32, 24, 32, 24), spacing=8)
        feature_layout.addWidget(label("公开评估依据  /  SELECTION LOCK", "darkCaption"))
        self.evidence_note = label("", "evidence")
        self.evidence_note.setTextFormat(Qt.PlainText)
        sources = f"选型依据：{LOCK_FILE.as_posix()}\n评估汇总：{SUMMARY_FILE.as_posix()}"
        self.evidence_note.setToolTip(sources)
        self.evidence_note.setAccessibleDescription(sources)
        feature_layout.addWidget(self.evidence_note)
        outer.addWidget(feature)
        self.compare_anchor = section_title("01", "同图实测", "选择两份不同权重，统一输入与设备")
        outer.addWidget(self.compare_anchor)
        config, config_layout = card(name="settingsCard", margins=(24, 20, 24, 20), spacing=12)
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
        controls = QHBoxLayout()
        controls.setSpacing(12)
        controls.addWidget(label("置信度", "field"))
        controls.addWidget(self.conf)
        controls.addWidget(label("计算设备", "field"))
        controls.addWidget(self.device)
        controls.addStretch()
        self.pick = button("选择图片", glyph="image")
        self.run = button("开始对比", "primary", "compare")
        self.stop = button("停止", "stop", "stop")
        self.file_label = label("未选择图片", "badge")
        self.file_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        controls.addWidget(self.pick)
        controls.addWidget(self.run)
        controls.addWidget(self.stop)
        config_layout.addLayout(controls)
        config_layout.addWidget(self.file_label)
        outer.addWidget(config)
        self.displays = {}
        self.metrics = {}
        self.detail_tables = {}
        panes = QHBoxLayout()
        panes.setSpacing(24)
        for side, model in (("A", self.model_a), ("B", self.model_b)):
            box, group = card(name="modelCard", margins=(24, 24, 24, 24), spacing=16)
            group.addWidget(label(f"MODEL   /   {side}", "sectionLabel"))
            group.addWidget(label(f"模型 {side}", "featureTitle"))
            group.addWidget(model)
            self.displays[side] = Preview("等待推理结果", "light", "compare")
            self.displays[side].setMinimumHeight(214)
            self.metrics[side] = label("尚未开始对比", "metric")
            self.detail_tables[side] = table(["类别", "置信度", "边界框"], empty="当前图片的检测明细")
            self.detail_tables[side].setMinimumHeight(152)
            group.addWidget(self.displays[side], 1)
            group.addWidget(self.metrics[side])
            group.addWidget(self.detail_tables[side], 1)
            panes.addWidget(box, 1)
        outer.addLayout(panes)
        outer.addWidget(footer_band("正式评估来自已发布的汇总表；同图推理的耗时和检测框不能替代数据集 mAP。"))
        outer.addStretch()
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
        outer.addWidget(heading("分类知识", "一本简明的校园垃圾分类手册。四类范围、实例与投放建议均来自本地分类定义。"))
        self.categories = QGridLayout()
        self.categories.setHorizontalSpacing(24)
        self.categories.setVerticalSpacing(24)
        self.feature_tiles = []
        for cid, info in CATEGORY_INFO.items():
            tile, inner = card(name="categoryCard", margins=(32, 24, 32, 24), spacing=12)
            top = QHBoxLayout()
            marker = QFrame()
            marker.setFixedSize(14, 14)
            marker.setStyleSheet(f"background:{info['color_hex']}; border-radius:7px;")
            top.addWidget(marker)
            top.addStretch()
            top.addWidget(label(f"FIELD CARD    {cid + 1:02d}", "sectionLabel"))
            inner.addLayout(top)
            inner.addWidget(label(info["zh"], "featureTitle"))
            inner.addWidget(label("示例 · " + "、".join(info["examples"]), "caption"))
            inner.addWidget(label(info["advice"]))
            inner.addStretch()
            self.feature_tiles.append(tile)
        self._columns = 0
        self.reflow(3)
        outer.addLayout(self.categories)
        outer.addSpacing(16)
        callout, callout_inner = card(name="calloutCard", margins=(32, 32, 32, 32), spacing=8)
        callout_inner.addWidget(label("拿不准的时候，先核对再投放。", "sectionTitle"))
        callout_inner.addWidget(label("易错物品参考 · 仅供人工分类判断，不代表模型能够自动识别这些具体物品。", "heroBody"))
        outer.addWidget(callout)
        outer.addWidget(section_title("02", "常见易错物品"))
        tips_card, tips_layout = card(name="card", margins=(24, 24, 24, 24))
        self.tips = table(["物品", "参考类别", "判断说明"], wrapped=True)
        fill_table(self.tips, [(key, CLASS_NAMES_ZH[val["id"]], val["note"]) for key, val in COMMON_MISTAKES.items()])
        self.tips.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.tips.schedule_fit()
        self.tips.setMinimumHeight(340)
        tips_layout.addWidget(self.tips, 1)
        outer.addWidget(tips_card)
        outer.addWidget(footer_band("请以本地垃圾分类规定和人工核对为准，模型仅提供识别辅助。"))
        outer.addStretch()

    def reflow(self, columns):
        if columns == self._columns:
            return
        self._columns = columns
        for i in range(3):
            self.categories.setColumnStretch(i, int(i < columns))
        for i, tile in enumerate(self.feature_tiles):
            self.categories.removeWidget(tile)
            self.categories.addWidget(tile, i // columns, i % columns)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "feature_tiles"):
            self.reflow(3 if event.size().width() >= 1100 else 2)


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
        self._reset_video()
        self.manual_models = []
        self._close_pending = False

        self.setWindowTitle("校园垃圾智能分类识别系统")
        self.setWindowIcon(icon("brand", PALETTE["ink"], 34))
        self.resize(1320, 830)
        self.setMinimumSize(980, 660)
        central = QWidget()
        central.setObjectName("shell")
        shell = QVBoxLayout(central)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        self.nav = QWidget()
        self.nav.setObjectName("nav")
        self.nav.setFixedHeight(64)
        header = QHBoxLayout(self.nav)
        header.setContentsMargins(24, 0, 24, 0)
        bar = QWidget()
        bar.setMaximumWidth(1200)
        nav_layout = QHBoxLayout(bar)
        nav_layout.setContentsMargins(0, 0, 0, 0)
        nav_layout.setSpacing(12)
        self.logo = QLabel()
        self.logo.setPixmap(icon("brand", PALETTE["ink"], 28).pixmap(28, 28))
        self.logo.setFixedSize(34, 36)
        self.logo.setAlignment(Qt.AlignCenter)
        nav_layout.addWidget(self.logo)
        self.brand = label("校园智分", "navBrand")
        self.brand.setWordWrap(False)
        nav_layout.addWidget(self.brand)
        nav_layout.addSpacing(16)

        self.pages = QStackedWidget()
        self.pages.setObjectName("pages")
        self.detection = DetectionPage(self)
        self.history = HistoryPage(self)
        self.statistics = StatsPage(self)
        self.compare = ComparePage(self)
        self.knowledge = KnowledgePage()
        self.nav_buttons = []
        self.nav_labels = []
        self.compact_menu = button("导航", "menuButton")
        self.menu = QMenu(self.compact_menu)
        self.compact_menu.setMenu(self.menu)
        self.compact_menu.setAccessibleName("页面导航")
        self.compact_menu.setToolTip("打开五个页面的导航菜单")
        self.nav_actions = []
        for title, glyph, pane in (("智能检测", "scan", self.detection), ("检测记录", "history", self.history),
                                    ("数据统计", "stats", self.statistics), ("模型对比", "compare", self.compare),
                                    ("分类知识", "book", self.knowledge)):
            index = self.pages.addWidget(pane)
            btn = button(title, "navButton")
            btn.setCheckable(True)
            btn.setToolTip(title)
            btn.setAccessibleName(title)
            btn.clicked.connect(lambda checked=False, i=index: self.select_page(i))
            self.nav_buttons.append(btn)
            self.nav_labels.append(title)
            nav_layout.addWidget(btn)
            action = self.menu.addAction(icon(glyph), title)
            action.triggered.connect(lambda checked=False, i=index: self.select_page(i))
            action.setCheckable(True)
            self.nav_actions.append(action)
        nav_layout.addWidget(self.compact_menu)
        nav_layout.addStretch()
        self.local_badge = label("●  本地运行", "caption")
        self.local_badge.setWordWrap(False)
        nav_layout.addWidget(self.local_badge)
        self.nav_start = button("开始识别", "primary")
        self.nav_start.clicked.connect(self.open_detection)
        nav_layout.addWidget(self.nav_start)
        header.addWidget(bar, 1)
        self._nav_compact = None
        shell.addWidget(self.nav)
        shell.addWidget(self.pages, 1)
        self.setCentralWidget(central)
        self.setStyleSheet(STYLE)
        for combo in (self.detection.model, self.compare.model_a, self.compare.model_b):
            combo.currentIndexChanged.connect(self._model_changed)
        self.refresh_models()
        self.select_page(0)
        self.set_navigation_compact(self.width() < 1100)
        # Focus the first hero action, not a widget below the first viewport.
        self.detection.hero_cta.setFocus(Qt.OtherFocusReason)
        self.statusBar().showMessage("就绪 · 默认 CPU 推理；训练期间请勿选择 CUDA。")

    def set_navigation_compact(self, compact):
        compact = bool(compact)
        if compact == self._nav_compact:
            return
        self._nav_compact = compact
        for btn in self.nav_buttons:
            btn.setVisible(not compact)
        self.compact_menu.setVisible(compact)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "_nav_compact"):
            self.set_navigation_compact(event.size().width() < 1100)

    def open_detection(self):
        self.select_page(0)
        jump_to(self.detection, self.detection.workflow_anchor)

    def select_page(self, index):
        self.pages.setCurrentIndex(index)
        for i, (btn, action) in enumerate(zip(self.nav_buttons, self.nav_actions)):
            btn.setChecked(i == index)
            action.setChecked(i == index)
        self.compact_menu.setText(self.nav_labels[index] + " · 导航")
        self.pages.currentWidget().scroller.verticalScrollBar().setValue(0)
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
        self.detection.hero_model.setText(candidate or "尚未确认")
        if self.evidence.val and self.evidence.test:
            self.detection.hero_metrics.setText(
                f"公开验证 · {self.evidence.val.images} 张\n"
                f"mAP50 {self.evidence.val.map50:.2%}    /    mAP50-95 {self.evidence.val.map50_95:.2%}")
        else:
            self.detection.hero_metrics.setText("正式评估不可显示：" + self.evidence.problem)
        self.detection.hero_state.setText(f"{decision}\n{actual}")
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

    def _reset_video(self):
        self._video_epoch = 0
        self._video_total = 0
        self._video_seekable = False
        self._video_paused = self._video_dragging = self._video_stopping = False
        self._video_pending = None

    def _current_video(self):
        return self.worker is not None and self.worker.job.mode == "video" and not self._video_stopping

    def _displayed_video_index(self):
        p = self.last_result
        return p["frame_index"] if p and p["source_type"] == "video" else 0

    def _sync_video_controls(self):
        d = self.detection
        index = self._displayed_video_index()
        active = self._current_video() and bool(index)
        seekable = active and self._video_seekable
        pending = self._video_pending is not None or self._video_dragging
        selected = self._video_pending if self._video_pending is not None else index
        d.pause_btn.setText("继续" if self._video_paused else "暂停")
        d.pause_btn.setEnabled(active and not pending)
        d.timeline.setEnabled(seekable)
        d.prev_btn.setEnabled(seekable and not self._video_dragging and selected > 1)
        d.next_btn.setEnabled(seekable and not self._video_dragging and selected < self._video_total)
        blocked = d.timeline.blockSignals(True)
        try:
            d.timeline.setRange(1, max(1, self._video_total))
            if not self._video_dragging:
                d.timeline.setValue(max(1, selected))
        finally:
            d.timeline.blockSignals(blocked)
        total = str(self._video_total) if self._video_total else "未知"
        text = f"{index or '—'} / {total} 帧"
        if pending:
            target = d.timeline.sliderPosition() if self._video_dragging else selected
            text += f"  → {target}"
        d.frame_label.setText(text)
        # Until the actual selected bitmap + inference arrive as one payload,
        # nothing under the thumb is eligible to save.
        if index and self.last_result:
            d.snapshot_btn.setEnabled(not pending and not self._video_stopping)
            d.save_img_btn.setEnabled(not pending and not self._video_stopping
                                      and self.last_result["result"].get("annotated") is not None)

    def video_metadata(self, total):
        if self.sender() is not self.worker or not self._current_video():
            return
        self._video_total = total
        self._video_seekable = total > 0
        self._sync_video_controls()

    def toggle_video_pause(self):
        index = self._displayed_video_index()
        if not self._current_video() or not index or self._video_dragging or self._video_pending is not None:
            return
        self._video_paused = not self._video_paused
        target = None if self._video_paused else index + 1
        self._video_epoch = self.worker.video_command(paused=self._video_paused, target=target)
        self._sync_video_controls()
        self.report_progress("视频已暂停。" if self._video_paused else "继续顺序播放。")

    def begin_video_drag(self):
        if not self._current_video() or not self._video_seekable or not self._displayed_video_index():
            return
        self._video_dragging = self._video_paused = True
        self._video_pending = None
        self._video_epoch = self.worker.video_command(paused=True)
        self._sync_video_controls()
        self.report_progress("画面已冻结；松开滑块以定位目标帧。")

    def video_slider_changed(self, value):
        if self._video_dragging:
            self._sync_video_controls()
        else:
            self._seek_video(value)  # keyboard or groove click

    def end_video_drag(self):
        if self._video_dragging:
            self._video_dragging = False
            self._seek_video(self.detection.timeline.sliderPosition())

    def step_video(self, delta):
        index = self._video_pending if self._video_pending is not None else self._displayed_video_index()
        if index and not self._video_dragging:
            self._seek_video(index + delta)

    def _seek_video(self, index):
        if not self._current_video() or not self._video_seekable or not self._displayed_video_index():
            return
        target = max(1, min(index, self._video_total))
        self._video_paused, self._video_pending = True, target
        self._video_epoch = self.worker.video_command(paused=True, target=target)
        self._sync_video_controls()
        self.report_progress(f"正在定位第 {target} 帧…")

    def video_seek_error(self, epoch, message):
        if self.sender() is not self.worker or not self._current_video() or epoch != self._video_epoch:
            return
        self._video_pending = None
        self._video_seekable = False
        self._sync_video_controls()
        self.report_progress(message)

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
        self.worker = InferenceThread(job, self.detector_factory, self.capture_factory, self,
                                      sync_video=job.mode == "video")
        if job.mode != "compare":
            self._reset_video()
            self.detection.media_strip.setVisible(job.mode in {"video", "camera"})
            self.detection.video_controls.setVisible(job.mode == "video")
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
        if job.mode == "video":
            self._sync_video_controls()
            self.worker.video_opened.connect(self.video_metadata)
            self.worker.video_seek_failed.connect(self.video_seek_error)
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
        if payload["source_type"] == "video":
            if (self.sender() is not self.worker or not self._current_video()
                    or payload["video_epoch"] != self._video_epoch or self._video_dragging
                    or (self._video_pending is not None and payload["frame_index"] != self._video_pending)):
                return
            was_seeking = self._video_pending is not None
            self._video_pending = None
        if payload["source_type"] == "compare":
            self.compare.show_result(payload)
            return
        self.last_result = payload
        self.detection.show_result(payload)
        if payload["source_type"] == "video":
            self._sync_video_controls()
            self.worker.video_presented(payload["video_epoch"], payload["frame_index"])
            if was_seeking:
                self.report_progress(f"已定位第 {payload['frame_index']} 帧，保持暂停。")
        if payload["source_type"] in {"image", "batch"}:
            try:
                self.store.save(payload)
            except Exception as exc:
                self.report_error(f"结果已生成，但历史记录写入失败：{exc}")

    def stop_job(self):
        if self.worker is not None:
            if self.worker.job.mode == "video":
                self._video_stopping = True
                self._sync_video_controls()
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
        if finished.job.mode == "video":
            self._video_pending = None
            self._video_dragging = self._video_paused = self._video_stopping = False
            self._sync_video_controls()  # final displayed result remains recordable after EOF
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
        if payload["source_type"] == "video" and (
                self._video_dragging or self._video_pending is not None or self._video_stopping):
            return
        # Set is reset for each new media job. Re-seeking the same ordinal may
        # yield a different prediction timestamp but must not create a second row.
        key = (payload["source_type"], payload["source"], payload["frame_index"])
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
        if payload and payload["source_type"] == "video" and (
                self._video_dragging or self._video_pending is not None or self._video_stopping):
            return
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
