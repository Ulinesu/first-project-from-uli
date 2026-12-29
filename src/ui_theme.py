"""Visual tokens and original vector icons for the Campus Waste AI desktop UI.

Gemini-inspired principles from the locally installed gemini-design reference:
calm tonal surfaces, restrained sky accents, generous space and rounded action
controls. The artwork, labels and layout are specific to this application.
"""
from pathlib import Path
from PyQt5.QtCore import QByteArray, Qt
from PyQt5.QtGui import QIcon, QPainter, QPixmap
from PyQt5.QtSvg import QSvgRenderer
from PyQt5.QtWidgets import QFrame, QLabel, QVBoxLayout

CANVAS = "#f8f8f7"
SURFACE = "#ffffff"
INK = "#202426"
MUTED = "#5f666b"
ACCENT = "#9dd2ff"
LINK = "#0b57d0"
CHIP = "#edf0f2"

ASSETS = Path(__file__).resolve().with_name("ui_assets").as_posix()

STYLE = """
QMainWindow, QWidget#shell, QStackedWidget#pages, QWidget#page {
    background:#f8f8f7; color:#202426;
}
QWidget { font-size:14px; color:#202426; }
QLabel { background:transparent; }
QFrame#card, QFrame#metricCard, QFrame#categoryCard {
    background:#ffffff; border:none; border-radius:18px;
}
QFrame#intro {
    background:qradialgradient(cx:0.86, cy:0.3, radius:0.9, fx:0.86, fy:0.3,
        stop:0 #e4f1fc, stop:0.55 #f8f8f7, stop:1 #f8f8f7);
    border-radius:18px;
}
QWidget#nav { background:#ffffff; }
QWidget#nav QLabel { color:#202426; }
QLabel#navBrand { font-size:20px; font-weight:600; }
QLabel#navSub, QLabel#muted, QLabel#caption {
    color:#5f666b; font-size:12px;
}
QLabel#heading { font-size:29px; font-weight:400; color:#202426; }
QLabel#subheading { color:#4d565d; font-size:14px; }
QLabel#cardTitle { font-size:16px; font-weight:600; }
QLabel#field { color:#545e65; font-size:12px; font-weight:500; }
QLabel#value { font-size:25px; font-weight:500; color:#202426; }
QLabel#metric { font-size:14px; color:#0b57d0; font-weight:500; }
QLabel#status { color:#45565e; font-size:13px; }
QLabel#notice {
    background:#eaf2f8; color:#314c60; border-radius:12px; padding:8px 12px;
}
QLabel#badge {
    background:#eaf2f8; color:#334c60; border-radius:12px; padding:6px 10px;
    font-size:12px; font-weight:500;
}
QLabel#preview { background:#edf1f3; color:#596771; border-radius:14px; padding:5px; }
QLabel#preview[hasImage="true"] { background:#25313a; color:#ffffff; padding:0px; }
QPushButton {
    background:#edf0f2; border:1px solid transparent; border-radius:18px;
    padding:8px 13px; color:#252a2e; min-height:19px; font-weight:500;
}
QPushButton:hover { background:#e0e6ea; }
QPushButton:pressed { background:#d4dfe6; }
QPushButton:focus { border-color:#0b57d0; }
QPushButton:disabled { color:#899198; background:#f2f3f4; }
QPushButton#primary { background:#9dd2ff; color:#18232c; }
QPushButton#primary:hover { background:#86c6fb; }
QPushButton#primary:pressed { background:#75b9f0; }
QPushButton#primary:focus { border-color:#0b57d0; }
QPushButton#primary:disabled { background:#e3edf4; color:#8999a5; }
QPushButton#stop { color:#a83434; }
QPushButton#stop:disabled { color:#899198; }
QPushButton#navButton {
    background:transparent; border:1px solid transparent; text-align:left;
    padding:12px 13px; border-radius:21px; font-size:15px; font-weight:500;
}
QPushButton#navButton:hover { background:#f2f3f4; }
QPushButton#navButton:checked { background:#e8edf1; color:#1f2930; font-weight:600; }
QPushButton#navButton:focus { border-color:#0b57d0; }
QPushButton#navButton[compact="true"] { padding:12px 0px; text-align:center; }
QPushButton#railToggle { background:transparent; border-radius:17px; padding:6px; min-height:19px; }
QPushButton#railToggle:hover { background:#edf0f2; }
QComboBox, QDoubleSpinBox, QDateEdit {
    background:#f4f5f6; border:1px solid transparent; border-radius:12px;
    padding:6px 9px; min-height:22px; color:#202426;
}
QComboBox:hover,QDoubleSpinBox:hover,QDateEdit:hover { background:#edf1f4; }
QComboBox:focus,QDoubleSpinBox:focus,QDateEdit:focus { border-color:#0b57d0; }
QComboBox:disabled,QDoubleSpinBox:disabled,QDateEdit:disabled { color:#8b939a; background:#f3f4f4; }
QComboBox QAbstractItemView { background:#ffffff; color:#202426; selection-background-color:#e0effc; selection-color:#202426; }
QComboBox,QDateEdit { padding-right:28px; }
QComboBox::drop-down,QDateEdit::drop-down {
    subcontrol-origin:padding; subcontrol-position:top right; width:26px;
    border:none; background:transparent;
}
QComboBox::down-arrow,QDateEdit::down-arrow {
    image:url("@ASSETS@/arrow_down.svg"); width:14px; height:14px;
}
QDoubleSpinBox { padding-right:24px; }
QDoubleSpinBox::up-button {
    subcontrol-origin:border; subcontrol-position:top right; width:24px;
    border:none; border-top-right-radius:12px;
}
QDoubleSpinBox::down-button {
    subcontrol-origin:border; subcontrol-position:bottom right; width:24px;
    border:none; border-bottom-right-radius:12px;
}
QDoubleSpinBox::up-button:hover,QDoubleSpinBox::down-button:hover { background:#e0e6ea; }
QDoubleSpinBox::up-arrow { image:url("@ASSETS@/arrow_up.svg"); width:12px; height:12px; }
QDoubleSpinBox::down-arrow { image:url("@ASSETS@/arrow_down.svg"); width:12px; height:12px; }
QCheckBox { color:#39464e; spacing:7px; background:transparent; }
QCheckBox::indicator {
    width:16px; height:16px; background:#ffffff;
    border:1px solid #a6b1b8; border-radius:4px;
}
QCheckBox::indicator:checked { background:#9dd2ff; border-color:#4985b3; image:url("@ASSETS@/check.svg"); }
QCheckBox::indicator:disabled { background:#eff1f2; border-color:#c6cdd3; }
QCheckBox:focus { color:#0b57d0; }
QTableWidget {
    background:#ffffff; alternate-background-color:#f7f8f9; gridline-color:transparent;
    border:none; border-radius:8px; selection-background-color:#e3effb; selection-color:#202426;
}
QTableWidget::item { padding:5px 7px; border-bottom:1px solid #f1f3f4; }
QHeaderView::section {
    background:#eff2f4; color:#46535c; border:none; padding:9px 7px; font-weight:600;
}
QSplitter::handle { background:transparent; }
QSplitter::handle:horizontal { width:9px; }
QSplitter::handle:vertical { height:9px; }
QScrollBar:vertical { background:#f6f7f8; width:9px; margin:0; border-radius:4px; }
QScrollBar::handle:vertical { background:#bdc7ce; min-height:24px; border-radius:4px; }
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical { height:0; }
QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical { background:transparent; }
QScrollBar:horizontal { background:#f6f7f8; height:9px; margin:0; border-radius:4px; }
QScrollBar::handle:horizontal { background:#bdc7ce; min-width:24px; border-radius:4px; }
QScrollBar::add-line:horizontal,QScrollBar::sub-line:horizontal { width:0; }
QScrollBar::add-page:horizontal,QScrollBar::sub-page:horizontal { background:transparent; }
QToolTip { background:#ffffff; color:#202426; border:1px solid #c5cfd5; padding:5px; }
QStatusBar { background:#f8f8f7; color:#59636c; font-size:12px; }
QStatusBar::item { border:none; }
""".replace("@ASSETS@", ASSETS)

# Compact line icons are original geometry, rendered locally with QtSvg. No
# remote assets, icon-font dependencies, or protected brand logos are needed.
_ICON = {
    "brand": '<path d="M12 3c4 3 7 5 7 9a7 7 0 0 1-14 0c0-4 3-6 7-9Z"/><path d="M8.5 15c2-3 4-4 7-6M12 17v-4"/>',
    "scan": '<path d="M8 4H4v4M16 4h4v4M20 16v4h-4M4 16v4h4"/><rect x="8" y="8" width="8" height="8" rx="2"/>',
    "history": '<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 2"/><path d="M3.5 8V4.5h3.5"/>',
    "stats": '<path d="M4 20h16M6 16v-5a1 1 0 0 1 1-1h2v6M11 16V5a1 1 0 0 1 1-1h2v12M16 16V8a1 1 0 0 1 1-1h2v9"/>',
    "compare": '<rect x="3.5" y="5" width="7" height="14" rx="1.6"/><rect x="13.5" y="5" width="7" height="14" rx="1.6"/><path d="M6 9h2M16 9h2M6 13h2M16 13h2"/>',
    "book": '<path d="M12 6c-3-2-5.5-2-8-1v14c3-1 5.5-1 8 1 2.5-2 5-2 8-1V5c-2.5-1-5-1-8 1v14"/>',
    "rail": '<rect x="4" y="5" width="16" height="14" rx="2"/><path d="M9 5v14M6.5 9h0"/>',
    "image": '<rect x="4" y="5" width="16" height="14" rx="2"/><circle cx="9" cy="10" r="1.5"/><path d="m5.5 17 4-4 3 3 3.8-4 3 3"/>',
    "batch": '<path d="M7 4h12a1 1 0 0 1 1 1v11M5 7h11a1 1 0 0 1 1 1v11H5a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1Z"/><path d="m5.5 17 3.5-3 2 2 3-3"/>',
    "video": '<rect x="4" y="6" width="16" height="12" rx="2"/><path d="m10 9 5 3-5 3Z"/>',
    "camera": '<rect x="4" y="7" width="16" height="13" rx="2"/><path d="m8 7 1.4-3h5.2L16 7"/><circle cx="12" cy="13.5" r="3"/>',
    "stop": '<rect x="7" y="7" width="10" height="10" rx="2"/>',
    "save": '<path d="M12 4v11m-4-4 4 4 4-4M5 16v3h14v-3"/>',
    "folder": '<path d="M4 7h6l2 2h8v10H4V7Z"/>',
    "refresh": '<path d="M19.5 10a7.5 7.5 0 0 0-13-4.5L4 8m0 0V4m0 4h4M4.5 14a7.5 7.5 0 0 0 13 4.5L20 16m0 0v4m0-4h-4"/>',
    "snapshot": '<path d="M5 6h3l1.2-2h5.6L16 6h3a1 1 0 0 1 1 1v12H4V7a1 1 0 0 1 1-1Z"/><circle cx="12" cy="12.5" r="3.5"/>',
    "search": '<circle cx="10.5" cy="10.5" r="5.8"/><path d="m15 15 5 5"/>',
}


def icon(name, color="#56636b", size=20):
    paths = _ICON.get(name)
    if not paths:
        return QIcon()
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
           f'<g fill="none" stroke="{color}" stroke-width="1.75" '
           f'stroke-linecap="round" stroke-linejoin="round">{paths}</g></svg>')
    pix = QPixmap(size * 2, size * 2)
    pix.fill(Qt.transparent)
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    painter = QPainter(pix)
    renderer.render(painter)
    painter.end()
    pix.setDevicePixelRatio(2)
    return QIcon(pix)


def card(title=None, name="card", margins=(14, 12, 14, 12), spacing=9):
    frame = QFrame()
    frame.setObjectName(name)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(*margins)
    layout.setSpacing(spacing)
    if title:
        heading = QLabel(title)
        heading.setObjectName("cardTitle")
        heading.setWordWrap(True)
        layout.addWidget(heading)
    return frame, layout


def polish(widget):
    """Re-evaluate dynamic QSS selectors after a state change."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()
