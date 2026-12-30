"""Local editorial theme for the campus desktop application.

Adapted from VoltAgent/awesome-design-md, design-md/claude/DESIGN.md.
The project uses its own artwork, copy, local fonts and category semantics.
"""
from pathlib import Path
from string import Template
from PyQt5.QtCore import QByteArray, Qt
from PyQt5.QtGui import QIcon, QPainter, QPixmap
from PyQt5.QtSvg import QSvgRenderer
from PyQt5.QtWidgets import QFrame, QLabel, QVBoxLayout

# The same tokens are also used by the chart renderer and preview painter.
PALETTE = dict(
    canvas="#faf9f5", soft="#f5f0e8", card="#efe9de", selected="#e8e0d2",
    ink="#141413", body="#3d3d3a", muted="#6c6a64", rule="#e6dfd8",
    primary="#cc785c", pressed="#a9583e", dark="#181715", raised="#252320",
    ondark="#faf9f5", dim="#c0b8ad", darkrule="#49453e", focus="#91462f",
    success="#326d58", warn="#8a570d", error="#9d413b", disabled="#797268",
)
ASSETS = Path(__file__).resolve().with_name("ui_assets").as_posix()
STYLE = Template("""
QMainWindow, QWidget#shell, QStackedWidget#pages, QWidget#page {
    background:$canvas; color:$ink;
}
QWidget { font-size:14px; color:$body; }
QLabel { background:transparent; }
QFrame#card { background:$canvas; border:1px solid $rule; border-radius:12px; }
QFrame#settingsCard, QFrame#metricCard, QFrame#categoryCard {
    background:$soft; border:1px solid $rule; border-radius:12px;
}
QFrame#visionSpread { background:$dark; border:none; border-radius:16px; }
QFrame#previewLeaf { background:transparent; }
QFrame#intro { background:transparent; border:0; }
QWidget#nav { background:$canvas; border-bottom:1px solid $rule; }
QScrollArea#editorialScroll, QWidget#scrollCanvas, QWidget#content { background:$canvas; border:none; }
QFrame#heroFeature { background:$dark; border-radius:16px; }
QFrame#featureCard, QFrame#categoryCard { background:$card; border:none; border-radius:12px; }
QFrame#modelCard { background:$canvas; border:1px solid $rule; border-radius:12px; }
QFrame#footerBand { background:$dark; border-radius:12px; }
QFrame#calloutCard { background:$primary; border-radius:12px; }
QFrame#darkRule { background:$darkrule; }
QLabel#heroTitle { font-size:48px; font-weight:400; color:$ink; }
QLabel#heroBody { font-size:16px; color:$body; }
QLabel#heroScore { font-size:48px; font-weight:400; color:$ondark; }
QLabel#sectionTitle { font-size:28px; font-weight:400; color:$ink; }
QLabel#featureTitle { font-size:24px; font-weight:400; color:$ink; }
QLabel#darkTitle { color:$ondark; }
QLabel#darkCaption { color:$dim; }
QPushButton#textButton { background:transparent; border:1px solid transparent; color:$focus; }
QPushButton#textButton:focus { border-color:$focus; }
QPushButton#menuButton { background:$canvas; color:$ink; }
QMenu { background:$canvas; border:1px solid $rule; color:$ink; padding:8px; }
QMenu::item { padding:10px 22px; }
QMenu::item:selected { background:$selected; }
QLabel#navBrand { font-size:24px; font-weight:400; color:$ink; }
QLabel#navSub, QLabel#muted, QLabel#caption { color:$muted; font-size:12px; }
QLabel#sectionLabel { color:$muted; font-size:11px; font-weight:500; }
QLabel#folio { color:$muted; font-size:12px; }
QLabel#heading { font-size:38px; font-weight:400; color:$ink; }
QLabel#subheading { color:$muted; font-size:14px; }
QLabel#cardTitle { font-size:16px; font-weight:500; color:$ink; }
QLabel#darkTitle { font-size:15px; font-weight:500; color:$ondark; }
QLabel#darkCaption { font-size:11px; color:$dim; }
QLabel#field { color:$muted; font-size:12px; font-weight:500; }
QLabel#value { font-size:32px; font-weight:400; color:$ink; }
QLabel#metric { font-size:13px; color:$body; font-weight:500; }
QLabel#status { color:$muted; font-size:13px; }
QLabel#status[review="true"] { color:$warn; }
QLabel#status[review="false"] { color:$success; }
QLabel#notice { background:$soft; color:$body; border-left:3px solid $primary; padding:6px 10px; }
QLabel#evidence { background:transparent; color:$ondark; font-size:14px; }
QLabel#badge { background:$card; color:$body; border-radius:6px; padding:5px 10px; font-size:12px; }
QLabel#emptyHint { color:$muted; font-size:13px; }
QLabel#preview[hasImage="true"] { background:$dark; border-radius:8px; }
QPushButton { background:$canvas; border:1px solid $rule; border-radius:8px;
    padding:7px 12px; color:$ink; min-height:24px; font-weight:500; }
QPushButton:pressed { background:$selected; }
QPushButton:focus { border:2px solid $focus; padding:7px 11px; }
QPushButton:disabled { color:$disabled; background:$soft; border-color:$rule; }
QPushButton#primary { background:$primary; border:1px solid $primary; color:$ink; }
QPushButton#primary:focus { border:2px solid $focus; }
QPushButton#primary:pressed { background:$pressed; color:$ondark; }
QPushButton#primary:disabled { background:$rule; border-color:$rule; color:$muted; }
QPushButton#stop { color:$error; }
QPushButton#stop:disabled { color:$disabled; }
QPushButton#navButton { background:transparent; border:1px solid transparent; text-align:left;
    padding:8px 10px; border-radius:8px; font-size:14px; font-weight:500; }
QPushButton#navButton:checked { background:$selected; color:$ink; font-weight:500; }
QPushButton#navButton:focus { border:1px solid $focus; }
QPushButton#navButton[compact="true"] { padding:10px 0px; text-align:center; }
QPushButton#railToggle { background:transparent; border:none; border-radius:8px; padding:4px; }
QPushButton#railToggle:focus { border:1px solid $focus; }
QComboBox, QDoubleSpinBox, QDateEdit { background:$canvas; border:1px solid $rule;
    border-radius:8px; padding:7px 9px; min-height:24px; color:$ink; }
QComboBox:focus,QDoubleSpinBox:focus,QDateEdit:focus { border-color:$focus; }
QComboBox:disabled,QDoubleSpinBox:disabled,QDateEdit:disabled { color:$disabled; background:$soft; }
QComboBox QAbstractItemView { background:$canvas; color:$ink; selection-background-color:$selected; selection-color:$ink; }
QComboBox,QDateEdit { padding-right:28px; }
QComboBox::drop-down,QDateEdit::drop-down { subcontrol-origin:padding; subcontrol-position:top right; width:26px; border:none; background:transparent; }
QComboBox::down-arrow,QDateEdit::down-arrow { image:url("$assets/arrow_down.svg"); width:14px; height:14px; }
QDoubleSpinBox { padding-right:24px; }
QDoubleSpinBox::up-button { subcontrol-origin:border; subcontrol-position:top right; width:24px; border:none; border-top-right-radius:8px; }
QDoubleSpinBox::down-button { subcontrol-origin:border; subcontrol-position:bottom right; width:24px; border:none; border-bottom-right-radius:8px; }
QDoubleSpinBox::up-arrow { image:url("$assets/arrow_up.svg"); width:12px; height:12px; }
QDoubleSpinBox::down-arrow { image:url("$assets/arrow_down.svg"); width:12px; height:12px; }
QCheckBox { color:$body; spacing:7px; background:transparent; }
QCheckBox::indicator { width:16px; height:16px; background:$canvas; border:1px solid $muted; border-radius:4px; }
QCheckBox::indicator:checked { background:$primary; border-color:$pressed; image:url("$assets/check.svg"); }
QCheckBox::indicator:disabled { background:$rule; border-color:$rule; }
QCheckBox:focus { color:$focus; }
QTableWidget { background:$canvas; alternate-background-color:$soft; gridline-color:transparent;
    border:0; border-radius:6px; selection-background-color:$selected; selection-color:$ink; }
QTableWidget::item { padding:5px 7px; border-bottom:1px solid $rule; }
QHeaderView::section { background:$card; color:$body; border:none; padding:7px 7px; font-weight:500; }
QSplitter::handle { background:transparent; }
QSplitter::handle:horizontal { width:8px; }
QSplitter::handle:vertical { height:8px; }
QScrollBar:vertical { background:$soft; width:9px; margin:0; border-radius:4px; }
QScrollBar::handle:vertical { background:#b5ada2; min-height:24px; border-radius:4px; }
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical { height:0; }
QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical { background:transparent; }
QScrollBar:horizontal { background:$soft; height:9px; margin:0; border-radius:4px; }
QScrollBar::handle:horizontal { background:#b5ada2; min-width:24px; border-radius:4px; }
QScrollBar::add-line:horizontal,QScrollBar::sub-line:horizontal { width:0; }
QScrollBar::add-page:horizontal,QScrollBar::sub-page:horizontal { background:transparent; }
QToolTip { background:$canvas; color:$ink; border:1px solid $rule; padding:5px; }
QStatusBar { background:$canvas; color:$muted; font-size:12px; }
QStatusBar::item { border:none; }
""").substitute(PALETTE, assets=ASSETS)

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


def icon(name, color=None, size=20):
    color = color or PALETTE["body"]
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
