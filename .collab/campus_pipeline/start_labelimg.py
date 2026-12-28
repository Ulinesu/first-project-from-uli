# -*- coding: utf-8 -*-
"""LabelImg 启动封装：强制 YOLO 格式 + 固定四类，供 prepare_prelabel.py 与 .cmd 复用。

顶层禁止 import PyQt5 / labelImg，避免 prepare_prelabel.py 导入本模块时拉起重型依赖。
"""
from __future__ import annotations

import argparse
import datetime
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import campus_common as cc  # noqa: E402

__all__ = ["build_labelimg_window", "launch_labelimg", "main"]

_DEFAULT_BASE_PYTHON = Path(r"F:\CollegeStudy\python学\Python_tool\python.exe")
_VENV_BOOT_SCRIPT = cc.REPO_ROOT / ".collab" / "phase0" / "venv_py_boot.py"


def _validate_predefined(predef_path: Path) -> None:
    if not predef_path.is_file():
        raise FileNotFoundError(f"预定义类别文件不存在：{predef_path}")
    text = predef_path.read_text(encoding="utf-8-sig")
    raw_lines = text.splitlines()
    if len(raw_lines) != 4:
        raise ValueError(
            f"预定义类别文件必须恰好 4 行，实际 {len(raw_lines)} 行：{predef_path}"
        )
    cleaned = [line.strip() for line in raw_lines if line.strip()]
    if cleaned != list(cc.CLASSES):
        raise ValueError(
            f"预定义类别必须为固定四类 {list(cc.CLASSES)}，实际 {cleaned}：{predef_path}"
        )


def _list_top_level_xml(save_dir: Path):
    return sorted(
        p.name for p in save_dir.iterdir() if p.is_file() and p.suffix.lower() == ".xml"
    )


def _install_canvas_paint_guard() -> None:
    """运行时替换 Canvas.paintEvent，兼容 PyQt5 5.15 的整数/浮点重载。

    缓存的 labelImg 1.8.6 在 Canvas.paintEvent 里把 float 坐标传给
    QPainter.drawRect/drawLine，PyQt5 5.15 抛 TypeError 后由 Qt 虚函数调用
    转成 qFatal 直接崩溃。这里完整复刻原实现，只把三处坐标改为 QRectF/QPointF。
    """
    from libs.canvas import Canvas

    if getattr(Canvas, "_campus_paint_guard", False):
        return

    from PyQt5.QtCore import QPointF, QRectF, Qt
    from PyQt5.QtGui import QBrush, QColor, QPainter
    from libs.shape import Shape

    def _safe_paint_event(self, event):
        if not self.pixmap:
            return super(Canvas, self).paintEvent(event)

        p = self._painter
        p.begin(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.HighQualityAntialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)

        p.scale(self.scale, self.scale)
        p.translate(self.offset_to_center())

        p.drawPixmap(0, 0, self.pixmap)
        Shape.scale = self.scale
        Shape.label_font_size = self.label_font_size
        for shape in self.shapes:
            if (shape.selected or not self._hide_background) and self.isVisible(shape):
                shape.fill = shape.selected or shape == self.h_shape
                shape.paint(p)
        if self.current:
            self.current.paint(p)
            self.line.paint(p)
        if self.selected_shape_copy:
            self.selected_shape_copy.paint(p)

        # Paint rect
        if self.current is not None and len(self.line) == 2:
            left_top = self.line[0]
            right_bottom = self.line[1]
            p.setPen(self.drawing_rect_color)
            brush = QBrush(Qt.BDiagPattern)
            p.setBrush(brush)
            p.drawRect(QRectF(left_top, right_bottom).normalized())

        if self.drawing() and not self.prev_point.isNull() and not self.out_of_pixmap(self.prev_point):
            p.setPen(QColor(0, 0, 0))
            p.drawLine(
                QPointF(self.prev_point.x(), 0),
                QPointF(self.prev_point.x(), self.pixmap.height()),
            )
            p.drawLine(
                QPointF(0, self.prev_point.y()),
                QPointF(self.pixmap.width(), self.prev_point.y()),
            )

        self.setAutoFillBackground(True)
        if self.verified:
            pal = self.palette()
            pal.setColor(self.backgroundRole(), QColor(184, 239, 38, 128))
            self.setPalette(pal)
        else:
            pal = self.palette()
            pal.setColor(self.backgroundRole(), QColor(232, 232, 232, 255))
            self.setPalette(pal)

        p.end()

    Canvas.paintEvent = _safe_paint_event
    Canvas._campus_paint_guard = True


def build_labelimg_window(image_dir, save_dir, predefined_path=None, offscreen: bool = False):
    """构造 (app, win)。失败时抛 FileNotFoundError / ValueError。"""
    image_dir = Path(image_dir)
    save_dir = Path(save_dir)

    if offscreen:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    cc.setup_runtime(include_labelimg=True)

    if not image_dir.exists() or not image_dir.is_dir():
        raise FileNotFoundError(f"图片目录不存在或不是目录：{image_dir}")
    save_dir.mkdir(parents=True, exist_ok=True)

    predef_path = (
        Path(predefined_path)
        if predefined_path is not None
        else Path(__file__).resolve().parent / "predefined_classes.txt"
    )
    _validate_predefined(predef_path)

    classes_txt = save_dir / "classes.txt"
    if not classes_txt.exists():
        classes_txt.write_text(cc.CLASSES_TEXT, encoding="utf-8")

    xml_files = _list_top_level_xml(save_dir)
    if xml_files:
        raise ValueError(
            "保存目录顶层存在 XML 标注文件，会劫持 LabelImg 的标注优先级（.xml 优先于 .txt），"
            "请先移走后再启动：" + ", ".join(xml_files)
        )

    # 此处才允许拉起 PyQt5 / labelImg
    from PyQt5.QtWidgets import QApplication, QDesktopWidget  # noqa: F401
    from labelImg.labelImg import MainWindow
    from libs.constants import (
        FORMAT_YOLO,
        SETTING_AUTO_SAVE,
        SETTING_LABEL_FILE_FORMAT,
    )
    from libs.labelFile import LabelFile, LabelFileFormat  # noqa: F401

    _install_canvas_paint_guard()

    app = QApplication.instance()
    if app is None:
        app = QApplication([sys.argv[0]])
        app.setApplicationName("labelImg")

    if offscreen:
        try:
            from PyQt5.QtGui import QFont, QFontDatabase

            font_path = r"C:\Windows\Fonts\msyh.ttc"
            if os.path.isfile(font_path):
                QFontDatabase.addApplicationFont(font_path)
                app.setFont(QFont("Microsoft YaHei"))
        except Exception as exc:  # 字体只是锦上添花，失败不影响主流程
            print(f"[start_labelimg] 字体加载失败（忽略）：{exc}", file=sys.stderr)

    win = MainWindow(
        default_filename=str(image_dir),
        default_prefdef_class_file=str(predef_path),
        default_save_dir=str(save_dir),
    )

    if not win.m_img_list:
        win.import_dir_images(str(image_dir))
        app.processEvents()

    win.set_format(FORMAT_YOLO)

    if not getattr(win.settings, "_campus_safe_save_installed", False):
        settings = win.settings

        def _is_safe_value(v):
            if isinstance(v, (str, int, float, bool, type(None))):
                return True
            if isinstance(v, LabelFileFormat):
                return True
            if isinstance(v, (list, tuple)):
                return all(_is_safe_value(item) for item in v)
            if isinstance(v, dict):
                return all(
                    isinstance(key, str) and _is_safe_value(val)
                    for key, val in v.items()
                )
            return False

        def safe_save():
            tmp_path = ""
            try:
                clean = {
                    k: v for k, v in settings.data.items() if _is_safe_value(v)
                }
                clean[SETTING_LABEL_FILE_FORMAT] = LabelFileFormat.YOLO
                clean[SETTING_AUTO_SAVE] = True
                if not settings.path:
                    return False
                p = Path(settings.path)
                p.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_path = tempfile.mkstemp(
                    prefix=".labelImgSettings.",
                    suffix=".tmp",
                    dir=str(p.parent),
                )
                with os.fdopen(fd, "wb") as f:
                    pickle.dump(clean, f, pickle.HIGHEST_PROTOCOL)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, str(p))
                tmp_path = ""
                return True
            except Exception as exc:
                if tmp_path:
                    try:
                        if os.path.exists(tmp_path):
                            os.unlink(tmp_path)
                    except Exception:
                        pass
                print(
                    f"[start_labelimg] 安全保存设置失败（忽略）："
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                return False

        settings.save = safe_save
        settings._campus_safe_save_installed = True

    win.auto_saving.setChecked(True)
    try:
        win.settings[SETTING_LABEL_FILE_FORMAT] = LabelFileFormat.YOLO
        win.settings[SETTING_AUTO_SAVE] = True
        win.settings.save()
    except Exception as exc:  # 设置落盘失败不阻断启动
        print(f"[start_labelimg] 保存 LabelImg 设置失败（忽略）：{exc}", file=sys.stderr)

    if getattr(win, "_yolo_guards_installed", False):
        return app, win

    orig_load_file = win.load_file

    def wrapped_load_file(*args, **kwargs):
        res = orig_load_file(*args, **kwargs)
        win.set_format(FORMAT_YOLO)
        return res

    win.load_file = wrapped_load_file

    orig_save_labels = win.save_labels

    def guarded_save_labels(annotation_file_path):
        win.set_format(FORMAT_YOLO)
        hist = list(win.label_hist)
        if hist != list(cc.CLASSES):
            msg = (
                f"拒绝保存：label_hist 非固定四类顺序（{hist}）。"
                "请只用预定义四类下拉框，避免污染 classes.txt。"
            )
            print(msg, file=sys.stderr)
            win.status(msg)
            return False
        return orig_save_labels(annotation_file_path)

    win.save_labels = guarded_save_labels
    win._yolo_guards_installed = True

    return app, win


def launch_labelimg(
    image_dir, save_dir, predefined_path=None, python_exe=None, log_name=None
) -> dict:
    """非阻塞后台启动 LabelImg 子进程，返回 pid / 日志路径等。"""
    cc.setup_runtime(include_labelimg=False)

    py = Path(python_exe) if python_exe is not None else _DEFAULT_BASE_PYTHON
    if not py.is_file():
        raise FileNotFoundError(
            f"非沙箱基础 Python 不存在：{py}。"
            "请显式传入 python_exe 或检查本机 Python 安装环境。"
        )
    if not _VENV_BOOT_SCRIPT.is_file():
        raise FileNotFoundError(
            f"非沙箱引导脚本不存在：{_VENV_BOOT_SCRIPT}。"
            "请检查 .collab/phase0/venv_py_boot.py。"
        )

    log_dir = cc.REPO_ROOT / ".cache" / "labelimg_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / (
        log_name or f"labelimg_{datetime.datetime.now():%Y%m%d_%H%M%S_%f}.log"
    )

    cmd = [
        str(py),
        "-B",
        "-S",
        str(_VENV_BOOT_SCRIPT),
        str(Path(__file__).resolve()),
        str(Path(image_dir).resolve()),
        str(Path(save_dir).resolve()),
    ]
    if predefined_path is not None:
        cmd.extend(["--predefined", str(Path(predefined_path).resolve())])

    env = dict(os.environ)
    env.pop("QT_QPA_PLATFORM", None)
    for k in ("PYTHONPATH", "PYTHONPYCACHEPREFIX", "PYTHONUSERBASE"):
        env.pop(k, None)

    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform.startswith("win") else 0

    with log_path.open("ab") as logf:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=logf,
            stderr=logf,
            creationflags=flags,
            close_fds=True,
            shell=False,
            env=env,
        )

    # 让子进程独立驻留，不 terminate / wait
    return {
        "pid": proc.pid,
        "python_exe": str(py),
        "log_file": str(log_path),
        "image_dir": str(Path(image_dir).resolve()),
        "save_dir": str(Path(save_dir).resolve()),
        "launch_command": cmd,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="启动 LabelImg（强制 YOLO + 固定四类）")
    parser.add_argument("image_dir", help="图片目录")
    parser.add_argument("save_dir", help="YOLO 标注保存目录")
    parser.add_argument("--predefined", default=None, help="predefined_classes.txt 路径")
    args = parser.parse_args(argv)

    app, win = build_labelimg_window(
        args.image_dir, args.save_dir, predefined_path=args.predefined
    )
    win.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
