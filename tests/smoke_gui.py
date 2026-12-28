"""阶段 0 PyQt5 GUI 冒烟脚本：真实 Detector 推理 + 三类真实状态文案 + 自动截图。

运行方式（只用项目 .venv 解释器）：

    & '.venv\Scripts\python.exe' -B tests/smoke_gui.py

可选参数：

    --weights <pt路径>   显式指定权重；不传时按以下顺序解析：
                         1) docs/results/phase0_smoke_summary.json 中
                            smoke_E2 组的 best_pt；
                         2) 最新 runs/phase0_smoke/exp_*/smoke_E2/weights/best.pt。
                         全部找不到则明确报错退出，绝不伪造权重。

说明：
- 脚本顶部在导入 PyQt5 之前设置 QT_QPA_PLATFORM=offscreen（尊重外部已有值）。
- 模块顶层只做 import、常量与类/函数定义，绝不创建 QApplication 或窗口，
  保证被 pytest 收集/导入时零副作用；QApplication 只在 main() 内创建。
- 截图输出到 docs/results/phase0_gui_smoke.png，并读回做尺寸/方差断言。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

sys.dont_write_bytecode = True

from PyQt5.QtCore import Qt, QTimer  # noqa: E402
from PyQt5.QtGui import QFont, QFontDatabase, QImage, QPixmap  # noqa: E402
from PyQt5.QtWidgets import (  # noqa: E402
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

SUMMARY_JSON = REPO_ROOT / "docs" / "results" / "phase0_smoke_summary.json"
OUT_PNG = REPO_ROOT / "docs" / "results" / "phase0_gui_smoke.png"

APP_QSS = """
* { font-family: 'Microsoft YaHei'; font-size: 13px; }
QMainWindow { background-color: #EEF3FA; }
QWidget#centralRoot { background-color: #EEF3FA; }
QLabel#titleBar {
    background-color: #1B3A6B;
    color: #FFFFFF;
    font-size: 19px;
    font-weight: bold;
    padding: 10px 16px;
    border-radius: 6px;
}
QFrame#card {
    background-color: #FFFFFF;
    border: 1px solid #C9D6E8;
    border-radius: 8px;
}
QLabel#sectionTitle {
    font-size: 15px;
    font-weight: bold;
    color: #1B3A6B;
    padding: 2px 0;
}
QLabel#resultStatus {
    font-size: 14px;
    font-weight: bold;
    color: #1B3A6B;
}
QLabel#imgCaption { color: #4A5A70; font-size: 12px; }
QLabel#mutedNote { color: #6B7A90; font-size: 12px; }
QFrame#panelLowConf {
    background-color: #FFF3CD;
    border: 1px solid #E0B100;
    border-radius: 8px;
}
QLabel#panelLowConfText { color: #5C4400; }
QFrame#panelReadError {
    background-color: #FFE0B2;
    border: 1px solid #D96B00;
    border-radius: 8px;
}
QLabel#panelReadErrorText { color: #6D3B00; }
QFrame#panelModelMissing {
    background-color: #FFEBEE;
    border: 1px solid #C62828;
    border-radius: 8px;
}
QLabel#panelModelMissingText { color: #8B0000; }
"""


def _read_summary_json():
    try:
        if not SUMMARY_JSON.is_file():
            return None
        data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def resolve_weights_path(explicit: str | None) -> Path:
    """按 CLI --weights > summary JSON(smoke_E2.best_pt) > 最新 exp_* 目录解析权重。"""
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        else:
            p = p.resolve()
        if not p.is_file():
            raise FileNotFoundError(f"指定的权重文件不存在: {p}")
        return p

    summary = _read_summary_json()
    if summary:
        groups = summary.get("groups")
        if isinstance(groups, list):
            for g in groups:
                if isinstance(g, dict) and g.get("name") == "smoke_E2":
                    bp = g.get("best_pt")
                    if isinstance(bp, str) and bp.strip():
                        p = (REPO_ROOT / bp.replace("/", os.sep)).resolve()
                        if p.is_file():
                            return p

    candidates: list[tuple[float, Path]] = []
    base = REPO_ROOT / "runs" / "phase0_smoke"
    if base.is_dir():
        for p in base.glob("exp_*/smoke_E2/weights/best.pt"):
            try:
                if not p.is_file():
                    continue
                mtime = max(
                    p.stat().st_mtime,
                    p.parent.stat().st_mtime,
                    p.parent.parent.stat().st_mtime,
                )
            except OSError:
                mtime = 0.0
            candidates.append((mtime, p))
    if candidates:
        candidates.sort(key=lambda t: t[0], reverse=True)
        return candidates[0][1].resolve()

    raise FileNotFoundError(
        "未找到可用权重：docs/results/phase0_smoke_summary.json 中没有 "
        "smoke_E2 的 best_pt，且 runs/phase0_smoke/exp_*/smoke_E2/weights/best.pt "
        "不存在。请先运行 tests/smoke_train.py 或通过 --weights 指定权重。"
    )


def resolve_sample_path() -> Path:
    """从本次合成数据 images/val 选一张真实可读样图（优先标签类别 0 或 2）。"""
    from src.detector import imread_unicode

    summary = _read_summary_json()
    val_dirs: list[Path] = []
    if summary:
        root_rel = summary.get("smoke_data_root")
        if isinstance(root_rel, str) and root_rel.strip():
            root = (REPO_ROOT / root_rel.replace("/", os.sep)).resolve()
            val_dirs.append(root / "images" / "val")

    smoke_base = REPO_ROOT / ".cache" / "smoke_data"
    if smoke_base.is_dir():
        try:
            dirs = sorted(
                [d for d in smoke_base.iterdir() if d.is_dir()],
                key=lambda d: d.stat().st_mtime,
                reverse=True,
            )
        except OSError:
            dirs = []
        for d in dirs:
            val_dirs.append(d / "images" / "val")

    for val_dir in val_dirs:
        if not val_dir.is_dir():
            continue
        labels_dir = val_dir.parent.parent / "labels" / "val"
        preferred: list[Path] = []
        others: list[Path] = []
        for img_path in sorted(val_dir.iterdir()):
            try:
                if not img_path.is_file():
                    continue
            except OSError:
                continue
            if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue
            lab = labels_dir / (img_path.stem + ".txt")
            is_pref = False
            if lab.is_file():
                try:
                    lines = [
                        ln.strip()
                        for ln in lab.read_text(encoding="utf-8").splitlines()
                        if ln.strip()
                    ]
                    if lines:
                        cid = int(lines[0].split()[0])
                        is_pref = cid in (0, 2)
                except Exception:
                    is_pref = False
            (preferred if is_pref else others).append(img_path)
        for candidate in preferred + others:
            if imread_unicode(candidate) is not None:
                return candidate.resolve()

    # 兜底：仓库内其它真实样图（ultralytics 验证输出图等）
    for pattern in (
        "runs/phase0_smoke/exp_*/smoke_E2/val_batch*_pred.jpg",
        "runs/phase0_smoke/exp_*/smoke_E2/*.jpg",
    ):
        try:
            hits = sorted(
                REPO_ROOT.glob(pattern),
                key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
                reverse=True,
            )
        except OSError:
            hits = []
        for h in hits:
            if h.is_file() and imread_unicode(h) is not None:
                return h.resolve()

    raise FileNotFoundError(
        "未找到可用的真实样图：summary 中的 smoke_data_root/images/val "
        "与仓库内其它样图均不可用，请先运行 tests/smoke_train.py 生成合成数据。"
    )


def _make_status_panel(frame_obj_name: str, title_text: str, status_text: str, message_text: str) -> QFrame:
    frame = QFrame()
    frame.setObjectName(frame_obj_name)
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(10, 8, 10, 8)
    lay.setSpacing(3)

    title = QLabel(f"<b>{title_text}</b>")
    title.setObjectName(frame_obj_name + "Text")
    title.setWordWrap(True)

    status = QLabel(f"状态：<b>{status_text}</b>")
    status.setObjectName(frame_obj_name + "Text")
    status.setWordWrap(True)

    msg = QLabel(str(message_text))
    msg.setObjectName(frame_obj_name + "Text")
    msg.setWordWrap(True)
    msg.setAlignment(Qt.AlignTop | Qt.AlignLeft)

    lay.addWidget(title)
    lay.addWidget(status)
    lay.addWidget(msg)
    lay.addStretch(1)
    return frame


class SmokeWindow(QMainWindow):
    """阶段 0 GUI 冒烟主窗口（只在 main() 内被实例化）。"""

    def __init__(
        self,
        main_res: dict,
        weights_path: Path,
        low_res: dict,
        bad_res: dict,
        err_text: str,
        annotated_bgr,
        sample_path: Path,
        font_family: str = "Microsoft YaHei",
    ) -> None:
        super().__init__()
        import numpy as np
        from src.category_map import CATEGORY_INFO

        self.setWindowTitle("校园垃圾分类识别系统 - 阶段 0 GUI 冒烟")
        self.resize(1220, 820)
        self.setStyleSheet(APP_QSS.replace("'Microsoft YaHei'", f"'{font_family}'"))

        root = QWidget()
        root.setObjectName("centralRoot")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)

        title = QLabel(
            f"阶段 0 冒烟验证（加载权重：{Path(weights_path).name}，自定义模块回读正常）"
        )
        title.setObjectName("titleBar")
        title.setAlignment(Qt.AlignCenter)
        outer.addWidget(title)

        body = QHBoxLayout()
        body.setSpacing(12)
        outer.addLayout(body, 1)

        # 左侧：真实推理标注图
        left_col = QVBoxLayout()
        left_col.setSpacing(6)
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setFixedSize(560, 560)
        self.image_label.setStyleSheet(
            "background-color: #FFFFFF; border: 1px solid #C9D6E8; border-radius: 8px;"
        )
        rgb = np.ascontiguousarray(annotated_bgr[:, :, ::-1])
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            540, 540, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.image_label.setPixmap(pix)
        left_col.addWidget(self.image_label, 0, Qt.AlignHCenter)
        caption = QLabel(
            f"左侧：detector 实际推理与 Pillow 中文标注图（样图：{Path(sample_path).name}）"
        )
        caption.setObjectName("imgCaption")
        caption.setAlignment(Qt.AlignCenter)
        caption.setWordWrap(True)
        left_col.addWidget(caption)
        left_col.addStretch(1)
        body.addLayout(left_col, 0)

        # 右侧：当前结果卡片 + 国标四类色卡
        right_col = QVBoxLayout()
        right_col.setSpacing(10)
        body.addLayout(right_col, 1)

        result_card = QFrame()
        result_card.setObjectName("card")
        rc_lay = QVBoxLayout(result_card)
        rc_lay.setContentsMargins(12, 10, 12, 10)
        rc_lay.setSpacing(5)
        rc_title = QLabel("当前推理结果（detector.predict 真实输出）")
        rc_title.setObjectName("sectionTitle")
        rc_lay.addWidget(rc_title)

        status = str(main_res.get("status", ""))
        message = str(main_res.get("message", ""))
        status_lbl = QLabel(f"状态：{status}")
        status_lbl.setObjectName("resultStatus")
        status_lbl.setWordWrap(True)
        rc_lay.addWidget(status_lbl)
        message_lbl = QLabel(f"信息：{message}")
        message_lbl.setWordWrap(True)
        rc_lay.addWidget(message_lbl)

        dets = main_res.get("detections") or []
        if dets:
            for d in dets:
                try:
                    conf = float(d.get("conf", 0.0))
                except Exception:
                    conf = 0.0
                line = QLabel(
                    f"· {d.get('zh', '')}（{d.get('en', '')}） conf={conf:.2f}  "
                    f"建议：{d.get('advice', '')}"
                )
                line.setWordWrap(True)
                rc_lay.addWidget(line)
        else:
            no_text = "（无检测框）"
            if status == "no_detection":
                no_text += " 本次冒烟模型仅训练 2 epoch，未检出属正常链路现象"
            no_lbl = QLabel(no_text)
            no_lbl.setObjectName("mutedNote")
            no_lbl.setWordWrap(True)
            rc_lay.addWidget(no_lbl)
        right_col.addWidget(result_card)

        color_card = QFrame()
        color_card.setObjectName("card")
        cc_lay = QVBoxLayout(color_card)
        cc_lay.setContentsMargins(12, 10, 12, 10)
        cc_lay.setSpacing(6)
        cc_title = QLabel("国标四类参考色卡（GB/T 19095）")
        cc_title.setObjectName("sectionTitle")
        cc_lay.addWidget(cc_title)
        for cid in sorted(CATEGORY_INFO.keys()):
            info = CATEGORY_INFO[cid]
            row = QHBoxLayout()
            row.setSpacing(8)
            swatch = QLabel()
            swatch.setFixedSize(48, 30)
            swatch.setStyleSheet(
                f"background-color: {info['color_hex']}; "
                "border: 1px solid #334155; border-radius: 5px;"
            )
            row.addWidget(swatch, 0, Qt.AlignTop)
            txt = QLabel(
                f"[{cid}] {info['zh']}（{info['en']}）\n{info['advice']}"
            )
            txt.setWordWrap(True)
            row.addWidget(txt, 1)
            cc_lay.addLayout(row)
        right_col.addWidget(color_card)
        right_col.addStretch(1)

        # 底部：三列真实状态提示面板
        bottom = QHBoxLayout()
        bottom.setSpacing(10)
        outer.addLayout(bottom, 0)
        p_low = _make_status_panel(
            "panelLowConf",
            "低置信度提示（build_result 真实纯函数）",
            str(low_res.get("status", "")),
            str(low_res.get("message", "")),
        )
        p_bad = _make_status_panel(
            "panelReadError",
            "图像读取失败（det.predict 真实调用不存在的图片路径）",
            str(bad_res.get("status", "")),
            str(bad_res.get("message", "")),
        )
        p_missing = _make_status_panel(
            "panelModelMissing",
            "模型缺失（Detector 真实加载不存在的权重）",
            "ModelLoadError",
            err_text,
        )
        bottom.addWidget(p_low, 1)
        bottom.addWidget(p_bad, 1)
        bottom.addWidget(p_missing, 1)


def _run_app(args) -> None:
    from src.detector import Detector, ModelLoadError, build_result

    weights_path = resolve_weights_path(args.weights)
    sample_path = resolve_sample_path()

    det = Detector(str(weights_path), conf=0.10, device="cpu")
    main_res = det.predict(str(sample_path))
    annotated = main_res.get("annotated")
    if annotated is None:
        raise RuntimeError(
            "主样图推理未返回 annotated 图："
            f"status={main_res.get('status')}, message={main_res.get('message')}"
        )

    low_res = build_result(
        [{"cls": 2, "conf": 0.23, "bbox": [10, 10, 90, 90]}],
        low_conf_threshold=0.40,
    )
    bad_res = det.predict(str(REPO_ROOT / "docs" / "results" / "不存在的冒烟图片_12345.jpg"))

    err_text = ""
    try:
        Detector(str(REPO_ROOT / "weights" / "不存在的权重_99999.pt"))
        err_text = "UNEXPECTED: ModelLoadError 未抛出"
    except ModelLoadError as exc:
        err_text = f"{type(exc).__name__}: {exc}"

    app = QApplication([sys.argv[0] if sys.argv else "smoke_gui"])
    app.setStyle("Fusion")
    # 离线/offscreen 平台下 Qt 可能没有系统字体目录，显式注册系统中文字体文件
    font_family = "Microsoft YaHei"
    loaded_families: list[str] = []
    for fp in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyh.ttf",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ):
        if not os.path.isfile(fp):
            continue
        fid = QFontDatabase.addApplicationFont(fp)
        if fid >= 0:
            fams = list(QFontDatabase.applicationFontFamilies(fid))
            loaded_families.extend(fams)
    if loaded_families:
        font_family = (
            "Microsoft YaHei"
            if "Microsoft YaHei" in loaded_families
            else loaded_families[0]
        )
        app.setFont(QFont(font_family, 10))
    print(f"GUI_FONT_FAMILY {font_family} loaded={loaded_families}", flush=True)

    window = SmokeWindow(
        main_res,
        weights_path,
        low_res,
        bad_res,
        err_text,
        annotated,
        sample_path,
        font_family=font_family,
    )
    window.resize(1220, 820)
    window.show()

    # 窗口外非模态 QMessageBox 逻辑自检（不 exec_、不 show，避免遮挡截图）
    box = QMessageBox(
        QMessageBox.Warning,
        "低置信度提醒",
        str(low_res.get("message", "")),
    )
    assert box.windowTitle(), "QMessageBox windowTitle 为空"
    assert box.text(), "QMessageBox text 为空"

    exit_code = [0]

    def finish() -> None:
        try:
            OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
            pix = window.grab()
            ok = pix.save(str(OUT_PNG), "PNG")
            assert ok is True, f"截图保存失败: {OUT_PNG}"

            from src.detector import imread_unicode

            saved = imread_unicode(OUT_PNG)
            assert saved is not None, f"截图读回失败: {OUT_PNG}"
            assert saved.shape[0] >= 600, f"截图高度不足 600: shape={saved.shape}"
            assert saved.shape[1] >= 1000, f"截图宽度不足 1000: shape={saved.shape}"
            std_val = float(saved.std())
            assert std_val > 5.0, f"截图像素标准差过低（疑似空白图）: {std_val}"

            from PIL import ImageFont

            font_probe = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 18)
            assert font_probe is not None, "微软雅黑字体加载失败"

            print(f"GUI_SMOKE_PASS {OUT_PNG.resolve()}", flush=True)
            box.close()
            window.close()
            app.quit()
        except Exception:
            traceback.print_exc()
            print("GUI_SMOKE_FAIL", traceback.format_exc(), flush=True)
            exit_code[0] = 1
            try:
                box.close()
            except Exception:
                pass
            try:
                window.close()
            except Exception:
                pass
            app.quit()

    QTimer.singleShot(1500, finish)
    app.exec_()
    sys.exit(exit_code[0])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="阶段 0 PyQt5 GUI 冒烟（真实 Detector 推理 + 自动截图）"
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="YOLO 权重路径；默认取 docs/results/phase0_smoke_summary.json 中 smoke_E2 的 best_pt",
    )
    args = parser.parse_args(argv)
    try:
        _run_app(args)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        print("GUI_SMOKE_FAIL", traceback.format_exc(), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
