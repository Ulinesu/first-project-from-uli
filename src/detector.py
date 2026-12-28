"""统一推理封装（GUI 与冒烟脚本复用）。

提供 Unicode 安全读写图、结果归一化（状态/中文信息/标注图）与 ``Detector`` 类。
顶部先 import ``src.modules`` 以便反序列化自定义 CBAM checkpoint 时注册类。
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import src.modules  # noqa: F401  必须在 checkpoint 加载之前导入，注册自定义模块
from src.category_map import (
    CATEGORY_INFO,
    LOW_CONF_MESSAGE,
    LOW_CONF_THRESHOLD,
    color_bgr as _category_color_bgr,
)

from ultralytics import YOLO

__all__ = [
    "ModelLoadError",
    "STATUS_OK",
    "STATUS_LOW_CONFIDENCE",
    "STATUS_NO_DETECTION",
    "STATUS_IMAGE_READ_ERROR",
    "imread_unicode",
    "imwrite_unicode",
    "build_result",
    "Detector",
]

STATUS_OK = "ok"
STATUS_LOW_CONFIDENCE = "low_confidence"
STATUS_NO_DETECTION = "no_detection"
STATUS_IMAGE_READ_ERROR = "image_read_error"

_LOW_CONF_YELLOW_BGR = (0, 215, 255)


class ModelLoadError(RuntimeError):
    """模型权重缺失或加载失败。"""

    code = "model_missing"


def imread_unicode(path) -> np.ndarray | None:
    """支持中文/空格路径的读图（cv2.imdecode），任何异常都返回 None。"""
    try:
        p = Path(path)
        if not p.is_file():
            return None
        data = np.fromfile(str(p), dtype=np.uint8)
        if data is None or data.size == 0:
            return None
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def imwrite_unicode(path, image) -> bool:
    """支持中文/空格路径的写图（cv2.imencode + tofile），失败返回 False。"""
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        ext = p.suffix or ".png"
        ok, buf = cv2.imencode(ext, image)
        if not ok:
            return False
        buf.tofile(str(p))
        return True
    except Exception:
        return False


def _normalize_detection(item) -> dict | None:
    """把 dict 或 (cls, conf, bbox) 元组统一为内部标准项；非法项返回 None。"""
    try:
        if isinstance(item, dict):
            cls = int(item["cls"])
            conf = float(item["conf"])
            bbox = item["bbox"]
        elif isinstance(item, (tuple, list)) and len(item) == 3:
            cls = int(item[0])
            conf = float(item[1])
            bbox = item[2]
        else:
            return None
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except Exception:
        return None
    if cls not in CATEGORY_INFO:
        return None
    if not np.isfinite(conf):
        return None
    return {"cls": cls, "conf_raw": conf, "bbox": [x1, y1, x2, y2]}


def _draw_annotations(image_bgr: np.ndarray, detections: list[dict], status: str) -> np.ndarray:
    """在 BGR 图上画框与中文标签（文字用 Pillow 绘制避免 OpenCV 中文乱码）。"""
    vis = image_bgr.copy()
    if vis.dtype != np.uint8:
        vis = np.clip(vis, 0, 255).astype(np.uint8)
    h, w = vis.shape[:2]
    low_conf = status == STATUS_LOW_CONFIDENCE

    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det["bbox"])
        box_color = _category_color_bgr(det["cls"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
        if low_conf:
            # 低置信度：框外再套醒目黄色警示框
            outer = (
                max(0, x1 - 3),
                max(0, y1 - 3),
                min(w - 1, x2 + 3),
                min(h - 1, y2 + 3),
            )
            cv2.rectangle(vis, outer[:2], outer[2:], _LOW_CONF_YELLOW_BGR, 2)

    if low_conf:
        # 整图四周出醒目黄色提示边框
        cv2.rectangle(vis, (0, 0), (w - 1, h - 1), _LOW_CONF_YELLOW_BGR, 4)

    rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", size=18)
    except OSError:
        font = ImageFont.load_default()

    for det in detections:
        label = f"{det['zh']} {det['conf']:.2f}"
        x1, y1 = det["bbox"][0], det["bbox"][1]
        x1i, y1i = int(round(x1)), int(round(y1))
        try:
            left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
            tw, th = int(right - left), int(bottom - top)
        except Exception:
            tw, th = 9 * len(label), 20
        tx = max(0, min(x1i, max(0, w - tw - 6)))
        ty = y1i - th - 8
        if ty < 0:
            ty = min(max(0, y1i + 2), max(0, h - th - 6))
        r, g, b = det["color_rgb"]
        if low_conf:
            r, g, b = _LOW_CONF_YELLOW_BGR[2], _LOW_CONF_YELLOW_BGR[1], _LOW_CONF_YELLOW_BGR[0]
        draw.rectangle([tx, ty, tx + tw + 4, ty + th + 4], fill=(r, g, b))
        draw.text((tx + 2, ty + 2), label, font=font, fill=(255, 255, 255))

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def build_result(
    detections,
    image_bgr: np.ndarray | None = None,
    low_conf_threshold: float = LOW_CONF_THRESHOLD,
) -> dict:
    """纯结果归一化：把检测项组装为标准结果 dict（不依赖模型，便于单测与 mock）。"""
    normalized: list[dict] = []
    for raw in detections or []:
        item = _normalize_detection(raw)
        if item is None:
            continue
        info = CATEGORY_INFO[item["cls"]]
        normalized.append(
            {
                "cls": item["cls"],
                "en": info["en"],
                "zh": info["zh"],
                "conf": round(item["conf_raw"], 4),
                "_conf_raw": item["conf_raw"],
                "bbox": item["bbox"],
                "color_rgb": tuple(info["color_rgb"]),
                "color_hex": info["color_hex"],
                "advice": info["advice"],
            }
        )

    n = len(normalized)
    if n == 0:
        status = STATUS_NO_DETECTION
        message = "未检测到垃圾目标，请调整拍摄距离/光线后重试，或人工核对"
        need_review = True
    elif max(d["_conf_raw"] for d in normalized) < low_conf_threshold:
        status = STATUS_LOW_CONFIDENCE
        message = LOW_CONF_MESSAGE
        need_review = True
    else:
        status = STATUS_OK
        message = f"识别完成，共 {n} 个目标"
        need_review = False

    # 移除内部字段，保持输出项结构干净
    out_detections: list[dict] = []
    for d in normalized:
        clean = {k: v for k, v in d.items() if not k.startswith("_")}
        out_detections.append(clean)

    annotated = None
    if (
        image_bgr is not None
        and isinstance(image_bgr, np.ndarray)
        and image_bgr.ndim == 3
        and image_bgr.size > 0
    ):
        annotated = _draw_annotations(image_bgr, normalized, status)

    return {
        "status": status,
        "message": message,
        "detections": out_detections,
        "need_review": bool(need_review),
        "annotated": annotated,
    }


class Detector:
    """统一推理器：加载权重并对路径或 numpy 图像返回标准结果 dict。"""

    def __init__(
        self,
        weights: str | Path,
        conf: float = 0.25,
        iou: float = 0.45,
        low_conf_threshold: float = LOW_CONF_THRESHOLD,
        imgsz: int = 640,
        device: str | int | None = None,
    ) -> None:
        wpath = Path(weights)
        if not wpath.is_file():
            raise ModelLoadError(f"模型权重文件不存在: {weights}")
        try:
            self.model = YOLO(str(wpath.resolve()))
        except Exception as e:  # noqa: BLE001 任何加载异常统一包装
            raise ModelLoadError(f"模型权重加载失败: {weights} ({e})") from e
        self.weights = str(wpath.resolve())
        self.conf = conf
        self.iou = iou
        self.low_conf_threshold = low_conf_threshold
        self.imgsz = imgsz
        self.device = device

    def predict(self, image_or_path, conf: float | None = None, low_conf_threshold: float | None = None) -> dict:
        """对图像路径或 BGR ndarray 推理并返回标准结果 dict。"""
        if isinstance(image_or_path, (str, os.PathLike)):
            img = imread_unicode(image_or_path)
            if img is None:
                # 读图失败时绝不调用 self.model
                return {
                    "status": STATUS_IMAGE_READ_ERROR,
                    "message": f"图像读取失败或文件损坏: {image_or_path}",
                    "detections": [],
                    "need_review": True,
                    "annotated": None,
                }
        elif isinstance(image_or_path, np.ndarray):
            img = image_or_path
            if img.size == 0 or img.ndim != 3:
                return {
                    "status": STATUS_IMAGE_READ_ERROR,
                    "message": "图像数组非法（空数组或非三通道 BGR 图）",
                    "detections": [],
                    "need_review": True,
                    "annotated": None,
                }
        else:
            return {
                "status": STATUS_IMAGE_READ_ERROR,
                "message": f"不支持的图像输入类型: {type(image_or_path).__name__}",
                "detections": [],
                "need_review": True,
                "annotated": None,
            }

        eff_conf = self.conf if conf is None else conf
        threshold = self.low_conf_threshold if low_conf_threshold is None else low_conf_threshold

        results = self.model.predict(
            source=img,
            conf=eff_conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        items: list[dict] = []
        if results:
            first = results[0]
            boxes = getattr(first, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                clses = boxes.cls.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy()
                for bbox, cls, cf in zip(xyxy, clses, confs):
                    items.append(
                        {
                            "cls": int(cls),
                            "conf": float(cf),
                            "bbox": [float(v) for v in bbox],
                        }
                    )

        return build_result(items, img, threshold)
