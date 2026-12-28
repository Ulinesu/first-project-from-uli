"""阶段 0 冒烟训练脚本：合成小数据 + 4 组模型训练 + 权重回读/新子进程推理 + YOLOv5s 对照。

运行方式（只用项目 .venv 解释器，不要用裸 python/pip/pytest）：

    & '.venv\Scripts\python.exe' -B tests/smoke_train.py

常用可选参数：

    --skip-yolov5    跳过 YOLOv5s 对照准备/微冒烟（若旧 summary JSON 已有
                     yolov5_reference 则原样合并保留，不删除旧文件）。

说明：
- 每次运行都会生成全新唯一的 run_id 目录，绝不删除旧目录/旧文件（适配 DSH
  Windows 沙箱删除静默无效的实测限制）。
- 合成数据放 ``.cache/smoke_data/<run_id>/``，训练输出放
  ``runs/phase0_smoke/exp_<run_id>/<group_name>/``，日志放
  ``runs/phase0_smoke/logs/<name>_<run_id>.log``。
- 输出证据文件：
  ``docs/results/phase0_smoke_metrics.csv`` 与
  ``docs/results/phase0_smoke_summary.json``。
- 顶层不执行任何训练逻辑，所有流程都在函数与 ``if __name__ == '__main__'`` 中。
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# 避免在仓库里生成 __pycache__（沙箱对仓库文件操作有额外限制，且保持目录干净）
sys.dont_write_bytecode = True

VENV_PY = REPO_ROOT / ".venv" / "Scripts" / "python.exe"

SAMPLE_STATUS_VALID = ("ok", "low_confidence", "no_detection")

CSV_FIELDS = [
    "group",
    "cfg",
    "iou",
    "params_m",
    "epochs_done",
    "last_box_loss",
    "last_cls_loss",
    "last_dfl_loss",
    "status",
    "sample_detections",
    "best_pt_bytes",
    "reload_infer_ok",
]


def rel_posix(path) -> str:
    """返回相对仓库根的正斜杠路径；不在仓库内时返回绝对正斜杠路径。"""
    p = Path(path)
    try:
        return p.resolve().relative_to(REPO_ROOT).as_posix()
    except Exception:
        try:
            return p.relative_to(REPO_ROOT).as_posix()
        except Exception:
            return p.as_posix()


def get_child_python() -> str:
    """优先使用 .venv 解释器；不存在时宽松回退到当前解释器，不硬 assert 退出。"""
    if VENV_PY.is_file():
        return str(VENV_PY)
    cur = Path(sys.executable)
    if cur.is_file():
        return str(cur)
    raise RuntimeError(f"未找到可用 Python 解释器：{VENV_PY} 与 {cur} 均不存在")


def build_child_env() -> dict:
    """构造子进程环境变量：保留默认 TMP/TEMP，只追加沙箱安全项。"""
    env = os.environ.copy()
    tmp_dir = tempfile.gettempdir()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["MPLCONFIGDIR"] = os.path.join(tmp_dir, "mpl_cache")
    env["YOLO_CONFIG_DIR"] = os.path.join(tmp_dir, "yolo_cfg")
    env["YOLOV5_CONFIG_DIR"] = os.path.join(tmp_dir, "yolov5_cfg")
    env["MPLBACKEND"] = env.get("MPLBACKEND", "Agg")
    env["TORCH_HOME"] = str((REPO_ROOT / ".cache" / "torch").resolve())
    env["QT_QPA_PLATFORM"] = env.get("QT_QPA_PLATFORM", "offscreen")
    prev_py_path = env.get("PYTHONPATH", "")
    root_str = str(REPO_ROOT.resolve())
    env["PYTHONPATH"] = root_str + (os.pathsep + prev_py_path if prev_py_path else "")
    for d in (env["MPLCONFIGDIR"], env["YOLO_CONFIG_DIR"], env["YOLOV5_CONFIG_DIR"]):
        try:
            os.makedirs(d, exist_ok=True)
        except Exception:
            pass
    # YOLOv5 的 check_font 会优先使用 CONFIG_DIR/Arial.ttf；预置系统字体避免下载失败
    try:
        font_dst = Path(env["YOLOV5_CONFIG_DIR"]) / "Arial.ttf"
        font_src = Path(r"C:\Windows\Fonts\arial.ttf")
        if not font_dst.is_file() and font_src.is_file():
            shutil.copyfile(str(font_src), str(font_dst))
    except Exception:
        pass
    return env


def _write_log(log_path: Path, cmd_line: str, text: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8", newline="") as f:
        f.write("CMD: " + cmd_line + "\n")
        f.write(text or "")


def run_cmd_list(cmd: list[str], log_path: Path, timeout_s: int) -> dict:
    """以列表参数方式运行子进程，收集完整输出到日志，超时杀整棵进程树。"""
    cmd_strs = [str(c) for c in cmd]
    log_path = Path(log_path)
    cmd_line = subprocess.list2cmdline(cmd_strs)
    start = time.monotonic()
    timed_out = False
    out = ""
    rc = 1

    try:
        proc = subprocess.Popen(
            cmd_strs,
            cwd=str(REPO_ROOT),
            env=build_child_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except Exception as exc:  # 启动失败（如命令不存在）也返回结构化结果
        duration = round(time.monotonic() - start, 3)
        out = f"LAUNCH_ERROR: {type(exc).__name__}: {exc}\n"
        _write_log(log_path, cmd_line, out)
        return {
            "returncode": 127,
            "timed_out": False,
            "duration_s": duration,
            "log": rel_posix(log_path),
            "tail": out.strip(),
            "output": out,
        }

    try:
        out, _ = proc.communicate(timeout=timeout_s)
        out = out or ""
        rc = proc.returncode if proc.returncode is not None else 1
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        partial = exc.output if isinstance(exc.output, str) else ""
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=30,
            )
        except Exception:
            pass
        rest = ""
        try:
            rest, _ = proc.communicate(timeout=30)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            try:
                rest, _ = proc.communicate(timeout=5)
            except Exception:
                rest = ""
        out = partial + (rest or "")
        rc = proc.returncode if proc.returncode not in (None, 0) else 1

    duration = round(time.monotonic() - start, 3)
    _write_log(log_path, cmd_line, out)
    lines = out.splitlines()
    return {
        "returncode": int(rc),
        "timed_out": bool(timed_out),
        "duration_s": duration,
        "log": rel_posix(log_path),
        "tail": "\n".join(lines[-40:]),
        "output": out,
    }


# ---------------------------------------------------------------------------
# 合成小数据集（320x320 几何色块，四类图案/颜色/框面积严格符合规格）
# ---------------------------------------------------------------------------


def _low_contrast_background(rng, size: int = 320):
    import cv2
    import numpy as np

    h = w = size
    base = rng.integers(185, 235, size=3).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = (
        xx / float(w) * float(rng.uniform(8.0, 18.0))
        + yy / float(h) * float(rng.uniform(6.0, 14.0))
    )
    img = np.ones((h, w, 3), dtype=np.float32) * base
    img += grad[..., None] * float(rng.uniform(0.35, 0.8))
    noise = rng.normal(0.0, 4.5, size=(h, w, 3)).astype(np.float32)
    img += noise
    img = np.clip(img, 0, 255).astype(np.uint8)
    # 低对比度随机色块，作为背景扰动
    for _ in range(3):
        bw = int(rng.integers(40, 100))
        bh = int(rng.integers(40, 100))
        x0 = int(rng.integers(0, w - bw))
        y0 = int(rng.integers(0, h - bh))
        col = tuple(int(c) for c in rng.integers(155, 220, size=3))
        cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), col, -1)
    return img


def _rng_bbox_coords(rng, size: int = 320):
    """生成面积占比约 12%-24%（严格落在 8%-30% 内）的整数外接框。"""
    area_ratio = float(rng.uniform(0.12, 0.24))
    aspect = float(rng.uniform(0.78, 1.30))
    bw = int(round(math.sqrt(area_ratio * size * size * aspect)))
    bh = int(round(math.sqrt(area_ratio * size * size / aspect)))
    bw = max(48, min(bw, 180))
    bh = max(48, min(bh, 180))
    x1 = int(rng.integers(4, size - bw - 4)) if size - bw - 4 > 4 else 4
    y1 = int(rng.integers(4, size - bh - 4)) if size - bh - 4 > 4 else 4
    x1 = max(2, min(x1, size - 2 - bw))
    y1 = max(2, min(y1, size - 2 - bh))
    x2 = x1 + bw
    y2 = y1 + bh
    return int(x1), int(y1), int(x2), int(y2)


def _draw_shape(img, cls_id: int, x1: int, y1: int, x2: int, y2: int, rng) -> None:
    import cv2
    import numpy as np

    if cls_id == 0:
        # 可回收：蓝色实心矩形 + 白色横向条纹 + 细白边框
        cv2.rectangle(img, (x1, y1), (x2, y2), (210, 110, 30), -1)
        n_stripes = int(rng.integers(3, 5))
        for i in range(1, n_stripes + 1):
            sy = y1 + int(round(i * (y2 - y1) / float(n_stripes + 1)))
            cv2.line(img, (x1 + 4, sy), (x2 - 4, sy), (245, 245, 245), 3)
        cv2.rectangle(img, (x1, y1), (x2, y2), (245, 245, 245), 2)
    elif cls_id == 1:
        # 有害：红色实心圆/椭圆 或 黄色细环内红色三角
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        ax = max(8, (x2 - x1) // 2 - 1)
        ay = max(8, (y2 - y1) // 2 - 1)
        ring_color = (0, 220, 240)  # BGR 黄色
        red = (40, 40, 210)
        mode = int(rng.integers(0, 2))
        cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, ring_color, 3)
        if mode == 0:
            cv2.ellipse(
                img,
                (cx, cy),
                (max(6, ax - 8), max(6, ay - 8)),
                0,
                0,
                360,
                red,
                -1,
            )
        else:
            mx = max(8, int(round((x2 - x1) * 0.22)))
            top_y = y1 + max(8, int(round((y2 - y1) * 0.18)))
            bot_y = y2 - max(8, int(round((y2 - y1) * 0.16)))
            pts = np.array(
                [[cx, top_y], [x1 + mx, bot_y], [x2 - mx, bot_y]], dtype=np.int32
            )
            cv2.fillPoly(img, [pts], red)
    elif cls_id == 2:
        # 厨余：棕色/深绿实心梯形 + 顶部绿色小叶（合并进同一外接框）
        cx = (x1 + x2) // 2
        bw = x2 - x1
        bh = y2 - y1
        body = (50, 95, 150) if float(rng.random()) < 0.7 else (40, 110, 70)
        leaf = (40, 170, 60)
        leaf_h = max(12, int(round(bh * 0.26)))
        leaf_w = max(16, int(round(bw * 0.46)))
        lx1 = max(x1, cx - leaf_w // 2)
        lx2 = min(x2, lx1 + leaf_w)
        cv2.rectangle(img, (lx1, y1), (lx2, y1 + leaf_h), leaf, -1)
        top_y = y1 + leaf_h
        inset = max(6, int(round(bw * 0.16)))
        pts = np.array(
            [[x1, y2], [x2, y2], [x2 - inset, top_y], [x1 + inset, top_y]],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [pts], body)
    else:
        # 其他：灰色实心十字 + 黑色斜线纹
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        bw = x2 - x1
        bh = y2 - y1
        gray = (120, 120, 120)
        arm_w = max(10, int(round(bw * 0.34)))
        arm_h = max(10, int(round(bh * 0.34)))
        cv2.rectangle(img, (cx - arm_w // 2, y1), (cx + arm_w // 2, y2), gray, -1)
        cv2.rectangle(img, (x1, cy - arm_h // 2), (x2, cy + arm_h // 2), gray, -1)
        step = max(14, min(bw, bh) // 4)
        offset = x1 - bh
        while offset < x2:
            lo_x = max(x1, offset)
            hi_x = min(x2, offset + bh)
            if hi_x - lo_x >= 4:
                p1 = (int(round(lo_x)), int(round(y1 + (lo_x - offset))))
                p2 = (int(round(hi_x)), int(round(y1 + (hi_x - offset))))
                cv2.line(img, p1, p2, (15, 15, 15), 2)
            offset += step


def _make_synthetic_image(cls_id: int, rng, size: int = 320):
    img = _low_contrast_background(rng, size)
    x1, y1, x2, y2 = _rng_bbox_coords(rng, size)
    _draw_shape(img, cls_id, x1, y1, x2, y2, rng)
    return img, (x1, y1, x2, y2)


def _write_jpg(path: Path, img) -> None:
    import cv2

    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise RuntimeError(f"cv2.imencode 失败: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))


def generate_synthetic_dataset(run_id: str, seed: int = 42):
    """生成 20 张 train（每类 5 张）+ 8 张 val（每类 2 张）与 data.yaml。"""
    import numpy as np
    import yaml

    smoke_root = REPO_ROOT / ".cache" / "smoke_data" / run_id
    smoke_root.mkdir(parents=True, exist_ok=False)
    for split in ("train", "val"):
        (smoke_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (smoke_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    try:
        from src.category_map import CLASS_NAMES_EN as class_names
    except Exception:
        class_names = ["recyclable", "hazardous", "kitchen", "other"]

    for split, count in (("train", 20), ("val", 8)):
        for idx in range(count):
            cls_id = idx % 4
            img, (x1, y1, x2, y2) = _make_synthetic_image(cls_id, rng)
            x1 = int(max(2, min(x1, 318)))
            y1 = int(max(2, min(y1, 318)))
            x2 = int(max(2, min(x2, 318)))
            y2 = int(max(2, min(y2, 318)))
            if x2 <= x1 + 10 or y2 <= y1 + 10:
                raise RuntimeError(f"生成框过小: cls={cls_id} bbox={(x1, y1, x2, y2)}")
            area_ratio = ((x2 - x1) * (y2 - y1)) / float(320 * 320)
            if not (0.08 <= area_ratio <= 0.30):
                raise RuntimeError(
                    f"生成框面积占比超出 8%-30%: cls={cls_id} ratio={area_ratio:.4f} bbox={(x1, y1, x2, y2)}"
                )
            cx = ((x1 + x2) / 2.0) / 320.0
            cy = ((y1 + y2) / 2.0) / 320.0
            bw = (x2 - x1) / 320.0
            bh = (y2 - y1) / 320.0
            if not all(0.0 < v < 1.0 for v in (cx, cy, bw, bh)):
                raise RuntimeError(
                    f"YOLO 归一化坐标越界: cls={cls_id} cx={cx} cy={cy} bw={bw} bh={bh}"
                )
            stem = f"{split}_{idx:02d}_cls{cls_id}"
            img_path = smoke_root / "images" / split / f"{stem}.jpg"
            label_path = smoke_root / "labels" / split / f"{stem}.txt"
            _write_jpg(img_path, img)
            label_path.write_text(
                f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n",
                encoding="utf-8",
            )

    smoke_yaml = smoke_root / "data.yaml"
    data_cfg = {
        "path": str(smoke_root.resolve()).replace(os.sep, "/"),
        "train": "images/train",
        "val": "images/val",
        "nc": 4,
        "names": list(class_names),
    }
    smoke_yaml.write_text(
        yaml.safe_dump(data_cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    prepare_ultralytics_label_caches(smoke_yaml, smoke_root)
    val_samples = choose_sample_pair(smoke_root)
    return smoke_root, smoke_yaml, val_samples


def choose_sample_pair(smoke_root: Path) -> list[Path]:
    """从合成 val 图里优先挑类别 0 与类别 2 各一张，确保刚好两张（若可得）。"""
    val_dir = smoke_root / "images" / "val"
    labels_dir = smoke_root / "labels" / "val"
    by_cls: dict[int, list[Path]] = {}
    all_imgs: list[Path] = []
    if val_dir.is_dir():
        for p in sorted(val_dir.glob("*.jpg")):
            if not p.is_file():
                continue
            all_imgs.append(p)
            lab = labels_dir / (p.stem + ".txt")
            if lab.is_file():
                try:
                    lines = [ln.strip() for ln in lab.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    if lines:
                        cid = int(lines[0].split()[0])
                        by_cls.setdefault(cid, []).append(p)
                except Exception:
                    pass
    picks: list[Path] = []
    for cid in (0, 2):
        if by_cls.get(cid):
            picks.append(by_cls[cid][0])
    for p in all_imgs:
        if len(picks) >= 2:
            break
        if p not in picks:
            picks.append(p)
    return picks[:2]


def prepare_ultralytics_label_caches(smoke_yaml: Path, smoke_root: Path) -> list[dict]:
    """预生成 Ultralytics 标准 labels/{train,val}.cache，规避沙箱命名管道限制。

    背景：Ultralytics 8.3.253 的 ``YOLODataset.cache_labels()`` 使用
    ``multiprocessing.pool.ThreadPool``，在 Windows 下会创建命名管道；DSH
    workspace-write 沙箱禁止打开命名管道，导致 ``WinError 5 拒绝访问``。
    这里使用 Ultralytics 自己的 ``verify_image_label`` / ``get_hash`` /
    ``DATASET_CACHE_VERSION`` 串行扫描合成标签（仅 20+8 张图），生成与官方
    ``cache_labels`` 完全同格式、同哈希的 ``*.cache``，使 ``get_labels()``
    直接命中缓存，不改变任何训练/验收判据。
    """
    import numpy as np
    from ultralytics.data.dataset import DATASET_CACHE_VERSION
    from ultralytics.data.utils import (
        IMG_FORMATS,
        get_hash,
        img2label_paths,
        verify_image_label,
    )

    out: list[dict] = []
    for split in ("train", "val"):
        images_dir = (smoke_root / "images" / split).resolve()
        f = glob.glob(str(images_dir / "**" / "*.*"), recursive=True)
        im_files = sorted(
            x.replace("/", os.sep)
            for x in f
            if x.rpartition(".")[-1].lower() in IMG_FORMATS
        )
        if not im_files:
            raise RuntimeError(f"合成数据 {split} 集为空: {images_dir}")
        label_files = img2label_paths(im_files)
        labels: list[dict] = []
        nm = nf = ne = nc = 0
        msgs: list[str] = []
        for im_file, lb_file in zip(im_files, label_files):
            (
                im_file_o,
                lb,
                shape,
                segments,
                keypoint,
                nm_f,
                nf_f,
                ne_f,
                nc_f,
                msg,
            ) = verify_image_label((im_file, lb_file, "", False, 4, 0, 0, False))
            nm += nm_f
            nf += nf_f
            ne += ne_f
            nc += nc_f
            if msg:
                msgs.append(msg)
            if im_file_o:
                labels.append(
                    {
                        "im_file": im_file_o,
                        "shape": shape,
                        "cls": lb[:, 0:1],
                        "bboxes": lb[:, 1:],
                        "segments": segments,
                        "keypoints": keypoint,
                        "normalized": True,
                        "bbox_format": "xywh",
                    }
                )
        cache = {
            "labels": labels,
            "hash": get_hash(label_files + im_files),
            "results": (nf, nm, ne, nc, len(im_files)),
            "msgs": msgs,
            "version": DATASET_CACHE_VERSION,
        }
        cache_path = Path(label_files[0]).parent.with_suffix(".cache")
        with open(cache_path, "wb") as fh:
            np.save(fh, cache)
        out.append(
            {
                "split": split,
                "cache_path": rel_posix(cache_path),
                "images": len(im_files),
                "found": nf,
            }
        )
    return out


# ---------------------------------------------------------------------------
# results.csv 解析与训练验收
# ---------------------------------------------------------------------------


def parse_results_csv(csv_path: Path) -> list[dict]:
    """读取 Ultralytics/YOLOv5 的 results.csv，strip 每个列名后返回行字典列表。"""
    if not Path(csv_path).is_file():
        return []
    rows: list[dict] = []
    try:
        with open(csv_path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for raw in reader:
                row = {}
                for k, v in raw.items():
                    if k is None:
                        continue
                    row[str(k).strip()] = "" if v is None else str(v).strip()
                if any(val != "" for val in row.values()):
                    rows.append(row)
    except Exception:
        return []
    return rows


def analyze_results_rows(rows: list[dict], require_box_nonneg: bool = False) -> dict:
    """校验 train/* loss 有限、metrics/*（若存在）有限；E3 额外要求 box_loss >= -1e-4。"""
    out = {
        "rows": len(rows),
        "loss_keys": [],
        "losses_finite": False,
        "box_nonneg": None,
        "metrics_finite": True,
        "last_losses": {},
        "last_metrics": {},
    }
    if not rows:
        return out
    last = rows[-1]
    loss_keys = sorted(k for k in last.keys() if k.startswith("train/"))
    out["loss_keys"] = loss_keys
    all_finite = len(loss_keys) > 0
    box_vals: list[float] = []
    for k in loss_keys:
        for row in rows:
            raw = str(row.get(k, "")).strip()
            if raw == "":
                all_finite = False
                continue
            try:
                v = float(raw)
            except Exception:
                all_finite = False
                continue
            if not math.isfinite(v):
                all_finite = False
            if k == "train/box_loss":
                box_vals.append(v)
        try:
            v_last = float(str(last.get(k, "")).strip())
            if math.isfinite(v_last):
                out["last_losses"][k.split("/", 1)[1]] = v_last
        except Exception:
            pass
    out["losses_finite"] = bool(all_finite)
    if require_box_nonneg:
        if "train/box_loss" in loss_keys and box_vals:
            out["box_nonneg"] = bool(all(v >= -1e-4 for v in box_vals))
        else:
            out["box_nonneg"] = False
    metric_keys = sorted(k for k in last.keys() if k.startswith("metrics/"))
    metrics_finite = True
    for k in metric_keys:
        for row in rows:
            raw = str(row.get(k, "")).strip()
            if raw == "":
                continue
            try:
                v = float(raw)
            except Exception:
                metrics_finite = False
                continue
            if not math.isfinite(v):
                metrics_finite = False
        try:
            v_last = float(str(last.get(k, "")).strip())
            if math.isfinite(v_last):
                out["last_metrics"][k.split("/", 1)[1]] = v_last
        except Exception:
            pass
    out["metrics_finite"] = bool(metrics_finite)
    return out


# ---------------------------------------------------------------------------
# 4 组训练与权重回读推理
# ---------------------------------------------------------------------------


def get_group_defs() -> list[dict]:
    return [
        {
            "name": "smoke_E0",
            "cfg": "yolov8n.yaml",
            "iou": "ciou",
            "desc": "官方基线 YOLOv8n CIoU",
        },
        {
            "name": "smoke_E1",
            "cfg": str((REPO_ROOT / "configs" / "yolov8n-ghost.yaml").resolve()),
            "iou": "ciou",
            "desc": "Ghost 轻量化",
        },
        {
            "name": "smoke_E2",
            "cfg": str((REPO_ROOT / "configs" / "yolov8n-cbam.yaml").resolve()),
            "iou": "ciou",
            "desc": "CBAM 注意力",
        },
        {
            "name": "smoke_E3",
            "cfg": "yolov8n.yaml",
            "iou": "wiou",
            "desc": "WIoU 损失",
        },
    ]


def parse_run_dir(output_text: str, smoke_project_abs: str, group_name: str) -> Path:
    found: str | None = None
    for line in (output_text or "").splitlines():
        s = line.strip()
        if s.startswith("TRAIN_SAVE_DIR="):
            val = s.split("=", 1)[1].strip()
            if val:
                found = val
    candidates: list[Path] = []
    if found:
        candidates.append(Path(found))
    candidates.append(Path(smoke_project_abs) / group_name)
    for c in candidates:
        try:
            if c.is_dir():
                return c.resolve()
        except OSError:
            pass
    return candidates[-1].resolve()


def run_one_group(
    gdef: dict,
    python_exe: str,
    weights_pt: Path,
    smoke_yaml: Path,
    smoke_project_abs: str,
    logs_dir: Path,
    run_id: str,
) -> dict:
    group_name = gdef["name"]
    cmd = [
        python_exe,
        "-m",
        "src.train",
        "--cfg",
        gdef["cfg"],
        "--weights",
        str(weights_pt),
        "--data",
        str(smoke_yaml),
        "--iou",
        gdef["iou"],
        "--epochs",
        "2",
        "--imgsz",
        "320",
        "--batch",
        "8",
        "--workers",
        "0",
        "--device",
        "0",
        "--project",
        str(smoke_project_abs),
        "--name",
        group_name,
        "--seed",
        "42",
        "--patience",
        "2",
    ]
    log_path = logs_dir / f"{group_name}_{run_id}.log"
    res = run_cmd_list(cmd, log_path, timeout_s=600)

    run_dir = parse_run_dir(res.get("output", ""), smoke_project_abs, group_name)
    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    results_csv = run_dir / "results.csv"
    rows = parse_results_csv(results_csv)
    analysis = analyze_results_rows(rows, require_box_nonneg=(gdef["iou"] == "wiou"))
    best_exists = best_pt.is_file()
    last_exists = last_pt.is_file()
    train_ok = bool(
        res["returncode"] == 0
        and not res["timed_out"]
        and best_exists
        and last_exists
        and analysis["rows"] >= 2
        and analysis["losses_finite"]
        and analysis["metrics_finite"]
        and (gdef["iou"] != "wiou" or analysis["box_nonneg"] is True)
    )
    return {
        "name": group_name,
        "desc": gdef.get("desc", ""),
        "cfg": gdef["cfg"],
        "iou": gdef["iou"],
        "params_m": 0.0,
        "epochs_done": int(analysis["rows"]),
        "losses_last": analysis["last_losses"],
        "metrics_last": analysis["last_metrics"],
        "status": "FAIL",
        "train_ok": train_ok,
        "train_checks": {
            "returncode_ok": res["returncode"] == 0,
            "not_timed_out": not res["timed_out"],
            "best_pt_exists": best_exists,
            "last_pt_exists": last_exists,
            "results_csv_exists": results_csv.is_file(),
            "results_rows": int(analysis["rows"]),
            "loss_keys": analysis["loss_keys"],
            "losses_finite": bool(analysis["losses_finite"]),
            "metrics_finite": bool(analysis["metrics_finite"]),
            "box_nonneg": analysis["box_nonneg"],
        },
        "returncode": int(res["returncode"]),
        "timed_out": bool(res["timed_out"]),
        "duration_s": float(res["duration_s"]),
        "command": [str(c) for c in cmd],
        "log": res["log"],
        "run_dir": rel_posix(run_dir),
        "best_pt": rel_posix(best_pt),
        "last_pt": rel_posix(last_pt),
        "results_csv": rel_posix(results_csv),
        "best_pt_bytes": best_pt.stat().st_size if best_exists else 0,
        "sample_infer_status": "not_run",
        "sample_ok": False,
        "sample_detections": 0,
        "reload_infer_ok": False,
        "note": "",
    }


def count_params_million(det) -> float:
    try:
        yolo_obj = getattr(det, "model", det)
        nn_mod = getattr(yolo_obj, "model", yolo_obj)
        total = sum(int(p.numel()) for p in nn_mod.parameters())
        return round(total / 1_000_000.0, 3)
    except Exception:
        return 0.0


def run_sample_inference(best_pt: Path, samples: list[Path]) -> dict:
    """在当前进程内用 Detector 回读 best.pt 并推理两张 val 样图。"""
    import numpy as np
    from src.detector import Detector, imread_unicode

    out = {
        "ok": False,
        "params_m": 0.0,
        "detections_total": 0,
        "sample_infer_status": "",
        "note": "",
    }
    try:
        det = Detector(str(best_pt), conf=0.10, device="cpu")
    except Exception as exc:
        out["note"] = f"Detector 加载失败: {type(exc).__name__}: {exc}"
        out["sample_infer_status"] = f"load_failed:{type(exc).__name__}"
        return out
    out["params_m"] = count_params_million(det)
    parts: list[str] = []
    all_ok = True
    total = 0
    for sp in samples:
        sp = Path(sp)
        try:
            src_img = imread_unicode(sp)
            expected_shape = tuple(src_img.shape) if src_img is not None else None
            r = det.predict(str(sp))
            st = r.get("status")
            dets = r.get("detections")
            ann = r.get("annotated")
            n = len(dets) if isinstance(dets, list) else 0
            total += n
            shape_ok = (
                isinstance(ann, np.ndarray)
                and expected_shape is not None
                and tuple(ann.shape) == expected_shape
            )
            ok = (st in SAMPLE_STATUS_VALID) and isinstance(dets, list) and shape_ok
            if not ok:
                all_ok = False
            parts.append(f"{sp.name}:{st}/n={n}/shape_ok={bool(shape_ok)}")
        except Exception as exc:
            all_ok = False
            parts.append(f"{sp.name}:exception({type(exc).__name__}:{exc})")
    out["ok"] = bool(all_ok)
    out["detections_total"] = int(total)
    out["sample_infer_status"] = "; ".join(parts)
    return out


def attach_sample_inference(group: dict, samples: list[Path]) -> None:
    best_pt = REPO_ROOT / group["best_pt"]
    if not best_pt.is_file():
        group["sample_infer_status"] = "skipped_best_pt_missing"
        group["sample_ok"] = False
        group["reload_infer_ok"] = False
        return
    attempt = run_sample_inference(best_pt, samples)
    group["params_m"] = float(attempt["params_m"])
    group["sample_ok"] = bool(attempt["ok"])
    group["sample_detections"] = int(attempt["detections_total"])
    group["sample_infer_status"] = str(attempt["sample_infer_status"])
    group["reload_infer_ok"] = bool(attempt["ok"])
    if attempt.get("note"):
        group["note"] = str(attempt["note"])


def run_e2_reload_subprocess(
    python_exe: str,
    e2_best_pt: Path,
    sample_img: Path,
    logs_dir: Path,
    run_id: str,
) -> dict:
    """全新独立子进程加载 E2 CBAM best.pt 并推理，验证真实反序列化。"""
    reload_code = (
        "import sys; from src.detector import Detector; "
        "det = Detector(sys.argv[1], device='cpu'); "
        "r = det.predict(sys.argv[2]); "
        "assert r['status'] in ('ok','low_confidence','no_detection'); "
        "print('RELOAD_INFER_OK', r['status'], len(r['detections']))"
    )
    cmd = [python_exe, "-c", reload_code, str(e2_best_pt), str(sample_img)]
    log_path = logs_dir / f"e2_reload_{run_id}.log"
    res = run_cmd_list(cmd, log_path, timeout_s=120)
    ok = (
        res["returncode"] == 0
        and not res["timed_out"]
        and ("RELOAD_INFER_OK" in res.get("output", ""))
    )
    return {
        "ok": bool(ok),
        "returncode": int(res["returncode"]),
        "timed_out": bool(res["timed_out"]),
        "duration_s": float(res["duration_s"]),
        "log": res["log"],
        "tail": res["tail"],
        "command": [str(c) for c in cmd],
    }


# ---------------------------------------------------------------------------
# YOLOv5s 对照准备与 2 epoch 微冒烟
# ---------------------------------------------------------------------------


def _cmd_summary(res: dict, cmd: list[str], tail_lines: int = 25) -> dict:
    return {
        "command": [str(c) for c in cmd],
        "returncode": int(res["returncode"]),
        "timed_out": bool(res["timed_out"]),
        "duration_s": float(res["duration_s"]),
        "log": res["log"],
        "tail": (res.get("tail") or "").splitlines()[-tail_lines:],
    }


def _y5_compat_prelude(y5_root_posix: str, patch_pool: bool = False) -> str:
    """YOLOv5 包装脚本前置兼容层（仅进程内桩与沙箱兼容，不修改 .venv 或 YOLOv5 源码）。

    - numpy 1.26 兼容别名：np.int/np.float/np.bool；
    - 项目 .venv 未安装 IPython / tqdm：提供最小 in-process 桩；
    - 关闭 YOLOv5_AUTOINSTALL，避免 check_requirements 触发 pip install；
    - patch_pool=True 时把 utils.dataloaders.Pool 替换为串行等价实现，规避
      DSH Windows 沙箱禁止命名管道导致 multiprocessing.Pool 报 WinError 5。
    """
    lines = [
        "import os, sys, types, importlib.machinery as _im\n",
        "import numpy as np\n",
        "np.int = int\n",
        "np.float = float\n",
        "np.bool = bool\n",
        f"sys.path.insert(0, {y5_root_posix!r})\n",
        "os.environ['Yolov5_AUTOINSTALL'] = 'false'\n",
        "_ip = types.ModuleType('IPython')\n",
        "_ip_display = types.ModuleType('IPython.display')\n",
        "_ip.__spec__ = _im.ModuleSpec('IPython', loader=None)\n",
        "_ip_display.__spec__ = _im.ModuleSpec('IPython.display', loader=None)\n",
        "_ip_display.display = lambda *a, **k: None\n",
        "_ip_display.clear_output = lambda *a, **k: None\n",
        "_ip.display = _ip_display\n",
        "_ip.get_ipython = lambda *a, **k: None\n",
        "_ip.version_info = (8, 25, 0)\n",
        "sys.modules['IPython'] = _ip\n",
        "sys.modules['IPython.display'] = _ip_display\n",
        "class _TqdmStub:\n",
        "    def __init__(self, iterable=None, *args, **kwargs):\n",
        "        self.iterable = iterable\n",
        "        self.total = kwargs.get('total', None)\n",
        "        self.desc = kwargs.get('desc', '') or ''\n",
        "        self.n = kwargs.get('initial', 0) or 0\n",
        "        self.disable = kwargs.get('disable', False)\n",
        "    def __iter__(self):\n",
        "        if self.iterable is not None:\n",
        "            for item in self.iterable:\n",
        "                self.n += 1\n",
        "                yield item\n",
        "    def __len__(self):\n",
        "        try:\n",
        "            return len(self.iterable)\n",
        "        except Exception:\n",
        "            return self.total or 0\n",
        "    def __enter__(self):\n",
        "        return self\n",
        "    def __exit__(self, *a):\n",
        "        return False\n",
        "    def update(self, n=1):\n",
        "        self.n += n\n",
        "    def set_description(self, desc=None, refresh=True):\n",
        "        self.desc = desc or ''\n",
        "    def set_description_str(self, desc=None, refresh=True):\n",
        "        self.desc = desc or ''\n",
        "    def set_postfix(self, *a, **k):\n",
        "        pass\n",
        "    def set_postfix_str(self, *a, **k):\n",
        "        pass\n",
        "    def reset(self, total=None):\n",
        "        self.n = 0\n",
        "        if total is not None:\n",
        "            self.total = total\n",
        "    def close(self):\n",
        "        pass\n",
        "    def refresh(self, *a, **k):\n",
        "        pass\n",
        "    def clear(self, *a, **k):\n",
        "        pass\n",
        "    def write(self, *a, **k):\n",
        "        pass\n",
        "_tqdm_mod = types.ModuleType('tqdm')\n",
        "_tqdm_mod.__spec__ = _im.ModuleSpec('tqdm', loader=None)\n",
        "_tqdm_mod.tqdm = _TqdmStub\n",
        "sys.modules['tqdm'] = _tqdm_mod\n",
    ]
    if patch_pool:
        lines.extend(
            [
                "import utils.dataloaders as _y5dl\n",
                "class _SerialPool:\n",
                "    def __init__(self, processes=None):\n",
                "        pass\n",
                "    def __enter__(self):\n",
                "        return self\n",
                "    def __exit__(self, *a):\n",
                "        return False\n",
                "    def imap(self, func, iterable):\n",
                "        return [func(x) for x in iterable]\n",
                "_y5dl.Pool = _SerialPool\n",
            ]
        )
    return "".join(lines)


def run_yolov5_reference(python_exe: str, smoke_yaml: Path, logs_dir: Path, run_id: str) -> dict:
    result = {
        "status": "FAIL",
        "stage": "init",
        "reason": "",
        "returncode": None,
        "timed_out": False,
        "tail": [],
        "y5_root": None,
        "project": None,
        "run_dir": None,
        "results_csv": None,
        "best_pt": None,
        "clone": None,
        "build": None,
        "train": None,
    }
    y5_root = REPO_ROOT / ".cache" / "yolov5"
    result["y5_root"] = rel_posix(y5_root)
    try:
        # 1) 克隆/确认 YOLOv5 v7.0 源码
        if not (y5_root / "train.py").is_file():
            clone_log = logs_dir / f"yolov5_clone_{run_id}.log"
            clone_cmd = [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                "v7.0",
                "https://github.com/ultralytics/yolov5.git",
                str(y5_root),
            ]
            clone_res = run_cmd_list(clone_cmd, clone_log, timeout_s=300)
            result["clone"] = _cmd_summary(clone_res, clone_cmd)
            if (
                clone_res["returncode"] != 0
                or clone_res["timed_out"]
                or not (y5_root / "train.py").is_file()
            ):
                result["status"] = "FAIL"
                result["stage"] = "clone"
                result["returncode"] = int(clone_res["returncode"])
                result["timed_out"] = bool(clone_res["timed_out"])
                result["tail"] = (clone_res.get("tail") or "").splitlines()[-25:]
                result["reason"] = "git clone YOLOv5 v7.0 失败或未得到 train.py"
                return result
        else:
            result["clone"] = {"skipped": True, "reason": "已存在 .cache/yolov5/train.py"}

        # 2) 模型构建 dry 检查（numpy 1.26 兼容别名注入）
        y5_root_posix = y5_root.resolve().as_posix()
        y5_cfg_posix = (y5_root / "models" / "yolov5s.yaml").resolve().as_posix()
        dry_code = (
            _y5_compat_prelude(y5_root_posix, patch_pool=False)
            +
            "import torch\n"
            "from models.yolo import Model\n"
            f"m = Model(cfg={y5_cfg_posix!r}, ch=3, nc=4)\n"
            "m.eval()\n"
            "with torch.no_grad():\n"
            "    y = m(torch.randn(1, 3, 320, 320))\n"
            "def _check(o):\n"
            "    if isinstance(o, torch.Tensor):\n"
            "        assert torch.isfinite(o).all(), 'non-finite output'\n"
            "    elif isinstance(o, (list, tuple)):\n"
            "        for v in o:\n"
            "            _check(v)\n"
            "    elif isinstance(o, dict):\n"
            "        for v in o.values():\n"
            "            _check(v)\n"
            "_check(y)\n"
            "print('Y5_BUILD_OK')\n"
        )
        build_log = logs_dir / f"yolov5_build_{run_id}.log"
        build_cmd = [python_exe, "-c", dry_code]
        build_res = run_cmd_list(build_cmd, build_log, timeout_s=90)
        result["build"] = _cmd_summary(build_res, build_cmd)
        build_ok = (
            build_res["returncode"] == 0
            and not build_res["timed_out"]
            and ("Y5_BUILD_OK" in build_res.get("output", ""))
        )
        if not build_ok:
            result["status"] = "FAIL"
            result["stage"] = "build"
            result["returncode"] = int(build_res["returncode"])
            result["timed_out"] = bool(build_res["timed_out"])
            result["tail"] = (build_res.get("tail") or "").splitlines()[-25:]
            result["reason"] = "YOLOv5 模型构建 dry 检查失败（未输出 Y5_BUILD_OK）"
            return result

        # 3) 2 epoch 微冒烟（runpy 执行 YOLOv5 train.py）
        y5_weights = REPO_ROOT / "weights" / "yolov5s.pt"
        if not y5_weights.is_file():
            result["status"] = "BUILD_ONLY_PASS"
            result["stage"] = "train"
            result["reason"] = (
                f"预训练权重不存在: {rel_posix(y5_weights)}，模型构建已通过但未执行 2 epoch 微冒烟"
            )
            return result

        y5_project = REPO_ROOT / "runs" / "phase0_smoke" / f"y5_{run_id}"
        y5_project.mkdir(parents=True, exist_ok=False)
        y5_run_dir = y5_project / "smoke_C1_yolov5s"
        result["project"] = rel_posix(y5_project)
        result["run_dir"] = rel_posix(y5_run_dir)
        smoke_yaml_posix = Path(smoke_yaml).resolve().as_posix()
        y5_weights_posix = y5_weights.resolve().as_posix()
        y5_project_posix = y5_project.resolve().as_posix()
        train_py_posix = (y5_root / "train.py").resolve().as_posix()
        train_code = (
            _y5_compat_prelude(y5_root_posix, patch_pool=True)
            +
            "import runpy, sys\n"
            "sys.argv = ['train.py', '--img', '320', '--batch', '8', '--epochs', '2', "
            f"'--data', {smoke_yaml_posix!r}, '--cfg', {y5_cfg_posix!r}, "
            f"'--weights', {y5_weights_posix!r}, '--workers', '0', "
            f"'--project', {y5_project_posix!r}, '--name', 'smoke_C1_yolov5s', "
            "'--exist-ok', '--device', '0', '--patience', '2', '--seed', '42']\n"
            f"runpy.run_path({train_py_posix!r}, run_name='__main__')\n"
        )
        train_log = logs_dir / f"yolov5_train_{run_id}.log"
        train_cmd = [python_exe, "-c", train_code]
        train_res = run_cmd_list(train_cmd, train_log, timeout_s=300)
        result["train"] = _cmd_summary(train_res, train_cmd)

        y5_results_csv = y5_run_dir / "results.csv"
        y5_best = y5_run_dir / "weights" / "best.pt"
        rows = parse_results_csv(y5_results_csv)
        analysis = analyze_results_rows(rows, require_box_nonneg=False)
        if y5_results_csv.is_file():
            result["results_csv"] = rel_posix(y5_results_csv)
        if y5_best.is_file():
            result["best_pt"] = rel_posix(y5_best)
        result["returncode"] = int(train_res["returncode"])
        result["timed_out"] = bool(train_res["timed_out"])
        result["tail"] = (train_res.get("tail") or "").splitlines()[-25:]
        y5_train_ok = bool(
            train_res["returncode"] == 0
            and not train_res["timed_out"]
            and y5_results_csv.is_file()
            and y5_best.is_file()
            and analysis["rows"] >= 2
            and analysis["losses_finite"]
            and analysis["metrics_finite"]
        )
        if y5_train_ok:
            result["status"] = "PASS"
            result["stage"] = "done"
            result["reason"] = "YOLOv5s 2 epoch 微冒烟通过"
        else:
            result["status"] = "BUILD_ONLY_PASS"
            result["stage"] = "train"
            result["reason"] = (
                "模型构建 dry 检查通过（Y5_BUILD_OK），但 2 epoch 微冒烟未通过"
            )
        return result
    except Exception as exc:
        result["status"] = "FAIL"
        tb_lines = traceback.format_exc().splitlines()
        result["reason"] = f"YOLOv5 对照流程异常: {type(exc).__name__}: {exc}"
        result["tail"] = tb_lines[-25:]
        return result


# ---------------------------------------------------------------------------
# 根目录清洁与证据汇总
# ---------------------------------------------------------------------------


def cleanup_root_assets() -> list[dict]:
    """把 Ultralytics/YOLOv5 自动下载到根目录的少量素材移动到 .cache 下（只移动，不删除）。"""
    moved: list[dict] = []
    dest_dir = REPO_ROOT / ".cache" / "ultralytics_amp_assets"
    candidates: list[Path] = []
    for name in ("yolo11n.pt", "bus.jpg", "zidane.jpg"):
        p = REPO_ROOT / name
        if p.is_file():
            candidates.append(p)
    for p in sorted(REPO_ROOT.glob("*.pt")):
        if p.is_file() and p.name.lower().startswith("yolo") and p not in candidates:
            candidates.append(p)
    for src in candidates:
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / src.name
            if dest.exists():
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                dest = dest_dir / f"{src.stem}_{stamp}{src.suffix}"
                n = 1
                while dest.exists():
                    dest = dest_dir / f"{src.stem}_{stamp}_{n}{src.suffix}"
                    n += 1
            shutil.move(str(src), str(dest))
            moved.append({"from": rel_posix(src), "to": rel_posix(dest)})
        except Exception as exc:
            moved.append(
                {
                    "from": rel_posix(src),
                    "to": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return moved


def collect_env_info() -> dict:
    info = {
        "torch_version": None,
        "cuda_available": False,
        "gpu_name": None,
        "ultralytics_version": None,
        "numpy_version": None,
    }
    try:
        import numpy as _np

        info["numpy_version"] = _np.__version__
    except Exception as exc:
        info["numpy_version"] = f"error: {exc}"
    try:
        import torch

        info["torch_version"] = torch.__version__
        try:
            cuda = bool(torch.cuda.is_available())
            info["cuda_available"] = cuda
            if cuda:
                info["gpu_name"] = torch.cuda.get_device_name(0)
        except Exception:
            pass
    except Exception as exc:
        info["torch_version"] = f"error: {exc}"
    try:
        import ultralytics

        info["ultralytics_version"] = ultralytics.__version__
    except Exception as exc:
        info["ultralytics_version"] = f"error: {exc}"
    return info


def read_previous_yolov5_reference(json_path: Path):
    try:
        if not json_path.is_file():
            return None
        data = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            ref = data.get("yolov5_reference")
            if isinstance(ref, dict) and ref:
                return ref
    except Exception:
        return None
    return None


def write_outputs(summary: dict, groups: list[dict], csv_path: Path, json_path: Path) -> None:
    rows = []
    for g in groups:
        losses = g.get("losses_last") or {}
        rows.append(
            {
                "group": g["name"],
                "cfg": g["cfg"],
                "iou": g["iou"],
                "params_m": g["params_m"],
                "epochs_done": g["epochs_done"],
                "last_box_loss": "" if losses.get("box_loss") is None else losses.get("box_loss"),
                "last_cls_loss": "" if losses.get("cls_loss") is None else losses.get("cls_loss"),
                "last_dfl_loss": "" if losses.get("dfl_loss") is None else losses.get("dfl_loss"),
                "status": g["status"],
                "sample_detections": g["sample_detections"],
                "best_pt_bytes": g["best_pt_bytes"],
                "reload_infer_ok": g["reload_infer_ok"],
            }
        )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    json_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    with open(json_path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    parser = argparse.ArgumentParser(
        description="阶段 0 冒烟训练：合成小数据 4 组训练 + 权重回读 + YOLOv5s 对照"
    )
    parser.add_argument(
        "--skip-yolov5",
        action="store_true",
        default=False,
        help="跳过 YOLOv5s 对照准备与微冒烟，并保留旧 JSON 中的 yolov5_reference（若存在）",
    )
    args = parser.parse_args(argv)

    docs_results = REPO_ROOT / "docs" / "results"
    summary_path = docs_results / "phase0_smoke_summary.json"
    csv_path = docs_results / "phase0_smoke_metrics.csv"

    preserved_y5 = (
        read_previous_yolov5_reference(summary_path) if args.skip_yolov5 else None
    )

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:4]
    created_at = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"[smoke_train] run_id={run_id}", flush=True)

    w_pt = (REPO_ROOT / "weights" / "yolov8n.pt").resolve()
    if not w_pt.is_file():
        raise FileNotFoundError(f"预训练权重不存在，无法执行冒烟训练: {w_pt}")

    python_exe = get_child_python()
    try:
        (REPO_ROOT / ".cache" / "torch").mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

    smoke_project_dir = REPO_ROOT / "runs" / "phase0_smoke" / f"exp_{run_id}"
    smoke_project_dir.mkdir(parents=True, exist_ok=False)
    smoke_project_abs = str(smoke_project_dir.resolve())
    logs_dir = REPO_ROOT / "runs" / "phase0_smoke" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    env_info = collect_env_info()
    smoke_root, smoke_yaml, samples = generate_synthetic_dataset(run_id)
    print(
        f"[smoke_train] 合成数据: {rel_posix(smoke_root)} (train=20, val=8, samples={len(samples)})",
        flush=True,
    )
    print(
        f"[smoke_train] 训练输出总目录: {rel_posix(smoke_project_dir)}",
        flush=True,
    )
    print(
        f"[smoke_train] python={python_exe} ; YOLOv5s 对照: "
        + ("跳过（合并旧结果）" if args.skip_yolov5 else "完整执行"),
        flush=True,
    )

    groups: list[dict] = []
    for gdef in get_group_defs():
        print(
            f"[smoke_train] 开始训练 {gdef['name']} (cfg={gdef['cfg']}, iou={gdef['iou']})",
            flush=True,
        )
        gr = run_one_group(
            gdef, python_exe, w_pt, smoke_yaml, smoke_project_abs, logs_dir, run_id
        )
        groups.append(gr)
        print(
            f"[smoke_train] {gdef['name']} 训练结束 rc={gr['returncode']} "
            f"timed_out={gr['timed_out']} duration={gr['duration_s']}s "
            f"results_rows={gr['epochs_done']} train_ok={gr['train_ok']}",
            flush=True,
        )

    for gr in groups:
        attach_sample_inference(gr, samples)
        print(
            f"[smoke_train] {gr['name']} 当前进程权重回读推理: ok={gr['sample_ok']} "
            f"status={gr['sample_infer_status']} params_m={gr['params_m']}",
            flush=True,
        )

    e2_reload: dict = {
        "ok": False,
        "returncode": None,
        "timed_out": False,
        "duration_s": 0.0,
        "log": "",
        "tail": "",
        "reason": "未找到 smoke_E2 组结果",
    }
    e2_group = next((g for g in groups if g["name"] == "smoke_E2"), None)
    if e2_group is not None:
        e2_best = REPO_ROOT / e2_group["best_pt"]
        if e2_best.is_file() and samples:
            e2_reload = run_e2_reload_subprocess(
                python_exe, e2_best, samples[0].resolve(), logs_dir, run_id
            )
        else:
            e2_reload = {
                "ok": False,
                "returncode": None,
                "timed_out": False,
                "duration_s": 0.0,
                "log": "",
                "tail": "",
                "reason": "smoke_E2 的 best.pt 不存在或无可用样图",
            }
        e2_group["reload_infer_ok"] = bool(
            e2_group.get("sample_ok") and e2_reload.get("ok")
        )
        e2_group["reload_subprocess_ok"] = bool(e2_reload.get("ok"))
        e2_group["reload_subprocess_returncode"] = e2_reload.get("returncode")
        print(
            f"[smoke_train] smoke_E2 新子进程回读: ok={e2_reload.get('ok')} "
            f"rc={e2_reload.get('returncode')}",
            flush=True,
        )

    for gr in groups:
        if gr["name"] == "smoke_E2":
            gr["status"] = (
                "PASS"
                if (gr["train_ok"] and gr["sample_ok"] and gr["reload_infer_ok"])
                else "FAIL"
            )
        else:
            gr["status"] = (
                "PASS" if (gr["train_ok"] and gr["sample_ok"]) else "FAIL"
            )
        print(f"SMOKE_GROUP {gr['name']} {gr['status']}", flush=True)

    if args.skip_yolov5:
        if preserved_y5:
            y5_ref = preserved_y5
            print(
                "[smoke_train] --skip-yolov5: 已保留旧 JSON 中的 yolov5_reference",
                flush=True,
            )
        else:
            y5_ref = {
                "status": "SKIPPED",
                "stage": "skipped",
                "reason": "--skip-yolov5 且旧 JSON 中无可用 yolov5_reference",
                "returncode": None,
                "timed_out": False,
                "tail": [],
            }
    else:
        y5_ref = run_yolov5_reference(python_exe, smoke_yaml, logs_dir, run_id)
        print(
            f"[smoke_train] YOLOv5s 对照: status={y5_ref.get('status')} "
            f"stage={y5_ref.get('stage')} reason={y5_ref.get('reason')}",
            flush=True,
        )

    cleanup_moved = cleanup_root_assets()

    core_smoke_pass = bool(
        len(groups) == 4
        and all(
            g["train_ok"] and g["sample_ok"] and g["status"] == "PASS"
            for g in groups
        )
        and bool(e2_reload.get("ok"))
    )

    summary = {
        "created_at": created_at,
        "run_id": run_id,
        "smoke_data_root": rel_posix(smoke_root),
        "smoke_data_yaml": rel_posix(smoke_yaml),
        "smoke_project": rel_posix(smoke_project_dir),
        "val_samples": [rel_posix(p) for p in samples],
        "synthetic_spec": {
            "train_images": 20,
            "val_images": 8,
            "imgsz": 320,
            "epochs": 2,
            "batch": 8,
            "workers": 0,
            "seed": 42,
            "image_shape": [320, 320, 3],
            "note": "合成几何色块小图仅用于验证改进链路与权重保存/重载，不作为精度结论",
        },
        "torch_version": env_info["torch_version"],
        "cuda_available": env_info["cuda_available"],
        "gpu_name": env_info["gpu_name"],
        "ultralytics_version": env_info["ultralytics_version"],
        "numpy_version": env_info["numpy_version"],
        "groups": groups,
        "e2_reload_subprocess": e2_reload,
        "yolov5_reference": y5_ref,
        "root_cleanup": cleanup_moved,
        "core_smoke_pass": core_smoke_pass,
    }

    write_outputs(summary, groups, csv_path, summary_path)
    print(f"SMOKE_METRICS_CSV {csv_path.resolve()}", flush=True)
    print(f"SMOKE_SUMMARY_JSON {summary_path.resolve()}", flush=True)
    if core_smoke_pass:
        print("CORE_SMOKE_ALL_PASS", flush=True)
    else:
        print("CORE_SMOKE_FAILED", flush=True)
    return 0 if core_smoke_pass else 1


if __name__ == "__main__":
    sys.exit(main())
