"""Local SQLite history for the desktop application. No images or frames are stored."""
from __future__ import annotations

from contextlib import contextmanager
import csv
import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from src.category_map import CLASS_NAMES_ZH


@dataclass(frozen=True)
class RecordFilter:
    start_date: str | None = None  # ISO YYYY-MM-DD, inclusive
    end_date: str | None = None    # ISO YYYY-MM-DD, inclusive
    cls_id: int | None = None
    source_type: str | None = None


class Records:
    """One task/snapshot per run and one row per detected object.

    Individual video frames are not written automatically; the user saves a
    selected snapshot, so statistics never purport to count unique real objects.
    """

    def __init__(self, database: str | Path):
        self.path = Path(database)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS detection_runs (
                    id INTEGER PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_path TEXT NOT NULL,
                    confidence_threshold REAL NOT NULL,
                    status TEXT NOT NULL,
                    message TEXT NOT NULL,
                    need_review INTEGER NOT NULL,
                    elapsed_ms REAL NOT NULL,
                    frame_index INTEGER,
                    result_count INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS detected_objects (
                    id INTEGER PRIMARY KEY,
                    run_id INTEGER NOT NULL REFERENCES detection_runs(id) ON DELETE CASCADE,
                    cls_id INTEGER NOT NULL CHECK(cls_id BETWEEN 0 AND 3),
                    confidence REAL NOT NULL,
                    x1 REAL NOT NULL,
                    y1 REAL NOT NULL,
                    x2 REAL NOT NULL,
                    y2 REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_runs_created ON detection_runs(created_at);
                CREATE INDEX IF NOT EXISTS idx_runs_source ON detection_runs(source_type);
                CREATE INDEX IF NOT EXISTS idx_objects_run ON detected_objects(run_id);
                CREATE INDEX IF NOT EXISTS idx_objects_cls ON detected_objects(cls_id);
            """)

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def _objects(detections):
        rows = []
        for det in detections or ():
            cls = int(det["cls"])
            conf = float(det["conf"])
            x1, y1, x2, y2 = map(float, det["bbox"])
            if cls not in range(4):
                raise ValueError("Invalid class ID")
            if not all(math.isfinite(v) for v in (conf, x1, y1, x2, y2)):
                raise ValueError("Non-finite detection value")
            if not 0 <= conf <= 1 or x2 < x1 or y2 < y1:
                raise ValueError("Invalid detection confidence/bounding box")
            rows.append((cls, conf, x1, y1, x2, y2))
        return rows

    def save(self, payload: dict[str, Any]) -> int:
        result = payload["result"]
        objects = self._objects(result.get("detections"))
        frame_index = payload.get("frame_index")
        created_at = payload.get("created_at") or datetime.now().astimezone().isoformat(timespec="seconds")
        source_type = str(payload["source_type"])
        if source_type not in {"image", "batch", "video", "camera"}:
            raise ValueError("Unsupported source type for history")
        threshold = float(payload["conf"])
        elapsed = float(payload.get("elapsed_ms", 0))
        if not math.isfinite(elapsed) or elapsed < 0 or not 0 < threshold <= 1:
            raise ValueError("Invalid latency or confidence threshold")
        with self._connect() as conn:
            cur = conn.execute("""
                INSERT INTO detection_runs(
                    created_at,source_type,source_name,model_name,model_path,
                    confidence_threshold,status,message,need_review,elapsed_ms,frame_index,result_count
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                created_at, source_type, str(payload["source_name"]),
                str(payload["model_name"]), str(payload["model_path"]), threshold,
                str(result.get("status", "error")), str(result.get("message", "")),
                int(bool(result.get("need_review", False))), elapsed,
                int(frame_index) if frame_index is not None else None, len(objects),
            ))
            run_id = int(cur.lastrowid)
            conn.executemany("""
                INSERT INTO detected_objects(run_id,cls_id,confidence,x1,y1,x2,y2)
                VALUES(?,?,?,?,?,?,?)
            """, [(run_id, *obj) for obj in objects])
            return run_id

    @staticmethod
    def _where(filters: RecordFilter, *, require_class: bool = True):
        clauses, args = [], []
        if filters.start_date:
            clauses.append("substr(r.created_at,1,10) >= ?")
            args.append(filters.start_date)
        if filters.end_date:
            clauses.append("substr(r.created_at,1,10) <= ?")
            args.append(filters.end_date)
        if filters.source_type:
            clauses.append("r.source_type = ?")
            args.append(filters.source_type)
        if filters.cls_id is not None:
            if filters.cls_id not in range(4):
                raise ValueError("Invalid class filter")
            if require_class:
                clauses.append("EXISTS (SELECT 1 FROM detected_objects f WHERE f.run_id=r.id AND f.cls_id=?)")
                args.append(filters.cls_id)
        return (" WHERE " + " AND ".join(clauses) if clauses else ""), args

    def list_runs(self, filters: RecordFilter = RecordFilter(), limit: int = 1000):
        where, args = self._where(filters)
        limit = max(1, min(int(limit), 10000))
        with self._connect() as conn:
            rows = conn.execute("SELECT r.* FROM detection_runs r" + where +
                                " ORDER BY r.created_at DESC, r.id DESC LIMIT ?", (*args, limit)).fetchall()
        return [dict(row) for row in rows]

    def details(self, run_id: int):
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM detected_objects WHERE run_id=? ORDER BY id", (int(run_id),)).fetchall()
        return [dict(row) for row in rows]

    def statistics(self, filters: RecordFilter = RecordFilter()):
        where, args = self._where(filters)
        obj_where, obj_args = self._where(filters, require_class=False)
        if filters.cls_id is not None:
            obj_where += (" AND " if obj_where else " WHERE ") + "o.cls_id=?"
            obj_args.append(filters.cls_id)
        counts = dict.fromkeys(range(4), 0)
        with self._connect() as conn:
            runs = conn.execute("SELECT count(*) FROM detection_runs r" + where, args).fetchone()[0]
            rows = conn.execute("""
                SELECT o.cls_id, count(*) FROM detected_objects o
                JOIN detection_runs r ON o.run_id=r.id
            """ + obj_where + " GROUP BY o.cls_id", obj_args).fetchall()
            for row in rows:
                counts[int(row[0])] = int(row[1])
        return {"runs": int(runs), "counts": counts, "objects": sum(counts.values())}

    def export_csv(self, path: str | Path, filters: RecordFilter = RecordFilter()):
        where, args = self._where(filters, require_class=False)
        if filters.cls_id is not None:
            where += (" AND " if where else " WHERE ") + "o.cls_id=?"
            args.append(filters.cls_id)
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT r.id,r.created_at,r.source_type,r.source_name,r.model_name,
                    r.confidence_threshold,r.status,r.need_review,r.elapsed_ms,r.frame_index,
                    o.cls_id,o.confidence,o.x1,o.y1,o.x2,o.y2
                FROM detection_runs r LEFT JOIN detected_objects o ON r.id=o.run_id
            """ + where + " ORDER BY r.id DESC,o.id", args).fetchall()
        path = Path(path)
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["记录编号","时间","来源","文件","模型","阈值","状态","需人工核对",
                             "耗时(ms)","帧序号","类别ID","类别","置信度","x1","y1","x2","y2"])
            for row in rows:
                values = list(row)
                if isinstance(values[3], str) and values[3].startswith(("=", "+", "-", "@")):
                    values[3] = "'" + values[3]  # Excel formula injection guard for filenames
                if isinstance(values[4], str) and values[4].startswith(("=", "+", "-", "@")):
                    values[4] = "'" + values[4]
                cid = values[10]
                values.insert(11, CLASS_NAMES_ZH[cid] if cid is not None else "")
                writer.writerow(values)
        return len(rows)
