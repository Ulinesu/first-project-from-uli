"""Only temporary synthetic manifests and labels are used by these CLI tests."""

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools.campus_pipeline.progress import main


REPO_ROOT = Path(__file__).resolve().parents[1]


def _manifest(root, batch, rows):
    directory = root / batch
    directory.mkdir(parents=True)
    with (directory / "campus_confirmed.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sha256", "label_file", "image_file"])
        for digest, label in rows:
            writer.writerow([digest, label, "PRIVATE_IMAGE.jpg"])


def _snapshot(root):
    """Record tree membership, data and mtimes (a read may update atime)."""
    return {
        p.relative_to(root): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
        for p in (root, *root.rglob("*"))
    }


def test_empty_default_root_in_temp_workdir(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "datasets" / "manifests" / "campus_batches").mkdir(parents=True)
    before = _snapshot(tmp_path)

    assert main([]) == 0
    out, err = capsys.readouterr()
    assert not err
    for line in (
        "确认记录：0 行", "唯一图片：0 张（目标 800-1500 张，距最低目标还差 800 张）",
        "批次：0（目标 15-20）", "拍摄日期：0（目标 8-10）", "拍摄地点：0（目标 6-8）",
        "可回收物：0", "有害垃圾：0", "厨余垃圾：0", "其他垃圾：0", "缺失标签：0 条记录",
    ):
        assert line in out
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("existing_file", [False, True], ids=["missing", "not-a-directory"])
def test_invalid_root_is_not_created_or_echoed(tmp_path, capsys, existing_file):
    root = tmp_path / "PRIVATE_ROOT"
    if existing_file:
        root.write_bytes(b"original")
    before = _snapshot(tmp_path)

    assert main(["--manifests-root", str(root)]) != 0
    out, err = capsys.readouterr()
    assert not out and "清单根目录不存在或不是目录" in err
    assert "PRIVATE_ROOT" not in err and str(tmp_path) not in err
    assert _snapshot(tmp_path) == before


def test_module_cli_cross_batch_duplicates_missing_label_privacy_and_readonly(tmp_path):
    root = tmp_path / "PRIVATE_MANIFESTS"
    labels = tmp_path / "PRIVATE_SNAPSHOT.txt"
    labels.write_text(
        "".join(f"{cls} 0.5 0.5 0.2 0.2\n" * (cls + 1) for cls in range(4)),
        encoding="utf-8",
    )
    duplicate, other = "a" * 64, "b" * 64
    _manifest(root, "20420107_PRIVATEA_B1", [(duplicate, labels)])
    _manifest(root, "20420312_PRIVATEB_B2", [
        (duplicate.upper(), labels), (other, tmp_path / "PRIVATE_MISSING.txt"),
    ])
    before = _snapshot(tmp_path)
    proc = subprocess.run(
        [sys.executable, "-B", "-S", "tools/venv_py_boot.py", "-m",
         "tools.campus_pipeline.progress", "--manifests-root", str(root)],
        cwd=REPO_ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        capture_output=True, encoding="utf-8", timeout=30,
    )

    assert proc.returncode == 0, proc.stderr
    assert not proc.stderr
    for line in (
        "确认记录：3 行", "唯一图片：2 张（目标 800-1500 张，距最低目标还差 798 张）",
        "批次：2（目标 15-20）", "拍摄日期：2（目标 8-10）", "拍摄地点：2（目标 6-8）",
        "按确认记录统计，重复图片不去重", "可回收物：2", "有害垃圾：4",
        "厨余垃圾：6", "其他垃圾：8", "缺失标签：1 条记录",
    ):
        assert line in proc.stdout
    for private in ("PRIVATE", "20420107", "20420312", duplicate, other, str(tmp_path)):
        assert private not in proc.stdout
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("unique", [800, 801])
def test_remaining_is_zero_at_or_above_minimum(tmp_path, capsys, unique):
    _manifest(tmp_path, "20420101_PRIVATE_B1", ((f"{i:064x}", "") for i in range(unique)))
    assert main(["--manifests-root", str(tmp_path)]) == 0
    out, err = capsys.readouterr()
    assert not err
    assert f"唯一图片：{unique} 张（目标 800-1500 张，距最低目标还差 0 张）" in out


def test_invalid_utf8_never_echoes_private_path_or_row(tmp_path, capsys):
    batch = tmp_path / "20420101_PRIVATE_BATCH"
    batch.mkdir()
    (batch / "campus_confirmed.csv").write_bytes(b"sha256\r\nPRIVATE_\xff\r\n")
    before = _snapshot(tmp_path)

    assert main(["--manifests-root", str(tmp_path)]) != 0
    out, err = capsys.readouterr()
    assert not out and "无法读取" in err
    assert "PRIVATE" not in err and str(tmp_path) not in err
    assert _snapshot(tmp_path) == before
