"""方案 A 校园批次闭环脚本的 pytest 单元测试。

仅测试 ``tools/campus_pipeline/`` 下的脚本，使用临时目录作为
``sandbox_root``，不触碰真实 ``datasets/``、不访问网络。
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "tools" / "campus_pipeline"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import campus_common as cc  # noqa: E402
from confirm_batch import build_progress_board, confirm_batch  # noqa: E402,F401
from import_photos import import_batch  # noqa: E402
from prepare_prelabel import prepare_batch  # noqa: E402
from start_labelimg import build_labelimg_window  # noqa: E402


@pytest.fixture
def work_dir(tmp_path):
    """提供临时目录并在结束时尽力清理（兼容沙箱禁删）。"""
    yield tmp_path
    try:
        shutil.rmtree(tmp_path, ignore_errors=True)
    except Exception:
        pass


def _make_pattern_jpeg(path, seed=0, size=(320, 240)):
    """生成内容可区分的合成 JPEG（随机彩色矩形块）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = size
    rng = np.random.default_rng(seed)
    base = np.array(
        [
            (seed * 37 + 10) % 256,
            (seed * 73 + 40) % 256,
            (seed * 113 + 90) % 256,
        ],
        dtype=np.uint8,
    )
    arr = np.empty((height, width, 3), dtype=np.uint8)
    arr[:, :] = base
    for _ in range(12):
        x0 = int(rng.integers(0, width))
        y0 = int(rng.integers(0, height))
        x1 = int(rng.integers(x0 + 1, width + 1))
        y1 = int(rng.integers(y0 + 1, height + 1))
        color = [int(v) for v in rng.integers(0, 256, size=3)]
        arr[y0:y1, x0:x1] = color
    # 固定角落色块，确保不同 seed 至少有一处稳定不同的颜色。
    arr[0:10, 0:10] = base
    img = Image.fromarray(arr, mode="RGB")
    img.save(path, format="JPEG", quality=95)
    return path


def test_batch_name_and_weight_lock(work_dir):
    """批次名校验：合法名原样返回、非法名抛 ValueError；权重 SHA-256 锁定拒绝替换。"""
    for good in (
        "20261229_一食堂_午餐桌面",
        "20270112_一食堂_午餐桌面_补拍2",
    ):
        assert cc.validate_batch_name(good) == good

    for bad in (
        "bad_name",
        "20261340_一食堂_午餐桌面",
        "../20261229_一食堂_午餐",
        "20261229__午餐",
    ):
        with pytest.raises(ValueError):
            cc.validate_batch_name(bad)

    assert cc.assert_weights_locked() == cc.PRELABEL_SHA256

    fake_pt = work_dir / "fake_weights.pt"
    fake_pt.write_bytes(b"definitely not the locked prelabel weights")
    with pytest.raises(ValueError):
        cc.assert_weights_locked(fake_pt)


def test_import_exif6_transpose_bytecopy_and_idempotency(work_dir):
    """递归导入、EXIF=6 物理转正、普通图零重编码字节复制、幂等去重与同名不覆盖。"""
    batch = "20261229_一食堂_午餐桌面"
    sb = work_dir / "sb"
    src_dir = work_dir / "src"

    # 图 A：800x600，上半红下半蓝，EXIF orientation=6（顺时针转 90° 后显示为 600x800）。
    rot6_path = src_dir / "DCIM" / "Camera" / "rot6.jpg"
    rot6_path.parent.mkdir(parents=True, exist_ok=True)
    arr_a = np.zeros((600, 800, 3), dtype=np.uint8)
    arr_a[:300, :, :] = (255, 0, 0)
    arr_a[300:, :, :] = (0, 0, 255)
    img_a = Image.fromarray(arr_a, mode="RGB")
    exif = Image.Exif()
    exif[274] = 6
    img_a.save(rot6_path, format="JPEG", exif=exif, quality=95)

    # 图 B：无 EXIF 方向的普通 JPEG，记录原始字节哈希。
    plain_path = src_dir / "plain.jpg"
    _make_pattern_jpeg(plain_path, seed=101)
    plain_sha = cc.sha256_file(plain_path)

    (src_dir / "notes.txt").write_text("not an image", encoding="utf-8")

    res1 = import_batch(batch, src_dir=src_dir, sandbox_root=sb)
    out_dir = Path(res1["out_dir"])

    assert res1["found_images"] == 2
    assert res1["written"] == 2
    assert res1["rotated_count"] == 1
    assert res1["non_image_files_ignored"] == 1
    assert res1["output_count"] == 2

    direct_imgs = [
        p
        for p in out_dir.iterdir()
        if p.is_file() and p.suffix.lower() in cc.IMAGE_EXTS
    ]
    assert len(direct_imgs) == 2
    assert [p for p in out_dir.iterdir() if p.is_dir()] == []

    a_names = [n for n in res1["new_filenames"] if Path(n).stem.startswith("rot6")]
    assert len(a_names) == 1
    a_out = out_dir / a_names[0]
    b_out = out_dir / "plain.jpg"
    assert a_out.is_file() and b_out.is_file()

    # 验证 A 物理转正：cv2 读出尺寸为 (800, 600)；EXIF 方向标签已清除为 1。
    cv_img = cv2.imdecode(np.fromfile(str(a_out), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert cv_img is not None
    assert cv_img.shape[:2] == (800, 600)
    with Image.open(a_out) as out_img:
        assert out_img.getexif().get(274, 1) == 1

    # 原顶部红色顺时针旋转 90° 后应出现在右半边；原底部蓝色应在左半边。
    half = cv_img.shape[1] // 2
    left = cv_img[:, :half, :]
    right = cv_img[:, half:, :]
    assert float(right[:, :, 2].mean()) > float(left[:, :, 2].mean()) + 50.0
    assert float(left[:, :, 0].mean()) > float(right[:, :, 0].mean()) + 50.0

    with Image.open(rot6_path) as src_img:
        assert src_img.getexif().get(274) == 6
        assert ImageOps.exif_transpose(src_img).size == (600, 800)

    # 验证 B 零重编码字节复制。
    assert cc.sha256_file(b_out) == plain_sha

    # 幂等重跑：不产生哈希后缀副本。
    res2 = import_batch(batch, src_dir=src_dir, sandbox_root=sb)
    assert res2["written"] == 0
    assert res2["skipped_duplicate_content"] == 2
    assert res2["output_count"] == 2
    assert res2["new_filenames"] == []

    # 同名异内容：不覆盖原图，新增带哈希后缀的文件。
    src_dir2 = work_dir / "src2"
    plain2 = _make_pattern_jpeg(src_dir2 / "plain.jpg", seed=202)
    res3 = import_batch(batch, src_dir=src_dir2, sandbox_root=sb)
    assert res3["written"] == 1
    assert res3["output_count"] == 3
    assert (out_dir / "plain.jpg").is_file()
    assert cc.sha256_file(out_dir / "plain.jpg") == plain_sha
    new_names = res3["new_filenames"]
    assert len(new_names) == 1
    assert new_names[0] != "plain.jpg"
    new_out = out_dir / new_names[0]
    assert new_out.is_file()
    assert cc.sha256_file(new_out) == cc.sha256_file(plain2)
    assert cc.sha256_file(new_out) != plain_sha

    # 禁止从 campus_raw 自身导入。
    with pytest.raises(ValueError):
        import_batch(batch, src_dir=out_dir, sandbox_root=sb)


def test_import_corrupt_strict_zero_write_and_skip(work_dir):
    """严格模式遇到损坏图片整体抛错且零写入；skip_corrupt=True 仅跳过坏图导入合法图。"""
    batch = "20261231_操场_夜景"
    sb = work_dir / "sb"
    src_dir = work_dir / "src_corrupt"

    _make_pattern_jpeg(src_dir / "ok.jpg", seed=303)
    (src_dir / "broken.jpg").write_bytes(b"this is not an image")

    with pytest.raises(ValueError):
        import_batch(batch, src_dir=src_dir, sandbox_root=sb)

    raw_batch = sb / "datasets" / "campus_raw" / batch
    manifest_batch = sb / "datasets" / "manifests" / "campus_batches" / batch
    assert not raw_batch.exists()
    assert not manifest_batch.exists()

    res = import_batch(batch, src_dir=src_dir, sandbox_root=sb, skip_corrupt=True)
    assert res["skipped_corrupt"] == 1
    assert res["written"] == 1
    assert res["output_count"] == 1
    assert res["found_images"] == 2

    out_dir = Path(res["out_dir"])
    out_files = [p for p in out_dir.iterdir() if p.is_file()]
    assert len(out_files) == 1
    assert out_files[0].suffix.lower() in cc.IMAGE_EXTS


def test_prepare_confirm_closed_loop_sticky_exclusion_and_gates(work_dir, monkeypatch):
    """预标注幂等、人工修改零覆盖、xml 门禁、缺失标签零写入、粘性排除与解除后放行。"""
    batch = "20261230_图书馆_午后桌面"
    sb = work_dir / "sb"
    src_dir = work_dir / "batch_src"
    for idx in range(4):
        _make_pattern_jpeg(src_dir / f"img_{idx + 1}.jpg", seed=400 + idx)

    imp = import_batch(batch, src_dir=src_dir, sandbox_root=sb)
    assert imp["written"] == 4
    assert imp["output_count"] == 4

    calls = []

    def fake_predictor(*args, **kwargs):
        calls.append((args, kwargs))
        copied = None
        if len(args) >= 2:
            copied = args[1]
        else:
            for key in ("copied_paths", "image_paths", "paths", "images"):
                if key in kwargs:
                    copied = kwargs[key]
                    break
        if copied is None:
            return []
        return [[(0, 0.5, 0.5, 0.4, 0.4)] for _ in copied]

    res_p = prepare_batch(
        batch,
        sandbox_root=sb,
        device="cpu",
        launch_gui=False,
        predictor=fake_predictor,
        verify_weight=False,
    )
    assert len(calls) >= 1
    assert res_p["reused_draft"] is False
    assert res_p["images_total"] == 4
    assert res_p["review_labels_copied"] == 4
    assert res_p["pre_gate_stats"]["eligible"] == 0
    assert res_p["pre_gate_stats"]["rejected_not_confirmed"] == 4
    assert res_p["gui_launched"] is False

    prelabel_dir = Path(res_p["prelabel_dir"])
    review_dir = Path(res_p["review_dir"])
    labels_dir = review_dir / "labels"

    manifest_rows = cc.read_manifest_rows(prelabel_dir / "review_manifest.csv")
    assert len(manifest_rows) == 4
    assert all(row.get("group_id") == f"campus/{batch}" for row in manifest_rows)

    stems = sorted(Path(row["image_path"]).stem for row in manifest_rows)
    assert len(stems) == 4 and len(set(stems)) == 4
    s0, s1, s2, s3 = stems

    # 记录 s3 预填草稿内容，稍后用于粘性排除场景写回。
    s3_draft = (labels_dir / f"{s3}.txt").read_text(encoding="utf-8")

    # 模拟人工修框：s0 改类别 1；s1 空文件确认无目标；s2/s3 保持草稿。
    (labels_dir / f"{s0}.txt").write_text(
        "1 0.500000 0.500000 0.200000 0.200000\n", encoding="utf-8"
    )
    (labels_dir / f"{s1}.txt").write_text("", encoding="utf-8")

    # 修框目录落入 .xml 时 launch_gui=True 必须拒绝弹窗。
    bad_xml = labels_dir / "bad.xml"
    bad_xml.write_text("<annotation></annotation>", encoding="utf-8")
    with pytest.raises(ValueError):
        prepare_batch(
            batch,
            sandbox_root=sb,
            device="cpu",
            launch_gui=True,
            predictor=fake_predictor,
            verify_weight=False,
        )
    try:
        bad_xml.unlink()
    except OSError:
        pass

    # 幂等保护：第二次 prepare 复用草稿，不调用 predictor，也不覆盖人工修改。
    def bomb_predictor(*args, **kwargs):
        raise AssertionError("reused draft must not call predictor")

    res_again = prepare_batch(
        batch,
        sandbox_root=sb,
        device="cpu",
        launch_gui=False,
        predictor=bomb_predictor,
        verify_weight=False,
    )
    assert res_again["reused_draft"] is True
    assert res_again["review_labels_copied"] == 0
    assert res_again["review_labels_kept"] == 4
    assert (labels_dir / f"{s0}.txt").read_text(
        encoding="utf-8"
    ) == "1 0.500000 0.500000 0.200000 0.200000\n"
    assert (labels_dir / f"{s1}.txt").read_text(encoding="utf-8") == ""

    # 前置缺失标签零写入保护：删掉 s3 标签后 confirm 必须报错且不产出清单/状态。
    s3_txt = labels_dir / f"{s3}.txt"
    try:
        s3_txt.unlink()
    except OSError:
        pass
    removed_on_disk = not s3_txt.exists()

    out_dir = sb / "datasets" / "manifests" / "campus_batches" / batch
    out_csv = out_dir / "campus_confirmed.csv"
    state_json = out_dir / "state.json"

    if removed_on_disk:
        with pytest.raises(ValueError):
            confirm_batch(batch, sandbox_root=sb)
    else:
        original_is_file = Path.is_file

        def _fake_is_file(self):
            if self == s3_txt:
                return False
            return original_is_file(self)

        with monkeypatch.context() as m:
            m.setattr(Path, "is_file", _fake_is_file)
            with pytest.raises(ValueError):
                confirm_batch(batch, sandbox_root=sb)

    assert not out_csv.exists()
    assert not state_json.exists()

    # 首次显式排除 s3 并确认：仅确认 3 行。
    r1 = confirm_batch(batch, exclude_stems=[s3], sandbox_root=sb)
    assert r1["confirmed_rows"] == 3
    assert r1["skipped_from_source_count"] == 1
    assert s3 in r1["excluded_total_stems"]

    rows1 = cc.read_manifest_rows(out_csv)
    assert len(rows1) == 3
    assert {Path(row["image_path"]).stem for row in rows1} == {s0, s1, s2}
    for row in rows1:
        assert row["review_status"] == "confirmed"
        assert row["confirmed_by"] == "杨佳文"
        assert row["source_label_origin"] == "model_prelabel_human_reviewed"
    by_stem1 = {Path(row["image_path"]).stem: row for row in rows1}

    assert by_stem1[s0]["verified_empty"] == "0"
    s0_snapshot = Path(by_stem1[s0]["label_file"])
    assert s0_snapshot.is_file()
    s0_lines = [
        line.strip()
        for line in s0_snapshot.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert s0_lines
    assert s0_lines[0].split()[0] == "1"

    assert by_stem1[s1]["verified_empty"] == "1"
    assert by_stem1[s1]["n_boxes"] == "0"
    s1_snapshot = Path(by_stem1[s1]["label_file"])
    assert s1_snapshot.is_file()
    assert [
        line.strip()
        for line in s1_snapshot.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ] == []

    gate = r1["gate_stats"]
    assert gate["eligible"] == gate["total"] == 3
    assert all(
        value == 0
        for key, value in gate.items()
        if str(key).startswith("rejected_")
    )

    # 粘性排除：s3 草稿仍在目录里，但不传 exclude_stems 再次 confirm 仍不得确认 s3。
    (labels_dir / f"{s3}.txt").write_text(s3_draft, encoding="utf-8")
    r2 = confirm_batch(batch, sandbox_root=sb)
    assert r2["confirmed_rows"] == 3
    rows2 = cc.read_manifest_rows(out_csv)
    assert len(rows2) == 3
    assert {Path(row["image_path"]).stem for row in rows2} == {s0, s1, s2}
    assert s3 in r2["excluded_total_stems"]

    # 人工补审 s3 后显式解除排除，才允许放行为 4 行。
    (labels_dir / f"{s3}.txt").write_text(
        "2 0.5 0.5 0.3 0.3\n", encoding="utf-8"
    )
    r3 = confirm_batch(batch, unexclude_stems=[s3], sandbox_root=sb)
    assert r3["confirmed_rows"] == 4
    assert s3 not in r3["excluded_total_stems"]

    rows3 = cc.read_manifest_rows(out_csv)
    assert len(rows3) == 4
    assert {Path(row["image_path"]).stem for row in rows3} == {s0, s1, s2, s3}
    assert all(row["review_status"] == "confirmed" for row in rows3)
    by_stem3 = {Path(row["image_path"]).stem: row for row in rows3}
    s3_snapshot = Path(by_stem3[s3]["label_file"])
    s3_lines = [
        line.strip()
        for line in s3_snapshot.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert s3_lines
    assert s3_lines[0].split()[0] == "2"

    progress = r3["progress"]
    assert progress["batch_count"] == 1
    assert progress["batches"] == [batch]
    assert progress["distinct_dates_count"] == 1
    assert progress["distinct_locations_count"] == 1
    assert set(progress["boxes_by_class"].keys()) == set(cc.CLASSES)

    snapshot_box_total = 0
    for row in rows3:
        snapshot_path = Path(row["label_file"])
        snapshot_box_total += sum(
            1
            for line in snapshot_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    assert sum(progress["boxes_by_class"].values()) == snapshot_box_total
    assert progress["remaining_to_min_images"] == max(
        0, progress["targets"]["target_min_images"] - progress["unique_image_count"]
    )

    # 未知排除 stem 必须抛错，且既有确认清单字节不变。
    before_bytes = out_csv.read_bytes()
    with pytest.raises(ValueError):
        confirm_batch(
            batch,
            exclude_stems=["IMG_DOES_NOT_EXIST_999"],
            sandbox_root=sb,
        )
    assert out_csv.read_bytes() == before_bytes


def test_labelimg_offscreen_yolo_format_classes_and_guard(work_dir):
    """离屏 LabelImg：强制 YOLO、草稿标签类别映射、kitchen 下标固定为 2、第 5 类保存守卫。"""
    img_dir = work_dir / "img"
    review_dir = work_dir / "review"
    save_dir = review_dir / "labels"

    img1 = _make_pattern_jpeg(img_dir / "a.jpg", seed=501, size=(400, 300))
    img2 = _make_pattern_jpeg(img_dir / "b.jpg", seed=502, size=(400, 300))
    cc.write_classes_txt(review_dir)

    # 第一张预填类别 3 = other 草稿；第二张为空文件（背景图）。
    (save_dir / f"{img1.stem}.txt").write_text(
        "3 0.500000 0.500000 0.400000 0.400000\n", encoding="utf-8"
    )
    (save_dir / f"{img2.stem}.txt").write_text("", encoding="utf-8")

    app = None
    win = None
    try:
        app, win = build_labelimg_window(
            str(img_dir),
            str(save_dir),
            predefined_path=str(SCRIPTS_DIR / "predefined_classes.txt"),
            offscreen=True,
        )

        # 推进队列，排空 MainWindow 初始化时 QTimer 触发的 import_dir_images。
        for _ in range(5):
            app.processEvents()

        assert len(win.m_img_list) == 2
        assert win.file_path

        from libs.labelFile import LabelFile, LabelFileFormat
        from libs.shape import Shape
        from PyQt5.QtCore import QPointF

        assert win.label_file_format == LabelFileFormat.YOLO
        assert LabelFile.suffix == ".txt"
        assert win.actions.save_format.text() == "YOLO"
        assert win.auto_saving.isChecked() is True

        # 加载第一张图：Save Dir 中的预填草稿应被读入，类别名按 classes.txt 映射为 other。
        assert win.load_file(str(img1))
        app.processEvents()
        assert len(win.canvas.shapes) >= 1
        assert win.canvas.shapes[0].label == "other"

        # 切到第二张空草稿图。
        win.set_clean()
        assert win.load_file(str(img2))
        app.processEvents()
        assert len(win.canvas.shapes) == 0

        # 构造 kitchen 矩形 Shape（直接设置点集，避免 offscreen 缩放吸附干扰）。
        shape = Shape(label="kitchen")
        for x, y in (
            (100.0, 75.0),
            (300.0, 75.0),
            (300.0, 225.0),
            (100.0, 225.0),
        ):
            shape.add_point(QPointF(x, y))
        shape.difficult = False
        shape.close()
        win.add_label(shape)
        win.canvas.load_shapes([shape])
        win.set_dirty()

        target_txt = save_dir / f"{img2.stem}.txt"
        assert win.save_labels(str(target_txt)) is True

        assert target_txt.is_file()
        assert list(save_dir.glob("*.xml")) == []
        assert list(review_dir.glob("*.xml")) == []
        saved_lines = [
            line.strip()
            for line in target_txt.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert saved_lines
        # kitchen 的固定下标是 2，绝不能被写成 0。
        assert saved_lines[0].startswith("2 ")

        classes_lines = [
            line.strip()
            for line in (save_dir / "classes.txt")
            .read_text(encoding="utf-8-sig")
            .splitlines()
            if line.strip()
        ]
        assert classes_lines == cc.CLASSES
        cc.check_classes_txt(review_dir)

        # 第 5 类污染守卫：label_hist 异常时 save_labels 返回 False 且不改写文件。
        before_txt = target_txt.read_bytes()
        win.label_hist.append("unexpected_fifth")
        assert win.save_labels(str(target_txt)) is False
        assert target_txt.read_bytes() == before_txt
        classes_lines_after = [
            line.strip()
            for line in (save_dir / "classes.txt")
            .read_text(encoding="utf-8-sig")
            .splitlines()
            if line.strip()
        ]
        assert classes_lines_after == cc.CLASSES

        win.label_hist[:] = list(cc.CLASSES)
        assert win.save_labels(str(target_txt)) is True
    finally:
        if win is not None:
            try:
                win.set_clean()
                win.close()
            except Exception:
                pass
        if app is not None:
            try:
                app.processEvents()
            except Exception:
                pass
def test_labelimg_launch_command_uses_venv_boot(work_dir, monkeypatch):
    """启动器走基础 Python + venv_py_boot.py，清理环境变量，缺失解释器抛错。"""
    import types

    import start_labelimg as sl_mod

    img_dir = work_dir / "img"
    save_dir = work_dir / "save"
    img_dir.mkdir()
    save_dir.mkdir()

    calls = []

    def fake_popen(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return types.SimpleNamespace(pid=424242)

    monkeypatch.setattr(sl_mod.subprocess, "Popen", fake_popen)

    info = sl_mod.launch_labelimg(
        str(img_dir),
        str(save_dir),
        predefined_path=str(SCRIPTS_DIR / "predefined_classes.txt"),
    )

    assert info["pid"] == 424242
    assert Path(info["python_exe"]) == Path(sys._base_executable)

    cmd = info["launch_command"]
    assert calls[0][0] == cmd
    assert "-S" in cmd
    assert str(REPO_ROOT / "tools" / "venv_py_boot.py") in cmd
    assert any("start_labelimg.py" in str(part) for part in cmd)
    assert "--predefined" in cmd

    env = calls[0][1]["env"]
    assert "QT_QPA_PLATFORM" not in env
    assert "PYTHONPATH" not in env
    assert len(calls) == 1

    with pytest.raises(FileNotFoundError):
        sl_mod.launch_labelimg(
            str(img_dir),
            str(save_dir),
            python_exe=r"F:\no_such_dir\python.exe",
        )
    assert len(calls) == 1


def test_labelimg_close_settings_atomic_and_safe(work_dir, monkeypatch):
    """关闭保存：过滤 Qt 对象、保留 YOLO 枚举、损坏 pkl 可被原子覆盖且不崩溃。"""
    import pickle

    import start_labelimg as sl_mod

    real_expanduser = os.path.expanduser
    monkeypatch.setattr(
        os.path,
        "expanduser",
        lambda p: str(work_dir) if p == "~" else real_expanduser(p),
    )

    pkl_path = work_dir / ".labelImgSettings.pkl"
    pkl_path.write_bytes(b"")

    img_dir = work_dir / "img"
    review_dir = work_dir / "review"
    save_dir = review_dir / "labels"
    img1 = _make_pattern_jpeg(img_dir / "close.jpg", seed=601, size=(320, 240))
    cc.write_classes_txt(review_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / f"{img1.stem}.txt").write_text(
        "1 0.500000 0.500000 0.300000 0.300000\n", encoding="utf-8"
    )

    app = None
    win = None
    try:
        app, win = build_labelimg_window(
            str(img_dir),
            str(save_dir),
            predefined_path=str(SCRIPTS_DIR / "predefined_classes.txt"),
            offscreen=True,
        )
        win.settings.path = str(pkl_path)

        from libs.labelFile import LabelFileFormat
        from PyQt5.QtCore import QByteArray, QPoint, QSize
        from PyQt5.QtGui import QCloseEvent, QColor

        assert win.settings.data.get("labelFileFormat") == LabelFileFormat.YOLO

        win.settings.data["winState"] = QByteArray(b"\x00\x01")
        win.settings.data["winSize"] = QSize(800, 600)
        win.settings.data["winPos"] = QPoint(1, 2)
        win.settings.data["lineColor"] = QColor(255, 0, 0)

        assert win.settings.save() is True

        persisted = pickle.loads(pkl_path.read_bytes())
        assert "labelFileFormat" in persisted
        assert persisted["labelFileFormat"] == LabelFileFormat.YOLO
        assert persisted["autosave"] is True
        for key in ("winState", "winSize", "winPos", "lineColor"):
            assert key not in persisted

        win.closeEvent(QCloseEvent())
        persisted2 = pickle.loads(pkl_path.read_bytes())
        assert persisted2
        assert persisted2["labelFileFormat"] == LabelFileFormat.YOLO
    finally:
        if win is not None:
            try:
                win.set_clean()
                win.close()
            except Exception:
                pass
        if app is not None:
            try:
                app.processEvents()
            except Exception:
                pass


def test_labelimg_canvas_paint_does_not_crash_while_drawing(work_dir):
    """离屏回归：按 W 拖拽画新框时 Canvas.paintEvent 不得因 float 坐标崩溃。"""
    img_dir = work_dir / "img"
    review_dir = work_dir / "review"
    save_dir = review_dir / "labels"

    _make_pattern_jpeg(img_dir / "draw.jpg", seed=701, size=(400, 300))
    cc.write_classes_txt(review_dir)

    app = None
    win = None
    try:
        app, win = build_labelimg_window(
            str(img_dir),
            str(save_dir),
            predefined_path=str(SCRIPTS_DIR / "predefined_classes.txt"),
            offscreen=True,
        )

        # 推进队列，排空 MainWindow 初始化时 QTimer 触发的 import_dir_images。
        for _ in range(5):
            app.processEvents()
        assert win.file_path

        win.resize(1200, 900)
        win.show()
        app.processEvents()

        from PyQt5.QtCore import QPoint, Qt
        from PyQt5.QtTest import QTest
        from libs.canvas import Canvas

        assert Canvas._campus_paint_guard is True
        assert Canvas.paintEvent is not None
        assert getattr(Canvas.paintEvent, "__name__", "") == "_safe_paint_event"

        canvas = win.canvas
        assert not canvas.pixmap.isNull()
        canvas.set_editing(False)
        app.processEvents()

        QTest.mousePress(
            canvas, Qt.LeftButton, Qt.NoModifier, QPoint(200, 200)
        )
        app.processEvents()
        assert canvas.current is not None

        QTest.mouseMove(canvas, QPoint(400, 400))
        app.processEvents()
        canvas.repaint()
        app.processEvents()
        assert len(canvas.line) == 2
        # 不触发 mouseRelease：release 会 newShape 弹标签输入框。
    finally:
        if win is not None:
            try:
                win.set_clean()
                win.close()
            except Exception:
                pass
        if app is not None:
            try:
                app.processEvents()
            except Exception:
                pass


@pytest.mark.parametrize(
    "batch_digests, rows, unique, gap",
    [
        ([["a" * 64, "b" * 64], ["  " + "A" * 64 + " "]], 3, 2, 798),
        ([["a" * 64, "A" * 64, "", "  ", None]], 5, 1, 799),
        ([[f"{i:064x}" for i in range(800)]], 800, 800, 0),
        ([[f"{i:064x}" for i in range(801)]], 801, 801, 0),
    ],
    ids=["cross-batch", "within-batch-and-missing", "at-target", "above-target"],
)
def test_progress_counts_unique_confirmed_images(tmp_path, batch_digests, rows, unique, gap):
    for i, digests in enumerate(batch_digests):
        manifest = tmp_path / str(i) / "campus_confirmed.csv"
        cc.write_manifest_rows(manifest, [{"sha256": digest} for digest in digests])
    board = build_progress_board(tmp_path)
    assert board["confirmed_rows_total"] == rows
    assert board["unique_image_count"] == unique
    assert board["remaining_to_min_images"] == gap
