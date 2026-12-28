"""src.train_prelabel 的纯 CPU 单元测试（不加载真实 YOLO、不训练）。"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from ultralytics.cfg import DEFAULT_CFG_DICT

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import src.train_prelabel as tp  # noqa: E402

EXPECTED = ["recyclable", "hazardous", "kitchen", "other"]
COLUMNS = [
    "image_path",
    "label_file",
    "source_label_origin",
    "review_status",
    "split",
    "sha256",
    "group_id",
    "source",
]


def _make_item(
    cleaned_root: Path,
    stem: str,
    label_lines: str = "0 0.5 0.5 0.2 0.2\n",
    *,
    split: str = "train",
    source_label_origin: str = "public_gt",
    review_status: str = "confirmed",
    source: str = "public4",
    sha256: str | None = None,
    group_id: str | None = None,
) -> dict[str, str]:
    img = cleaned_root / "images" / f"{stem}.jpg"
    lbl = cleaned_root / "labels" / f"{stem}.txt"
    img.parent.mkdir(parents=True, exist_ok=True)
    lbl.parent.mkdir(parents=True, exist_ok=True)
    img.write_bytes(b"\xff\xd8\xff\xd9fake")
    lbl.write_text(label_lines, encoding="utf-8")
    return {
        "image_path": str(img.resolve()),
        "label_file": str(lbl.resolve()),
        "source_label_origin": source_label_origin,
        "review_status": review_status,
        "split": split,
        "sha256": sha256 if sha256 is not None else f"sha-{stem}",
        "group_id": group_id if group_id is not None else f"gid-{stem}",
        "source": source,
    }


def _write_manifest(
    path: Path,
    rows: list[dict[str, str]],
    columns: list[str] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = columns if columns is not None else list(COLUMNS)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=fieldnames,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def cleaned(tmp_path: Path) -> Path:
    root = tmp_path / "cleaned_public4"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir(parents=True)
    return root


@pytest.fixture
def dataset(tmp_path: Path, cleaned: Path) -> SimpleNamespace:
    rows = [
        _make_item(cleaned, "tr0", "# comment\n\n0 0.5 0.5 0.2 0.2\n", split="train"),
        _make_item(cleaned, "tr1", "0 0.5 0.5 0.2 0.2\n2 0.4 0.4 0.1 0.1\n", split="train"),
        _make_item(cleaned, "tr2", split="train"),
        _make_item(cleaned, "v0", split="val"),
        _make_item(cleaned, "v1", split="val"),
        _make_item(cleaned, "te0", "", split="test"),
    ]
    manifest = _write_manifest(tmp_path / "manifest.csv", rows)
    return SimpleNamespace(cleaned=cleaned, manifest=manifest, rows=rows)


class _FakeDetectLayer:
    def __init__(self, nc: int = 4):
        self.nc = nc


class _FakeNet:
    def __init__(self, extra: tuple[object, ...] = (), nc: int = 4):
        self._extra = list(extra) + [_FakeDetectLayer(nc)]

    def modules(self):
        return iter(self._extra)


class CBAMFake:
    pass


def _make_fake_yolo(tmp_path: Path, monkeypatch, behavior=None) -> dict:
    behavior = dict(behavior or {})
    calls = {"train_kwargs": [], "init_paths": [], "best_paths": []}
    expected_names = {
        0: "recyclable",
        1: "hazardous",
        2: "kitchen",
        3: "other",
    }

    class FakeYOLO:
        def __init__(self, weights_path):
            self.weights_path = str(weights_path)
            self.names = None
            self.model = None
            self.trainer = None
            self.ckpt = None
            if Path(weights_path).name == "best.pt":
                calls["best_paths"].append(self.weights_path)
                self.names = behavior.get("best_names", expected_names)
                if "best_model" in behavior:
                    self.model = behavior["best_model"]
                else:
                    extra = [CBAMFake()] if behavior.get("cbam") else []
                    self.model = _FakeNet(extra=extra, nc=behavior.get("net_nc", 4))
                self.ckpt = behavior.get("ckpt", {"epoch": 12})
            else:
                calls["init_paths"].append(self.weights_path)

        def train(self, **kwargs):
            calls["train_kwargs"].append(kwargs)
            save_dir = tmp_path / "fake_runs" / str(len(calls["train_kwargs"]))
            weights_dir = save_dir / "weights"
            weights_dir.mkdir(parents=True, exist_ok=True)
            (weights_dir / "best.pt").write_bytes(b"FAKE_BEST_PT_BYTES")
            self.trainer = SimpleNamespace(save_dir=str(save_dir), best_epoch=12)

    monkeypatch.setattr(tp, "YOLO", FakeYOLO)
    return calls


def _make_init_weights(tmp_path: Path) -> Path:
    path = tmp_path / "weights" / "init.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"FAKE_INIT_WEIGHTS")
    return path


def test_load_and_validate_manifest_valid_groups(dataset):
    groups = tp.load_and_validate_manifest(
        str(dataset.manifest), str(dataset.cleaned)
    )
    assert set(groups) == {"train", "val", "test"}
    assert [r["n_boxes_parsed"] for r in groups["train"]] == [1, 2, 1]
    assert [r["n_boxes_parsed"] for r in groups["val"]] == [1, 1]
    assert [r["n_boxes_parsed"] for r in groups["test"]] == [0]
    for split_rows in groups.values():
        for row in split_rows:
            assert Path(row["image_path"]).is_absolute()
            assert Path(row["label_file"]).is_absolute()
            assert Path(row["image_path"]).is_file()
            assert Path(row["label_file"]).is_file()
    assert Path(groups["train"][0]["image_path"]) == (
        dataset.cleaned / "images" / "tr0.jpg"
    ).resolve()


@pytest.mark.parametrize(
    "label_lines",
    [
        "4 0.5 0.5 0.2 0.2\n",
        "-1 0.5 0.5 0.2 0.2\n",
        "0 0.5 0.5 0.2\n",
        "0 0.5 0.5 0 0.2\n",
        "0 1.5 0.5 0.2 0.2\n",
    ],
)
def test_reject_invalid_label_content(tmp_path, cleaned, label_lines):
    bad = _make_item(cleaned, "bad", label_lines, split="train")
    good = _make_item(cleaned, "ok", split="val")
    manifest = _write_manifest(tmp_path / "manifest.csv", [bad, good])
    with pytest.raises(ValueError):
        tp.load_and_validate_manifest(str(manifest), str(cleaned))


@pytest.mark.parametrize(
    "case",
    [
        "origin_model_pending",
        "origin_huawei_mapped",
        "review_pending",
        "empty_split",
        "source_campus",
        "image_escape",
    ],
)
def test_reject_invalid_row_fields(tmp_path, cleaned, case):
    bad = _make_item(cleaned, "bad", split="train")
    good = _make_item(cleaned, "ok", split="val")
    if case == "origin_model_pending":
        bad["source_label_origin"] = "model_prelabel_pending"
    elif case == "origin_huawei_mapped":
        bad["source_label_origin"] = "huawei_gt_mapped"
    elif case == "review_pending":
        bad["review_status"] = "pending"
    elif case == "empty_split":
        bad["split"] = ""
    elif case == "source_campus":
        bad["source"] = "campus"
    elif case == "image_escape":
        outside = tmp_path / "outside.jpg"
        outside.write_bytes(b"\xff\xd8\xff\xd9fake")
        bad["image_path"] = str(outside.resolve())
    manifest = _write_manifest(tmp_path / "manifest.csv", [bad, good])
    with pytest.raises(ValueError):
        tp.load_and_validate_manifest(str(manifest), str(cleaned))


@pytest.mark.parametrize(
    ("field", "value"),
    [("sha256", "shared-sha"), ("group_id", "shared-gid")],
)
def test_reject_leakage_across_splits(tmp_path, cleaned, field, value):
    tr = _make_item(cleaned, "tr", split="train")
    va = _make_item(cleaned, "va", split="val")
    tr[field] = value
    va[field] = value
    manifest = _write_manifest(tmp_path / "manifest.csv", [tr, va])
    with pytest.raises(ValueError, match="泄漏"):
        tp.load_and_validate_manifest(str(manifest), str(cleaned))


def test_load_rejects_missing_columns(tmp_path, cleaned):
    row = _make_item(cleaned, "tr", split="train")
    cols = [c for c in COLUMNS if c != "sha256"]
    manifest = _write_manifest(tmp_path / "manifest.csv", [row], columns=cols)
    with pytest.raises(ValueError):
        tp.load_and_validate_manifest(str(manifest), str(cleaned))


@pytest.mark.parametrize("present", ["train", "val"])
def test_load_rejects_missing_required_split(tmp_path, cleaned, present):
    row = _make_item(cleaned, "only", split=present)
    manifest = _write_manifest(tmp_path / "manifest.csv", [row])
    with pytest.raises(ValueError, match="缺少"):
        tp.load_and_validate_manifest(str(manifest), str(cleaned))


def test_build_hardlink_dataset_links_and_yaml(tmp_path, dataset):
    out_dir = tmp_path / "prelabel_dataset"
    groups = tp.load_and_validate_manifest(
        str(dataset.manifest), str(dataset.cleaned)
    )
    data_yaml = tp.build_hardlink_dataset(
        groups, str(dataset.cleaned), str(out_dir)
    )
    assert data_yaml == (out_dir / "data.yaml").resolve()
    for split, stem in [("train", "tr0"), ("val", "v0"), ("test", "te0")]:
        img_dst = out_dir / "images" / split / f"{stem}.jpg"
        lbl_dst = out_dir / "labels" / split / f"{stem}.txt"
        assert img_dst.is_file()
        assert lbl_dst.is_file()
        assert os.path.samefile(
            dataset.cleaned / "images" / f"{stem}.jpg", img_dst
        )
        assert os.path.samefile(
            dataset.cleaned / "labels" / f"{stem}.txt", lbl_dst
        )
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert cfg["path"] == str(out_dir.resolve())
    assert cfg["train"] == "images/train"
    assert cfg["val"] == "images/val"
    assert cfg["test"] == "images/test"
    assert cfg["nc"] == 4
    assert cfg["names"] == EXPECTED


def test_build_hardlink_dataset_is_idempotent(tmp_path, dataset):
    out_dir = tmp_path / "prelabel_dataset"
    groups = tp.load_and_validate_manifest(
        str(dataset.manifest), str(dataset.cleaned)
    )
    first = tp.build_hardlink_dataset(groups, str(dataset.cleaned), str(out_dir))
    second = tp.build_hardlink_dataset(groups, str(dataset.cleaned), str(out_dir))
    assert second == first
    for split, stem in [("train", "tr0"), ("val", "v0"), ("test", "te0")]:
        assert (out_dir / "images" / split / f"{stem}.jpg").is_file()
        assert (out_dir / "labels" / split / f"{stem}.txt").is_file()


def test_build_hardlink_dataset_rejects_existing_conflict(tmp_path, dataset):
    out_dir = tmp_path / "prelabel_dataset"
    dst = out_dir / "images" / "train" / "tr0.jpg"
    dst.parent.mkdir(parents=True)
    dst.write_bytes(b"DO_NOT_OVERWRITE")
    groups = tp.load_and_validate_manifest(
        str(dataset.manifest), str(dataset.cleaned)
    )
    with pytest.raises(FileExistsError):
        tp.build_hardlink_dataset(groups, str(dataset.cleaned), str(out_dir))
    assert dst.read_bytes() == b"DO_NOT_OVERWRITE"


def test_build_hardlink_dataset_rejects_bad_out_dir(tmp_path, dataset):
    groups = tp.load_and_validate_manifest(
        str(dataset.manifest), str(dataset.cleaned)
    )
    with pytest.raises(ValueError):
        tp.build_hardlink_dataset(
            groups, str(dataset.cleaned), str(dataset.cleaned)
        )
    nested = dataset.cleaned / "nested_out"
    with pytest.raises(ValueError):
        tp.build_hardlink_dataset(
            groups, str(dataset.cleaned), str(nested)
        )
    assert not nested.exists()


def test_build_hardlink_dataset_requires_train_and_val(tmp_path, cleaned):
    train = _make_item(cleaned, "tr", split="train")
    manifest = _write_manifest(tmp_path / "manifest.csv", [train])
    groups = tp.load_and_validate_manifest(
        str(manifest), str(cleaned), allowed_splits=("train",)
    )
    with pytest.raises(ValueError):
        tp.build_hardlink_dataset(
            groups, str(cleaned), str(tmp_path / "out")
        )


def test_train_prelabel_happy_path(tmp_path, dataset, monkeypatch):
    calls = _make_fake_yolo(tmp_path, monkeypatch)
    init = _make_init_weights(tmp_path)
    target = tmp_path / "weights" / "prelabel.pt"
    out_dir = tmp_path / "prelabel_dataset"
    project = tmp_path / "fake_project"
    result = tp.train_prelabel(
        manifest_path=str(dataset.manifest),
        cleaned_root=str(dataset.cleaned),
        out_dir=str(out_dir),
        init_weights=str(init),
        target_weights=str(target),
        project=str(project),
        name="unit_test_run",
        epochs=25,
        workers=2,
    )
    best_bytes = b"FAKE_BEST_PT_BYTES"
    assert target.read_bytes() == best_bytes
    assert Path(result["target_weights"]) == target.resolve()
    assert result["target_sha256"] == hashlib.sha256(best_bytes).hexdigest()
    assert {"target_weights", "target_sha256", "data_yaml", "splits",
            "train_kwargs", "meta_path"} <= set(result)
    assert len(calls["train_kwargs"]) == 1
    assert calls["init_paths"] == [str(init.resolve())]
    assert len(calls["best_paths"]) == 1
    assert Path(calls["best_paths"][0]).name == "best.pt"
    kw = calls["train_kwargs"][0]
    assert kw["data"] == str((out_dir / "data.yaml").resolve())
    for key in kw:
        assert key == "data" or key in DEFAULT_CFG_DICT, key
    assert "pin_memory" not in kw and "persistent_workers" not in kw
    assert kw["epochs"] == 25
    assert kw["patience"] == 7
    assert kw["batch"] == 16
    assert kw["imgsz"] == 640
    assert kw["workers"] == 2
    assert kw["cache"] is False
    assert kw["amp"] is True
    assert kw["optimizer"] == "AdamW"
    assert kw["lr0"] == 0.001
    assert kw["lrf"] == 0.01
    assert kw["cos_lr"] is True
    assert kw["mosaic"] == 1.0
    assert kw["mixup"] == 0.0
    assert kw["copy_paste"] == 0.0
    assert kw["plots"] is False
    assert kw["save"] is True
    assert kw["exist_ok"] is False
    assert kw["pretrained"] is True
    assert kw["verbose"] is True
    assert kw["project"] == str(project.resolve())
    assert kw["name"] == "unit_test_run"
    meta_path = Path(result["meta_path"])
    assert meta_path == target.with_name("prelabel_train_meta.json")
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    required = {
        "target_weights", "target_sha256", "target_bytes", "best_pt_source",
        "best_sha256", "init_weights", "init_sha256", "names", "nc",
        "architecture_check", "hyperparameters", "splits", "source_manifest",
        "source_manifest_sha256", "cleaned_root", "data_yaml",
        "data_yaml_sha256", "started_at", "finished_at", "duration_seconds",
        "best_epoch", "software", "note",
    }
    assert required <= set(meta)
    assert meta["target_sha256"] == result["target_sha256"]
    assert meta["target_bytes"] == len(best_bytes)
    assert meta["best_epoch"] == 12
    assert meta["names"] == EXPECTED
    assert meta["nc"] == 4
    assert meta["splits"] == {
        "train": {"images": 3, "boxes": 4},
        "val": {"images": 2, "boxes": 2},
        "test": {"images": 1, "boxes": 0},
    }
    assert result["splits"]["train"]["images"] == 3
    assert result["data_yaml"] == str((out_dir / "data.yaml").resolve())


def test_train_prelabel_existing_target_raises_before_train(
    tmp_path, dataset, monkeypatch
):
    calls = _make_fake_yolo(tmp_path, monkeypatch)
    init = _make_init_weights(tmp_path)
    target = tmp_path / "weights" / "prelabel.pt"
    target.write_bytes(b"ORIGINAL_BYTES")
    with pytest.raises(FileExistsError):
        tp.train_prelabel(
            manifest_path=str(dataset.manifest),
            cleaned_root=str(dataset.cleaned),
            out_dir=str(tmp_path / "prelabel_dataset"),
            init_weights=str(init),
            target_weights=str(target),
            project=str(tmp_path / "fake_project"),
        )
    assert calls["train_kwargs"] == []
    assert calls["init_paths"] == []
    assert calls["best_paths"] == []
    assert target.read_bytes() == b"ORIGINAL_BYTES"


def test_train_prelabel_missing_init_weights(tmp_path, dataset, monkeypatch):
    calls = _make_fake_yolo(tmp_path, monkeypatch)
    missing = tmp_path / "weights" / "missing.pt"
    target = tmp_path / "weights" / "prelabel.pt"
    with pytest.raises(FileNotFoundError):
        tp.train_prelabel(
            manifest_path=str(dataset.manifest),
            cleaned_root=str(dataset.cleaned),
            out_dir=str(tmp_path / "prelabel_dataset"),
            init_weights=str(missing),
            target_weights=str(target),
            project=str(tmp_path / "fake_project"),
        )
    assert calls["train_kwargs"] == []
    assert calls["init_paths"] == []
    assert calls["best_paths"] == []
    assert not target.exists()


@pytest.mark.parametrize(
    ("behavior", "match"),
    [
        ({"best_names": ["hazardous", "recyclable", "kitchen", "other"]}, "类别名"),
        ({"cbam": True}, "非原生"),
        ({"net_nc": 3}, "nc"),
    ],
)
def test_train_prelabel_validation_failure_does_not_export(
    tmp_path, dataset, monkeypatch, behavior, match
):
    calls = _make_fake_yolo(tmp_path, monkeypatch, behavior)
    init = _make_init_weights(tmp_path)
    target = tmp_path / "weights" / "prelabel.pt"
    with pytest.raises(ValueError, match=match):
        tp.train_prelabel(
            manifest_path=str(dataset.manifest),
            cleaned_root=str(dataset.cleaned),
            out_dir=str(tmp_path / "prelabel_dataset"),
            init_weights=str(init),
            target_weights=str(target),
            project=str(tmp_path / "fake_project"),
        )
    assert len(calls["train_kwargs"]) == 1
    assert not target.exists()
    assert not target.with_name("prelabel_train_meta.json").exists()


def test_check_model_architecture_allows_none():
    assert tp._check_model_architecture(None) is None


def test_names_as_list_accepts_dict_and_list():
    assert tp._names_as_list(
        {0: "recyclable", 1: "hazardous", 2: "kitchen", 3: "other"}
    ) == EXPECTED
    assert tp._names_as_list(EXPECTED) == EXPECTED


def test_resolve_path_relative_and_absolute(tmp_path):
    assert tp._resolve_path("foo/bar.pt") == (
        tp.REPO_ROOT / "foo/bar.pt"
    ).resolve()
    absolute = (tmp_path / "abs.pt").resolve()
    assert tp._resolve_path(str(absolute)) == absolute
    assert tp._resolve_path("nested/rel.pt", tmp_path) == (
        tmp_path / "nested/rel.pt"
    ).resolve()


def test_cli_prepare_prints_ok_json(tmp_path, dataset, capsys):
    out_dir = tmp_path / "cli_out"
    rc = tp.main(
        [
            "prepare",
            "--manifest",
            str(dataset.manifest),
            "--cleaned-root",
            str(dataset.cleaned),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert Path(payload["data_yaml"]).is_file()
    assert payload["splits"]["train"]["images"] == 3
