"""校园批次图片入库转正模块。

将暂存目录中的照片严格校验后幂等导入到 ``campus_raw/<batch>``：
- 非 HEIC 且 EXIF 方向为 1 的图片按原始字节复制，零重编码；
- 需要物理转正或 HEIC 转码的图片重新编码为 JPEG（PNG 保持无损 PNG）；
- 先完整 staging 校验，严格模式下发现损坏文件绝不向 campus_raw 写入任何文件；
- 按文件内容 SHA-256 去重，重复内容不产生改名副本。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import campus_common as cc

__all__ = ["import_batch", "main"]

_ILLEGAL_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')


def _sanitize_stem(stem: str, idx: int) -> str:
    cleaned = _ILLEGAL_FILENAME_RE.sub("_", stem)
    cleaned = cleaned.strip(" .")
    if not cleaned:
        cleaned = f"img_{idx:05d}"
    return cleaned


def _short_error(exc: Exception) -> str:
    text = " ".join(str(exc).split())
    if len(text) > 240:
        text = text[:240] + "..."
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def import_batch(
    batch: str,
    src_dir=None,
    sandbox_root=None,
    skip_corrupt: bool = False,
) -> dict:
    """校验并导入一个校园批次图片目录。

    返回字典中的 ``rotated_count`` 与 ``heic_converted_count`` 统计口径为
    本次成功解码并进入 staging 的全部候选图片（包含因内容重复而跳过写入的
    图片），不因随后是否实际复制到 campus_raw 而改变。
    """
    cc.setup_runtime(include_labelimg=False)
    batch = cc.validate_batch_name(batch)
    roots = cc.resolve_roots(sandbox_root)

    raw_root = roots["raw"].resolve()
    prelabel_root = roots["prelabel"].resolve()
    review_root = roots["review"].resolve()

    if src_dir is not None:
        src = Path(src_dir).resolve()
    else:
        src = (roots["inbox"] / batch).resolve()

    if not src.exists() or not src.is_dir():
        raise FileNotFoundError(
            f"暂存图片目录不存在或不是目录：{src}。请检查 --src 或 inbox 下的批次目录。"
        )

    def _is_relative_to(path: Path, other: Path) -> bool:
        try:
            return path.is_relative_to(other)
        except ValueError:
            return False

    # 防止把 raw/prelabel/review 自身或包含它们的上层目录再次导入
    if (
        _is_relative_to(src, raw_root)
        or _is_relative_to(raw_root, src)
        or _is_relative_to(src, prelabel_root)
        or _is_relative_to(src, review_root)
    ):
        raise ValueError(
            f"禁止从该目录导入：{src}。"
            f"源目录不能位于 campus_raw/campus_prelabel/campus_review 内，"
            "也不能是包含 campus_raw 的上级目录（防止预标注或原图被循环拷贝）。"
        )

    candidates: list[tuple[Path, str, str]] = []
    non_image_count = 0
    for entry in src.rglob("*"):
        if not entry.is_file():
            continue
        suffix = entry.suffix.lower()
        if suffix in cc.IMAGE_EXTS or suffix in cc.HEIC_EXTS:
            candidates.append(
                (entry, entry.relative_to(src).as_posix(), suffix)
            )
        else:
            non_image_count += 1
    candidates.sort(key=lambda item: item[1])

    if not candidates:
        raise ValueError(
            f"暂存目录中没有可导入的图片文件：{src}（支持后缀："
            f"{sorted(cc.IMAGE_EXTS | cc.HEIC_EXTS)}）。"
            f"未创建 campus_raw/{batch} 目录。"
        )

    has_heic = any(suffix in cc.HEIC_EXTS for _, _, suffix in candidates)
    if has_heic:
        cc.setup_runtime(include_labelimg=True)
        try:
            from pillow_heif import register_heif_opener

            register_heif_opener()
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                f"HEIC 解码库不可用，无法处理本批 HEIC/HEIF 图片：{exc}。"
                "请把手机相机格式改为“兼容性最佳 / JPG”后重传，或先修复 pillow-heif 依赖。"
            ) from exc

    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise RuntimeError(
            f"Pillow 图像库不可用，无法校验与转换图片：{exc}"
        ) from exc

    staging_root = cc.REPO_ROOT / ".cache" / "campus_import_staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(
        tempfile.mkdtemp(prefix="run_", dir=str(staging_root))
    )

    staged_items: list[dict] = []
    corrupt_list: list[dict] = []

    try:
        # Phase 1：全部在 staging 内校验/转正，不触碰 campus_raw
        for idx, (photo_path, rel_posix, suffix) in enumerate(
            candidates, start=1
        ):
            try:
                is_heic = suffix in cc.HEIC_EXTS
                stem = _sanitize_stem(photo_path.stem, idx)

                with Image.open(photo_path) as img:
                    img.load()
                    try:
                        orientation = int(img.getexif().get(274, 1) or 1)
                    except Exception:
                        orientation = 1

                    if not is_heic and orientation == 1:
                        # 分支 A：直接字节复制，不重编码
                        out_ext = suffix
                        stage_file = stage_dir / f"item_{idx:05d}{out_ext}"
                        direct_copy = True
                        rotated = False
                        heic_converted = False
                    else:
                        # 分支 B：物理转正 / HEIC 转码
                        direct_copy = False
                        img2 = ImageOps.exif_transpose(img)
                        if suffix == ".png" and not is_heic:
                            out_ext = ".png"
                            stage_file = stage_dir / f"item_{idx:05d}{out_ext}"
                            img2.save(stage_file, format="PNG")
                            rotated = orientation != 1
                            heic_converted = False
                        else:
                            out_ext = ".jpg"
                            stage_file = stage_dir / f"item_{idx:05d}{out_ext}"
                            if img2.mode == "RGBA":
                                bg = Image.new("RGB", img2.size, (255, 255, 255))
                                bg.paste(img2, mask=img2.split()[-1])
                                out_img = bg
                            elif img2.mode != "RGB":
                                out_img = img2.convert("RGB")
                            else:
                                out_img = img2
                            out_img.save(
                                stage_file,
                                format="JPEG",
                                quality=95,
                                subsampling=0,
                            )
                            rotated = (not is_heic) and orientation != 1
                            heic_converted = is_heic

                if direct_copy:
                    shutil.copy2(photo_path, stage_file)

                staged_sha = cc.sha256_file(stage_file)
                staged_items.append(
                    {
                        "stage_file": stage_file,
                        "orig_rel": rel_posix,
                        "stem": stem,
                        "ext": out_ext,
                        "sha256": staged_sha,
                        "rotated": rotated,
                        "heic_converted": heic_converted,
                    }
                )
            except Exception as exc:
                corrupt_list.append(
                    {"file": rel_posix, "error": _short_error(exc)}
                )

        if corrupt_list and not skip_corrupt:
            shutil.rmtree(stage_dir, ignore_errors=True)
            detail_lines = "\n".join(
                f"  - {item['file']}：{item['error']}"
                for item in corrupt_list
            )
            raise ValueError(
                f"批次 {batch} 严格校验失败：发现 {len(corrupt_list)} 个损坏或无法解码的图片：\n"
                f"{detail_lines}\n"
                f"未向 campus_raw 写入任何文件，campus_raw/{batch} 保持原状。"
                "请修复或移除上述文件后重试；确认要跳过损坏图片时可使用 --skip-corrupt。"
            )

        rotated_total = sum(1 for item in staged_items if item["rotated"])
        heic_total = sum(
            1 for item in staged_items if item["heic_converted"]
        )

        # Phase 2：幂等写入 campus_raw/<batch>
        raw_batch_dir = roots["raw"] / batch
        raw_batch_dir.mkdir(parents=True, exist_ok=True)

        existing_names: set[str] = set()
        existing_names_folded: set[str] = set()
        existing_shas: set[str] = set()
        for existing in raw_batch_dir.iterdir():
            if (
                existing.is_file()
                and existing.suffix.lower() in cc.IMAGE_EXTS
            ):
                existing_names.add(existing.name)
                existing_names_folded.add(existing.name.casefold())
                existing_shas.add(cc.sha256_file(existing))

        def _name_taken(name: str) -> bool:
            return (
                name in existing_names
                or name.casefold() in existing_names_folded
            )

        seen_shas = set(existing_shas)
        written = 0
        skipped_duplicate = 0
        new_filenames: list[str] = []

        for item in staged_items:
            staged_sha = item["sha256"]
            if staged_sha in seen_shas:
                skipped_duplicate += 1
                continue

            stem = item["stem"]
            ext = item["ext"]
            target_name = f"{stem}{ext}"
            if _name_taken(target_name):
                hashed_base = f"{stem}_{staged_sha[:8]}"
                target_name = f"{hashed_base}{ext}"
                serial = 2
                while _name_taken(target_name):
                    target_name = f"{hashed_base}_{serial}{ext}"
                    serial += 1

            dst = raw_batch_dir / target_name
            shutil.copy2(item["stage_file"], dst)
            seen_shas.add(staged_sha)
            existing_names.add(target_name)
            existing_names_folded.add(target_name.casefold())
            written += 1
            new_filenames.append(target_name)

        output_count = sum(
            1
            for entry in raw_batch_dir.iterdir()
            if entry.is_file()
            and entry.suffix.lower() in cc.IMAGE_EXTS
        )

        return {
            "batch": batch,
            "src_dir": str(src),
            "out_dir": str(raw_batch_dir),
            "found_images": len(candidates),
            "written": written,
            "skipped_duplicate_content": skipped_duplicate,
            "skipped_corrupt": len(corrupt_list) if skip_corrupt else 0,
            "corrupt_files": corrupt_list,
            "rotated_count": rotated_total,
            "heic_converted_count": heic_total,
            "non_image_files_ignored": non_image_count,
            "output_count": output_count,
            "new_filenames": sorted(new_filenames),
        }
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="校园批次图片导入：校验、物理转正并幂等复制到 campus_raw"
    )
    parser.add_argument(
        "--batch",
        required=True,
        help="批次名，例如 20261229_一食堂_午餐桌面",
    )
    parser.add_argument(
        "--src",
        default=None,
        help="可选，指定暂存图片源目录；默认使用 datasets/campus_inbox/<batch>",
    )
    parser.add_argument(
        "--sandbox-root",
        default=None,
        help="可选，沙盒根目录；数据位于 <sandbox-root>/datasets 下",
    )
    parser.add_argument(
        "--skip-corrupt",
        action="store_true",
        help="跳过损坏/无法解码的图片并在结果中报告（默认严格模式下整体中止）",
    )
    args = parser.parse_args(argv)

    try:
        result = import_batch(
            batch=args.batch,
            src_dir=args.src,
            sandbox_root=args.sandbox_root,
            skip_corrupt=args.skip_corrupt,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(
        f"批次 {result['batch']} 导入完成：发现 {result['found_images']} 张，"
        f"写入 {result['written']} 张，内容重复跳过 "
        f"{result['skipped_duplicate_content']} 张，损坏跳过 "
        f"{result['skipped_corrupt']} 张。"
    )
    print(f"输出目录：{result['out_dir']}（当前图片总数 {result['output_count']}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
