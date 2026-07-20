from pathlib import Path
import argparse
import csv
import shutil
import sys
from typing import List, Tuple, Optional

try:
    import cv2
except ImportError:
    print("ERROR: opencv-python is required. Install with: pip install opencv-python tqdm", file=sys.stderr)
    raise

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kwargs: x

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def norm_path(p: Path) -> str:
    return str(p.resolve()).replace("\\", "/")


def find_images(image_dir: Path) -> List[Path]:
    if not image_dir.exists():
        return []
    return sorted([p for p in image_dir.rglob("*") if p.suffix.lower() in IMG_EXTS])


def split_alias(split: str) -> str:
    s = split.lower()
    if s in {"valid", "validation"}:
        return "val"
    return s


def resolve_split_dirs(raw_root: Path, split: str) -> Tuple[Path, Path]:
    """
    Supports both common YOLO layouts:

    A) raw_root/train/images + raw_root/train/labels
    B) raw_root/images/train + raw_root/labels/train
    C) raw_root/images + raw_root/labels when split is '.' or 'root'
    """
    if split in {".", "root"}:
        return raw_root / "images", raw_root / "labels"

    candidates = [
        (raw_root / split / "images", raw_root / split / "labels"),
        (raw_root / "images" / split, raw_root / "labels" / split),
    ]
    for img_dir, lbl_dir in candidates:
        if img_dir.exists():
            return img_dir, lbl_dir

    # Return the first candidate so the error message is predictable.
    return candidates[0]


def read_and_clean_label(label_path: Path, nc: int) -> Tuple[List[str], List[str], str]:
    """
    Returns clean YOLO label lines, error messages, and status.
    Keeps empty labels as valid background images.
    """
    if not label_path.exists():
        return [], [], "missing"

    text = label_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return [], [], "empty"

    clean_lines = []
    errors = []

    for line_no, line in enumerate(text.splitlines(), start=1):
        raw = line.strip()
        if not raw:
            continue

        parts = raw.split()
        if len(parts) != 5:
            errors.append(f"line {line_no}: expected 5 columns, got {len(parts)}")
            continue

        try:
            cls_float, cx, cy, bw, bh = map(float, parts)
            cls = int(cls_float)
        except ValueError:
            errors.append(f"line {line_no}: non-numeric value")
            continue

        if cls_float != cls:
            errors.append(f"line {line_no}: class id is not an integer")
            continue

        if not (0 <= cls < nc):
            errors.append(f"line {line_no}: class id {cls} outside range 0..{nc - 1}")
            continue

        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            errors.append(f"line {line_no}: bbox values outside normalized YOLO range")
            continue

        clean_lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    return clean_lines, errors, "ok"


def copy_or_link(src: Path, dst: Path, mode: str):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()

    if mode == "hardlink":
        try:
            dst.hardlink_to(src)
            return
        except OSError:
            # Fall back to copy if hardlinks fail across drives.
            pass

    shutil.copy2(src, dst)


def write_yaml_files(out_root: Path, class_names: List[str], present_splits: List[str]):
    nc = len(class_names)

    train_rel = "images/train"
    val_rel = "images/val" if "val" in present_splits else None
    test_rel = "images/test" if "test" in present_splits else None

    names_inline = "[" + ", ".join([repr(c) for c in class_names]) + "]"

    # For YOLOv5 and current Ultralytics YOLO models.
    data_lines = [
        f"path: {norm_path(out_root)}",
        f"train: {train_rel}",
    ]
    if val_rel:
        data_lines.append(f"val: {val_rel}")
    if test_rel:
        data_lines.append(f"test: {test_rel}")
    data_lines.extend([
        f"nc: {nc}",
        f"names: {names_inline}",
        "",
    ])
    (out_root / "data.yaml").write_text("\n".join(data_lines), encoding="utf-8")

    # For YOLOv6, which commonly uses absolute image paths and is_coco: False.
    y6_lines = [
        f"train: {norm_path(out_root / 'images' / 'train')}",
    ]
    if val_rel:
        y6_lines.append(f"val: {norm_path(out_root / 'images' / 'val')}")
    if test_rel:
        y6_lines.append(f"test: {norm_path(out_root / 'images' / 'test')}")
    y6_lines.extend([
        "is_coco: False",
        f"nc: {nc}",
        f"names: {names_inline}",
        "",
    ])
    (out_root / "dataset_yolov6.yaml").write_text("\n".join(y6_lines), encoding="utf-8")


def write_readme(out_root: Path, class_names: List[str], present_splits: List[str]):
    text = f"""# Preprocessed YOLO Dataset

This dataset was prepared for YOLO object detection training.

Classes:
{chr(10).join([f'- {i}: {name}' for i, name in enumerate(class_names)])}

Structure:
- images/train, labels/train
- images/val, labels/val if validation split exists
- images/test, labels/test if test split exists

Use `data.yaml` for YOLOv5 and Ultralytics YOLO models.
Use `dataset_yolov6.yaml` for YOLOv6.

No resizing was applied. Let the YOLO training command handle resizing/letterboxing with its `--img`, `--img-size`, or `imgsz` argument.
"""
    (out_root / "README.md").write_text(text, encoding="utf-8")


def prepare_dataset(args):
    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    class_names = args.classes
    nc = len(class_names)

    out_root.mkdir(parents=True, exist_ok=True)
    report_dir = out_root / "preprocess_report"
    report_dir.mkdir(parents=True, exist_ok=True)

    image_report = []
    label_errors = []
    present_splits = []

    for raw_split in args.splits:
        out_split = split_alias(raw_split)
        img_dir, lbl_dir = resolve_split_dirs(raw_root, raw_split)

        if not img_dir.exists():
            print(f"WARNING: image directory not found for split '{raw_split}': {img_dir}")
            continue

        images = find_images(img_dir)
        if not images:
            print(f"WARNING: no images found for split '{raw_split}': {img_dir}")
            continue

        present_splits.append(out_split)
        print(f"\nProcessing split '{raw_split}' -> '{out_split}'")
        print(f"Images: {img_dir}")
        print(f"Labels: {lbl_dir}")
        print(f"Found {len(images)} images")

        for img_path in tqdm(images, desc=f"{out_split}"):
            rel_img = img_path.relative_to(img_dir)
            rel_lbl = rel_img.with_suffix(".txt")
            label_path = lbl_dir / rel_lbl

            img = cv2.imread(str(img_path))
            if img is None:
                image_report.append({
                    "split": out_split,
                    "image": str(rel_img).replace("\\", "/"),
                    "status": "corrupt_image",
                    "width": "",
                    "height": "",
                    "label_status": "",
                    "num_boxes": 0,
                })
                continue

            h, w = img.shape[:2]
            clean_lines, errors, label_status = read_and_clean_label(label_path, nc)

            if errors:
                for e in errors:
                    label_errors.append({
                        "split": out_split,
                        "image": str(rel_img).replace("\\", "/"),
                        "label": str(rel_lbl).replace("\\", "/"),
                        "error": e,
                    })
                if args.fail_on_invalid:
                    raise ValueError(f"Invalid label found: {label_path} -> {errors[0]}")

            out_img = out_root / "images" / out_split / rel_img
            out_lbl = out_root / "labels" / out_split / rel_lbl

            copy_or_link(img_path, out_img, args.mode)
            out_lbl.parent.mkdir(parents=True, exist_ok=True)
            out_lbl.write_text("\n".join(clean_lines) + ("\n" if clean_lines else ""), encoding="utf-8")

            final_status = "ok"
            if label_status == "missing":
                final_status = "created_empty_label"
            elif label_status == "empty":
                final_status = "empty_label"
            elif errors:
                final_status = "cleaned_label_with_errors"

            image_report.append({
                "split": out_split,
                "image": str(rel_img).replace("\\", "/"),
                "status": final_status,
                "width": w,
                "height": h,
                "label_status": label_status,
                "num_boxes": len(clean_lines),
            })

    if not present_splits:
        raise RuntimeError("No valid splits were processed. Check --raw-root and --splits.")

    present_splits = sorted(set(present_splits), key=lambda x: {"train": 0, "val": 1, "test": 2}.get(x, 99))
    write_yaml_files(out_root, class_names, present_splits)
    write_readme(out_root, class_names, present_splits)

    image_report_path = report_dir / "image_report.csv"
    with image_report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "image", "status", "width", "height", "label_status", "num_boxes"])
        writer.writeheader()
        writer.writerows(image_report)

    label_errors_path = report_dir / "label_errors.csv"
    with label_errors_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "image", "label", "error"])
        writer.writeheader()
        writer.writerows(label_errors)

    total_images = len(image_report)
    total_boxes = sum(int(r["num_boxes"]) for r in image_report if r["status"] != "corrupt_image")
    corrupt = sum(1 for r in image_report if r["status"] == "corrupt_image")
    empty = sum(1 for r in image_report if r["num_boxes"] == 0 and r["status"] != "corrupt_image")

    summary = f"""PREPROCESSING COMPLETE

Output root: {out_root}
Splits processed: {', '.join(present_splits)}
Classes: {nc} {class_names}
Images processed: {total_images}
Corrupt images skipped: {corrupt}
Total boxes kept: {total_boxes}
Empty/background labels: {empty}
Label errors found: {len(label_errors)}

Files created:
- {out_root / 'data.yaml'}
- {out_root / 'dataset_yolov6.yaml'}
- {image_report_path}
- {label_errors_path}
"""
    (report_dir / "summary.txt").write_text(summary, encoding="utf-8")
    print("\n" + summary)


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare a clean YOLO detection dataset for YOLOv5, YOLOv6, and Ultralytics YOLO models.")
    parser.add_argument("--raw-root", required=True, help="Raw dataset root, e.g. data/raw/kidney-stone")
    parser.add_argument("--out-root", required=True, help="Output dataset root, e.g. data/processed/kidney-stone-yolo")
    parser.add_argument("--classes", nargs="+", required=True, help="Class names in class-id order, e.g. kidney_stone")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], help="Splits to process, e.g. train val test or train valid")
    parser.add_argument("--mode", choices=["copy", "hardlink"], default="copy", help="Use copy for portability or hardlink to save disk space")
    parser.add_argument("--fail-on-invalid", action="store_true", help="Stop immediately if any invalid label row is found")
    return parser.parse_args()


if __name__ == "__main__":
    prepare_dataset(parse_args())