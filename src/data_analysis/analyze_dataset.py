from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any

from PIL import Image, ImageFile, ImageOps, UnidentifiedImageError

ImageFile.LOAD_TRUNCATED_IMAGES = False

SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}

SPLIT_CANDIDATES = {
    "train": ("train",),
    "valid": ("valid", "val", "validation"),
    "test": ("test",),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze a YOLO object-detection dataset."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Dataset root containing train/valid/test folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Analysis output directory.",
    )
    parser.add_argument(
        "--class-names",
        nargs="*",
        default=None,
        help="Optional class names in class-ID order, e.g. --class-names stone.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip PNG plots.",
    )
    return parser.parse_args()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def safe_median(values: list[float | int]) -> float | None:
    return float(median(values)) if values else None


def find_split_directory(dataset_root: Path, logical_split: str) -> Path | None:
    for candidate in SPLIT_CANDIDATES[logical_split]:
        path = dataset_root / candidate
        if path.is_dir():
            return path
    return None


def inspect_image(image_path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": "valid",
        "error": "",
        "width": None,
        "height": None,
        "mode": "",
        "format": "",
        "file_size_bytes": image_path.stat().st_size,
        "sha256": "",
    }

    try:
        with Image.open(image_path) as original:
            image_format = original.format or "unknown"
            image_mode = original.mode
            image = ImageOps.exif_transpose(original)
            image.load()
            width, height = image.size

        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions: {width}x{height}")

        result.update(
            {
                "width": width,
                "height": height,
                "mode": image_mode,
                "format": image_format,
                "sha256": sha256_file(image_path),
            }
        )
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as error:
        result["status"] = "corrupt"
        result["error"] = str(error)

    return result


def parse_yolo_label(
    label_path: Path,
    image_width: int,
    image_height: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    boxes: list[dict[str, Any]] = []
    errors: list[str] = []

    try:
        lines = label_path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as error:
        return boxes, [f"Could not read label file: {error}"]

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) != 5:
            errors.append(
                f"Line {line_number}: expected 5 values, found {len(parts)}."
            )
            continue

        try:
            class_value = float(parts[0])
            x_center, y_center, box_width, box_height = map(float, parts[1:])
        except ValueError:
            errors.append(f"Line {line_number}: contains a non-numeric value.")
            continue

        if not class_value.is_integer() or class_value < 0:
            errors.append(
                f"Line {line_number}: invalid class ID {parts[0]}."
            )
            continue

        class_id = int(class_value)
        values = [x_center, y_center, box_width, box_height]

        if not all(math.isfinite(value) for value in values):
            errors.append(f"Line {line_number}: contains NaN or infinity.")
            continue

        if box_width <= 0 or box_height <= 0:
            errors.append(
                f"Line {line_number}: box width and height must be positive."
            )
            continue

        if not all(0.0 <= value <= 1.0 for value in values):
            errors.append(
                f"Line {line_number}: normalized values must be between 0 and 1."
            )
            continue

        x_min = x_center - box_width / 2
        y_min = y_center - box_height / 2
        x_max = x_center + box_width / 2
        y_max = y_center + box_height / 2

        out_of_bounds = (
            x_min < 0.0 or y_min < 0.0 or x_max > 1.0 or y_max > 1.0
        )

        if out_of_bounds:
            errors.append(
                f"Line {line_number}: box extends outside image boundaries."
            )

        boxes.append(
            {
                "line_number": line_number,
                "class_id": class_id,
                "x_center": x_center,
                "y_center": y_center,
                "box_width_normalized": box_width,
                "box_height_normalized": box_height,
                "box_area_normalized": box_width * box_height,
                "box_width_pixels": box_width * image_width,
                "box_height_pixels": box_height * image_height,
                "box_area_pixels": (
                    box_width * image_width * box_height * image_height
                ),
                "out_of_bounds": out_of_bounds,
            }
        )

    return boxes, errors


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def generate_plots(
    output_dir: Path,
    image_records: list[dict[str, Any]],
    box_records: list[dict[str, Any]],
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib is unavailable; plots were skipped.")
        return

    split_order = ["train", "valid", "test"]
    split_counts = Counter(
        record["split"]
        for record in image_records
        if record["image_status"] == "valid"
    )

    plt.figure(figsize=(8, 5))
    plt.bar(split_order, [split_counts.get(split, 0) for split in split_order])
    plt.title("Images per Split")
    plt.xlabel("Split")
    plt.ylabel("Valid images")
    plt.tight_layout()
    plt.savefig(output_dir / "images_per_split.png", dpi=200)
    plt.close()

    class_counts = Counter(record["class_id"] for record in box_records)
    if class_counts:
        class_ids = sorted(class_counts)
        plt.figure(figsize=(8, 5))
        plt.bar(
            [str(class_id) for class_id in class_ids],
            [class_counts[class_id] for class_id in class_ids],
        )
        plt.title("Bounding Boxes per Class")
        plt.xlabel("Class ID")
        plt.ylabel("Bounding boxes")
        plt.tight_layout()
        plt.savefig(output_dir / "boxes_per_class.png", dpi=200)
        plt.close()

        plt.figure(figsize=(8, 6))
        plt.scatter(
            [record["box_width_normalized"] for record in box_records],
            [record["box_height_normalized"] for record in box_records],
            alpha=0.45,
        )
        plt.title("Normalized Bounding-Box Dimensions")
        plt.xlabel("Normalized width")
        plt.ylabel("Normalized height")
        plt.tight_layout()
        plt.savefig(output_dir / "bbox_dimensions.png", dpi=200)
        plt.close()

        plt.figure(figsize=(8, 5))
        plt.hist(
            [record["box_area_normalized"] for record in box_records],
            bins=40,
        )
        plt.title("Normalized Bounding-Box Area")
        plt.xlabel("Box area / image area")
        plt.ylabel("Bounding boxes")
        plt.tight_layout()
        plt.savefig(output_dir / "bbox_area_distribution.png", dpi=200)
        plt.close()


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()

    if not dataset_root.is_dir():
        raise NotADirectoryError(f"Dataset root not found: {dataset_root}")

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else dataset_root.parent / f"{dataset_root.name}_analysis"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    image_records: list[dict[str, Any]] = []
    box_records: list[dict[str, Any]] = []
    orphan_label_records: list[dict[str, str]] = []
    missing_split_directories: list[str] = []
    missing_label_directories: list[str] = []

    print("=" * 78)
    print("YOLO OBJECT-DETECTION DATASET ANALYSIS")
    print("=" * 78)
    print(f"Dataset root: {dataset_root}")
    print(f"Reports:      {output_dir}")
    print()

    for logical_split in ("train", "valid", "test"):
        split_dir = find_split_directory(dataset_root, logical_split)

        if split_dir is None:
            missing_split_directories.append(logical_split)
            print(f"{logical_split}: split directory not found")
            continue

        images_dir = split_dir / "images"
        labels_dir = split_dir / "labels"

        if not images_dir.is_dir():
            missing_split_directories.append(f"{logical_split}/images")
            print(f"{logical_split}: images directory not found")
            continue

        if not labels_dir.is_dir():
            missing_label_directories.append(str(labels_dir))
            print(f"{logical_split}: labels directory not found")

        image_paths = sorted(
            path
            for path in images_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )

        image_relative_stems: set[str] = set()

        print(f"{logical_split}: analyzing {len(image_paths)} images")

        for image_path in image_paths:
            relative_image_path = image_path.relative_to(images_dir)
            relative_stem = str(relative_image_path.with_suffix(""))
            image_relative_stems.add(relative_stem.lower())

            label_path = (
                labels_dir / relative_image_path.with_suffix(".txt")
                if labels_dir.is_dir()
                else None
            )

            image_info = inspect_image(image_path)
            label_exists = bool(label_path and label_path.is_file())
            label_errors: list[str] = []
            boxes: list[dict[str, Any]] = []

            if image_info["status"] == "valid" and label_exists:
                boxes, label_errors = parse_yolo_label(
                    label_path=label_path,
                    image_width=int(image_info["width"]),
                    image_height=int(image_info["height"]),
                )

            label_status = (
                "missing"
                if not label_exists
                else "invalid"
                if label_errors
                else "empty"
                if not boxes
                else "valid"
            )

            image_record = {
                "split": logical_split,
                "image_relative_path": str(relative_image_path),
                "image_absolute_path": str(image_path),
                "label_relative_path": (
                    str(label_path.relative_to(dataset_root))
                    if label_path
                    else ""
                ),
                "image_status": image_info["status"],
                "image_error": image_info["error"],
                "width": image_info["width"],
                "height": image_info["height"],
                "image_format": image_info["format"],
                "image_mode": image_info["mode"],
                "file_size_bytes": image_info["file_size_bytes"],
                "sha256": image_info["sha256"],
                "label_exists": label_exists,
                "label_status": label_status,
                "label_error_count": len(label_errors),
                "label_errors": " | ".join(label_errors),
                "box_count": len(boxes),
            }
            image_records.append(image_record)

            for box in boxes:
                box_records.append(
                    {
                        "split": logical_split,
                        "image_relative_path": str(relative_image_path),
                        **box,
                    }
                )

        if labels_dir.is_dir():
            for label_path in sorted(labels_dir.rglob("*.txt")):
                relative_label_path = label_path.relative_to(labels_dir)
                relative_stem = str(relative_label_path.with_suffix("")).lower()

                if relative_stem not in image_relative_stems:
                    orphan_label_records.append(
                        {
                            "split": logical_split,
                            "label_relative_path": str(
                                label_path.relative_to(dataset_root)
                            ),
                        }
                    )

    valid_images = [
        record for record in image_records
        if record["image_status"] == "valid"
    ]
    corrupt_images = [
        record for record in image_records
        if record["image_status"] != "valid"
    ]
    missing_labels = [
        record for record in image_records
        if record["label_status"] == "missing"
    ]
    invalid_labels = [
        record for record in image_records
        if record["label_status"] == "invalid"
    ]
    empty_labels = [
        record for record in image_records
        if record["label_status"] == "empty"
    ]

    hashes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in valid_images:
        hashes[record["sha256"]].append(record)

    duplicate_groups = [
        group for group in hashes.values() if len(group) > 1
    ]
    cross_split_duplicate_groups = [
        group
        for group in duplicate_groups
        if len({record["split"] for record in group}) > 1
    ]

    split_image_counts = Counter(
        record["split"] for record in valid_images
    )
    split_box_counts = Counter(
        record["split"] for record in box_records
    )
    class_box_counts = Counter(
        record["class_id"] for record in box_records
    )
    split_class_box_counts: dict[str, Counter[int]] = defaultdict(Counter)
    for record in box_records:
        split_class_box_counts[record["split"]][record["class_id"]] += 1

    widths = [record["width"] for record in valid_images]
    heights = [record["height"] for record in valid_images]
    box_areas = [record["box_area_normalized"] for record in box_records]
    box_widths_px = [record["box_width_pixels"] for record in box_records]
    box_heights_px = [record["box_height_pixels"] for record in box_records]

    discovered_class_ids = sorted(class_box_counts)
    class_names = args.class_names or []

    class_mapping = {
        str(class_id): (
            class_names[class_id]
            if class_id < len(class_names)
            else f"class_{class_id}"
        )
        for class_id in discovered_class_ids
    }

    train_and_valid_present = (
        split_image_counts.get("train", 0) > 0
        and split_image_counts.get("valid", 0) > 0
    )

    yolov6_ready = (
        train_and_valid_present
        and not corrupt_images
        and not missing_labels
        and not invalid_labels
        and not orphan_label_records
        and not cross_split_duplicate_groups
        and bool(box_records)
    )

    summary = {
        "dataset_root": str(dataset_root),
        "output_directory": str(output_dir),
        "split_image_counts": dict(split_image_counts),
        "split_box_counts": dict(split_box_counts),
        "class_box_counts": {
            str(key): value for key, value in sorted(class_box_counts.items())
        },
        "split_class_box_counts": {
            split: {
                str(key): value
                for key, value in sorted(counter.items())
            }
            for split, counter in split_class_box_counts.items()
        },
        "class_mapping": class_mapping,
        "total_images": len(image_records),
        "valid_images": len(valid_images),
        "corrupt_images": len(corrupt_images),
        "missing_label_files": len(missing_labels),
        "invalid_label_files": len(invalid_labels),
        "empty_label_files": len(empty_labels),
        "total_bounding_boxes": len(box_records),
        "orphan_label_files": len(orphan_label_records),
        "exact_duplicate_groups": len(duplicate_groups),
        "cross_split_duplicate_groups": len(cross_split_duplicate_groups),
        "missing_split_directories": missing_split_directories,
        "missing_label_directories": missing_label_directories,
        "image_dimensions": {
            "minimum_width": min(widths, default=None),
            "maximum_width": max(widths, default=None),
            "median_width": safe_median(widths),
            "minimum_height": min(heights, default=None),
            "maximum_height": max(heights, default=None),
            "median_height": safe_median(heights),
            "unique_dimension_count": len(
                {(record["width"], record["height"]) for record in valid_images}
            ),
        },
        "bounding_box_statistics": {
            "minimum_normalized_area": min(box_areas, default=None),
            "maximum_normalized_area": max(box_areas, default=None),
            "median_normalized_area": safe_median(box_areas),
            "minimum_width_pixels": min(box_widths_px, default=None),
            "maximum_width_pixels": max(box_widths_px, default=None),
            "median_width_pixels": safe_median(box_widths_px),
            "minimum_height_pixels": min(box_heights_px, default=None),
            "maximum_height_pixels": max(box_heights_px, default=None),
            "median_height_pixels": safe_median(box_heights_px),
            "out_of_bounds_boxes": sum(
                bool(record["out_of_bounds"]) for record in box_records
            ),
        },
        "yolov6_ready": yolov6_ready,
        "readiness_requirements": {
            "train_and_valid_present": train_and_valid_present,
            "all_images_readable": not corrupt_images,
            "all_images_have_label_files": not missing_labels,
            "all_labels_valid": not invalid_labels,
            "no_orphan_labels": not orphan_label_records,
            "no_cross_split_duplicates": not cross_split_duplicate_groups,
            "at_least_one_box_exists": bool(box_records),
        },
    }

    image_fields = [
        "split", "image_relative_path", "image_absolute_path",
        "label_relative_path", "image_status", "image_error",
        "width", "height", "image_format", "image_mode",
        "file_size_bytes", "sha256", "label_exists",
        "label_status", "label_error_count", "label_errors", "box_count",
    ]
    box_fields = [
        "split", "image_relative_path", "line_number", "class_id",
        "x_center", "y_center", "box_width_normalized",
        "box_height_normalized", "box_area_normalized",
        "box_width_pixels", "box_height_pixels", "box_area_pixels",
        "out_of_bounds",
    ]

    write_csv(output_dir / "image_inventory.csv", image_records, image_fields)
    write_csv(output_dir / "bounding_boxes.csv", box_records, box_fields)
    write_csv(
        output_dir / "orphan_labels.csv",
        orphan_label_records,
        ["split", "label_relative_path"],
    )

    with (output_dir / "analysis_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2)

    with (output_dir / "cross_split_duplicates.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            [
                [
                    {
                        "split": record["split"],
                        "image_relative_path": record["image_relative_path"],
                        "sha256": record["sha256"],
                    }
                    for record in group
                ]
                for group in cross_split_duplicate_groups
            ],
            file,
            indent=2,
        )

    if not args.no_plots:
        generate_plots(output_dir, image_records, box_records)

    print()
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    for split in ("train", "valid", "test"):
        print(
            f"{split:5}: "
            f"{split_image_counts.get(split, 0)} valid images, "
            f"{split_box_counts.get(split, 0)} boxes"
        )

    print(f"Corrupt images:               {len(corrupt_images)}")
    print(f"Missing label files:          {len(missing_labels)}")
    print(f"Invalid label files:          {len(invalid_labels)}")
    print(f"Empty label files:            {len(empty_labels)}")
    print(f"Orphan label files:           {len(orphan_label_records)}")
    print(f"Cross-split duplicate groups: {len(cross_split_duplicate_groups)}")
    print(f"Detected class IDs:           {discovered_class_ids}")
    print(f"YOLOv6 ready:                 {yolov6_ready}")
    print()
    print(f"Reports saved to: {output_dir}")


if __name__ == "__main__":
    main()