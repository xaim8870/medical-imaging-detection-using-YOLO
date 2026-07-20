from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageFile, ImageOps, UnidentifiedImageError

ImageFile.LOAD_TRUNCATED_IMAGES = False

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}

SOURCE_SPLIT_NAMES = {
    "train": ("train",),
    "val": ("valid", "val", "validation"),
    "test": ("test",),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate and convert a train/valid/test YOLO dataset into the "
            "images/{train,val,test} and labels/{train,val,test} layout "
            "expected by YOLOv6."
        )
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="Source root containing train/valid/test directories.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Destination for the processed YOLOv6 dataset.",
    )
    parser.add_argument(
        "--yaml-path",
        type=Path,
        required=True,
        help="Path at which to create the YOLOv6 dataset YAML file.",
    )
    parser.add_argument(
        "--class-names",
        nargs="+",
        required=True,
        help="Class names in class-ID order, e.g. --class-names stone.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing output directory before processing.",
    )
    parser.add_argument(
        "--skip-invalid",
        action="store_true",
        help=(
            "Skip corrupt images and invalid/missing labels instead of "
            "stopping. Rejected samples are listed in rejected_samples.csv."
        ),
    )
    parser.add_argument(
        "--allow-cross-split-duplicates",
        action="store_true",
        help=(
            "Allow identical image bytes to occur in multiple splits. "
            "Not recommended because this can cause data leakage."
        ),
    )
    return parser.parse_args()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def locate_source_split(source_root: Path, target_split: str) -> Path | None:
    for candidate in SOURCE_SPLIT_NAMES[target_split]:
        path = source_root / candidate
        if path.is_dir():
            return path
    return None


def validate_image(image_path: Path) -> tuple[int, int, str]:
    try:
        with Image.open(image_path) as original:
            image = ImageOps.exif_transpose(original)
            image.load()
            width, height = image.size
    except (UnidentifiedImageError, OSError, SyntaxError) as error:
        raise ValueError(f"Unreadable image: {error}") from error

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size: {width}x{height}")

    return width, height, sha256_file(image_path)


def parse_and_normalize_label(
    label_path: Path,
    class_count: int,
) -> tuple[list[str], int]:
    try:
        source_lines = label_path.read_text(
            encoding="utf-8-sig"
        ).splitlines()
    except (OSError, UnicodeError) as error:
        raise ValueError(f"Could not read label file: {error}") from error

    normalized_lines: list[str] = []
    object_count = 0

    for line_number, raw_line in enumerate(source_lines, start=1):
        line = raw_line.strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) != 5:
            raise ValueError(
                f"Line {line_number}: expected 5 values, found {len(parts)}."
            )

        try:
            class_value = float(parts[0])
            x_center, y_center, width, height = map(float, parts[1:])
        except ValueError as error:
            raise ValueError(
                f"Line {line_number}: contains a non-numeric value."
            ) from error

        if (
            not math.isfinite(class_value)
            or not class_value.is_integer()
        ):
            raise ValueError(
                f"Line {line_number}: class ID must be an integer."
            )

        class_id = int(class_value)
        if not 0 <= class_id < class_count:
            raise ValueError(
                f"Line {line_number}: class ID {class_id} is outside "
                f"0..{class_count - 1}."
            )

        coordinates = (x_center, y_center, width, height)
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError(
                f"Line {line_number}: contains NaN or infinity."
            )

        if width <= 0 or height <= 0:
            raise ValueError(
                f"Line {line_number}: box width and height must be positive."
            )

        if not all(0.0 <= value <= 1.0 for value in coordinates):
            raise ValueError(
                f"Line {line_number}: normalized values must be in [0, 1]."
            )

        x_min = x_center - width / 2
        y_min = y_center - height / 2
        x_max = x_center + width / 2
        y_max = y_center + height / 2

        tolerance = 1e-6
        if (
            x_min < -tolerance
            or y_min < -tolerance
            or x_max > 1.0 + tolerance
            or y_max > 1.0 + tolerance
        ):
            raise ValueError(
                f"Line {line_number}: bounding box extends outside image."
            )

        normalized_lines.append(
            f"{class_id} "
            f"{x_center:.6f} {y_center:.6f} "
            f"{width:.6f} {height:.6f}"
        )
        object_count += 1

    return normalized_lines, object_count


def prepare_output_directory(output_root: Path, overwrite: bool) -> None:
    if output_root.exists():
        if overwrite:
            shutil.rmtree(output_root)
        elif any(output_root.iterdir()):
            raise FileExistsError(
                f"Output directory is not empty: {output_root}\n"
                "Use --overwrite to replace it."
            )

    output_root.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_dataset_yaml(
    yaml_path: Path,
    output_root: Path,
    class_names: list[str],
    include_test: bool,
) -> None:
    yaml_path.parent.mkdir(parents=True, exist_ok=True)

    train_path = (output_root / "images" / "train").resolve().as_posix()
    val_path = (output_root / "images" / "val").resolve().as_posix()
    test_path = (output_root / "images" / "test").resolve().as_posix()

    lines = [
        f"train: {json.dumps(train_path)}",
        f"val: {json.dumps(val_path)}",
    ]

    if include_test:
        lines.append(f"test: {json.dumps(test_path)}")

    lines.extend(
        [
            "",
            "is_coco: False",
            f"nc: {len(class_names)}",
            f"names: {json.dumps(class_names)}",
            "",
        ]
    )

    yaml_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()

    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    yaml_path = args.yaml_path.resolve()
    class_names = args.class_names

    if not source_root.is_dir():
        raise NotADirectoryError(f"Source root not found: {source_root}")

    if output_root == source_root or source_root in output_root.parents:
        raise ValueError(
            "The output directory must not be the source directory or "
            "a child of the source directory."
        )

    prepare_output_directory(output_root, args.overwrite)

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    hash_locations: dict[str, list[dict[str, str]]] = defaultdict(list)
    split_counts: dict[str, dict[str, int]] = {}

    print("=" * 78)
    print("PREPROCESSING DATASET FOR YOLOv6")
    print("=" * 78)
    print(f"Source: {source_root}")
    print(f"Output: {output_root}")
    print()

    for target_split in ("train", "val", "test"):
        source_split = locate_source_split(source_root, target_split)

        if source_split is None:
            if target_split in {"train", "val"}:
                raise FileNotFoundError(
                    f"Required source split was not found for: {target_split}"
                )
            print("test: source split not present; continuing without test data")
            split_counts[target_split] = {"images": 0, "objects": 0}
            continue

        source_images = source_split / "images"
        source_labels = source_split / "labels"

        if not source_images.is_dir():
            raise FileNotFoundError(
                f"Images directory not found: {source_images}"
            )
        if not source_labels.is_dir():
            raise FileNotFoundError(
                f"Labels directory not found: {source_labels}"
            )

        image_paths = sorted(
            path
            for path in source_images.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        copied_images = 0
        copied_objects = 0

        print(
            f"{target_split}: validating {len(image_paths)} image-label pairs"
        )

        for image_path in image_paths:
            relative_image = image_path.relative_to(source_images)
            relative_label = relative_image.with_suffix(".txt")
            label_path = source_labels / relative_label

            try:
                if not label_path.is_file():
                    raise ValueError("Matching label file is missing.")

                width, height, image_hash = validate_image(image_path)
                normalized_lines, object_count = parse_and_normalize_label(
                    label_path=label_path,
                    class_count=len(class_names),
                )

                hash_locations[image_hash].append(
                    {
                        "split": target_split,
                        "path": str(relative_image),
                    }
                )

                destination_image = (
                    output_root / "images" / target_split / relative_image
                )
                destination_label = (
                    output_root / "labels" / target_split / relative_label
                )

                destination_image.parent.mkdir(parents=True, exist_ok=True)
                destination_label.parent.mkdir(parents=True, exist_ok=True)

                shutil.copy2(image_path, destination_image)
                destination_label.write_text(
                    "\n".join(normalized_lines)
                    + ("\n" if normalized_lines else ""),
                    encoding="utf-8",
                )

                accepted.append(
                    {
                        "split": target_split,
                        "image": str(relative_image),
                        "label": str(relative_label),
                        "width": width,
                        "height": height,
                        "objects": object_count,
                        "sha256": image_hash,
                    }
                )
                copied_images += 1
                copied_objects += object_count

            except ValueError as error:
                rejected.append(
                    {
                        "split": target_split,
                        "image": str(relative_image),
                        "label": str(relative_label),
                        "reason": str(error),
                    }
                )

                if not args.skip_invalid:
                    write_csv(
                        output_root / "rejected_samples.csv",
                        rejected,
                        ["split", "image", "label", "reason"],
                    )
                    raise RuntimeError(
                        f"Invalid sample: {target_split}/{relative_image}\n"
                        f"Reason: {error}\n"
                        "Fix the source data or rerun with --skip-invalid."
                    ) from error

        split_counts[target_split] = {
            "images": copied_images,
            "objects": copied_objects,
        }

    cross_split_duplicates = []
    for image_hash, locations in hash_locations.items():
        splits = {location["split"] for location in locations}
        if len(splits) > 1:
            cross_split_duplicates.append(
                {
                    "sha256": image_hash,
                    "locations": locations,
                }
            )

    duplicate_report_path = output_root / "cross_split_duplicates.json"
    duplicate_report_path.write_text(
        json.dumps(cross_split_duplicates, indent=2),
        encoding="utf-8",
    )

    if (
        cross_split_duplicates
        and not args.allow_cross_split_duplicates
    ):
        raise RuntimeError(
            f"Found {len(cross_split_duplicates)} cross-split duplicate "
            f"group(s). Review: {duplicate_report_path}\n"
            "Remove the leakage or rerun with "
            "--allow-cross-split-duplicates."
        )

    write_csv(
        output_root / "manifest.csv",
        accepted,
        [
            "split", "image", "label", "width",
            "height", "objects", "sha256",
        ],
    )
    write_csv(
        output_root / "rejected_samples.csv",
        rejected,
        ["split", "image", "label", "reason"],
    )

    include_test = split_counts.get("test", {}).get("images", 0) > 0
    write_dataset_yaml(
        yaml_path=yaml_path,
        output_root=output_root,
        class_names=class_names,
        include_test=include_test,
    )

    summary = {
        "source_root": str(source_root),
        "output_root": str(output_root),
        "yaml_path": str(yaml_path),
        "class_names": class_names,
        "split_counts": split_counts,
        "accepted_samples": len(accepted),
        "rejected_samples": len(rejected),
        "cross_split_duplicate_groups": len(cross_split_duplicates),
        "ready_for_yolov6": (
            split_counts.get("train", {}).get("images", 0) > 0
            and split_counts.get("val", {}).get("images", 0) > 0
            and not rejected
            and (
                not cross_split_duplicates
                or args.allow_cross_split_duplicates
            )
        ),
    }

    (output_root / "preprocessing_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print()
    print("=" * 78)
    print("PREPROCESSING SUMMARY")
    print("=" * 78)

    for split in ("train", "val", "test"):
        counts = split_counts.get(split, {"images": 0, "objects": 0})
        print(
            f"{split:5}: {counts['images']} images, "
            f"{counts['objects']} objects"
        )

    print(f"Rejected samples:             {len(rejected)}")
    print(
        "Cross-split duplicate groups: "
        f"{len(cross_split_duplicates)}"
    )
    print(f"Dataset YAML: {yaml_path}")
    print(f"YOLOv6 ready: {summary['ready_for_yolov6']}")


if __name__ == "__main__":
    main()