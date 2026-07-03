from pathlib import Path
import argparse
import cv2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def find_images(path):
    return sorted([p for p in Path(path).rglob("*") if p.suffix.lower() in IMG_EXTS])


def read_yolo_label(label_path):
    boxes = []
    if not label_path.exists():
        return boxes, "missing"

    text = label_path.read_text().strip()
    if text == "":
        return boxes, "empty"

    for line_no, line in enumerate(text.splitlines(), start=1):
        parts = line.strip().split()
        if len(parts) != 5:
            boxes.append({"error": f"bad_column_count_line_{line_no}"})
            continue

        try:
            cls, cx, cy, w, h = parts
            cls = int(float(cls))
            cx, cy, w, h = map(float, [cx, cy, w, h])
        except Exception:
            boxes.append({"error": f"non_numeric_line_{line_no}"})
            continue

        valid = (
            0 <= cx <= 1 and
            0 <= cy <= 1 and
            0 < w <= 1 and
            0 < h <= 1
        )

        boxes.append({
            "class_id": cls,
            "cx": cx,
            "cy": cy,
            "w": w,
            "h": h,
            "area": w * h,
            "valid": valid,
            "error": None if valid else f"out_of_range_line_{line_no}"
        })

    return boxes, "ok"


def analyze_split(dataset_root, split):
    image_dir = Path(dataset_root) / "images" / split
    label_dir = Path(dataset_root) / "labels" / split

    images = find_images(image_dir)

    image_rows = []
    box_rows = []

    for img_path in tqdm(images, desc=f"Analyzing {split}"):
        img = cv2.imread(str(img_path))
        if img is None:
            image_rows.append({
                "split": split,
                "image": img_path.name,
                "path": str(img_path),
                "status": "corrupt"
            })
            continue

        h, w = img.shape[:2]
        label_path = label_dir / f"{img_path.stem}.txt"
        boxes, label_status = read_yolo_label(label_path)

        image_rows.append({
            "split": split,
            "image": img_path.name,
            "label": label_path.name,
            "path": str(img_path),
            "width": w,
            "height": h,
            "aspect_ratio": w / h,
            "label_status": label_status,
            "num_boxes": len([b for b in boxes if "class_id" in b]),
            "status": "ok"
        })

        for b in boxes:
            if "class_id" not in b:
                box_rows.append({
                    "split": split,
                    "image": img_path.name,
                    "label": label_path.name,
                    "error": b.get("error")
                })
                continue

            box_rows.append({
                "split": split,
                "image": img_path.name,
                "label": label_path.name,
                "class_id": b["class_id"],
                "cx": b["cx"],
                "cy": b["cy"],
                "w": b["w"],
                "h": b["h"],
                "area": b["area"],
                "valid": b["valid"],
                "error": b["error"],
                "abs_box_width": b["w"] * w,
                "abs_box_height": b["h"] * h,
                "abs_box_area": b["area"] * w * h,
            })

    return pd.DataFrame(image_rows), pd.DataFrame(box_rows)


def plot_hist(series, title, xlabel, outpath, bins=40):
    series = series.dropna()
    if series.empty:
        return

    plt.figure(figsize=(8, 5))
    plt.hist(series, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_class_distribution(box_df, report_dir):
    if box_df.empty or "class_id" not in box_df.columns:
        return

    counts = box_df["class_id"].dropna().astype(int).value_counts().sort_index()

    plt.figure(figsize=(8, 5))
    plt.bar(counts.index.astype(str), counts.values)
    plt.title("Class Distribution")
    plt.xlabel("Class ID")
    plt.ylabel("Number of Boxes")
    plt.tight_layout()
    plt.savefig(report_dir / "class_distribution.png", dpi=200)
    plt.close()


def plot_center_heatmap(box_df, report_dir):
    valid = box_df.dropna(subset=["cx", "cy"])
    if valid.empty:
        return

    plt.figure(figsize=(6, 6))
    plt.hist2d(valid["cx"], valid["cy"], bins=30)
    plt.title("Bounding Box Center Heatmap")
    plt.xlabel("Normalized X Center")
    plt.ylabel("Normalized Y Center")
    plt.xlim(0, 1)
    plt.ylim(1, 0)
    plt.colorbar(label="Count")
    plt.tight_layout()
    plt.savefig(report_dir / "bbox_center_heatmap.png", dpi=200)
    plt.close()


def save_sample_overlays(dataset_root, image_df, report_dir, max_samples=30):
    out_dir = report_dir / "sample_overlays"
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = image_df[image_df["status"] == "ok"].head(max_samples)

    for _, row in samples.iterrows():
        img_path = Path(row["path"])
        split = row["split"]
        label_path = Path(dataset_root) / "labels" / split / f"{img_path.stem}.txt"

        img = cv2.imread(str(img_path))
        if img is None:
            continue

        h, w = img.shape[:2]
        boxes, _ = read_yolo_label(label_path)

        for b in boxes:
            if "class_id" not in b or not b.get("valid", False):
                continue

            cx, cy, bw, bh = b["cx"], b["cy"], b["w"], b["h"]
            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                img,
                str(int(b["class_id"])),
                (x1, max(y1 - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        cv2.imwrite(str(out_dir / f"{split}_{img_path.name}"), img)


def write_summary(image_df, box_df, report_dir):
    total_images = len(image_df)
    valid_images = int((image_df["status"] == "ok").sum())
    corrupt_images = int((image_df["status"] == "corrupt").sum())

    missing_labels = int((image_df["label_status"] == "missing").sum())
    empty_labels = int((image_df["label_status"] == "empty").sum())
    labeled_images = int((image_df["label_status"] == "ok").sum())

    total_boxes = len(box_df[box_df["class_id"].notna()]) if "class_id" in box_df.columns else 0
    invalid_boxes = int(box_df["error"].notna().sum()) if "error" in box_df.columns else 0

    summary = f"""
DATASET SUMMARY

Total images: {total_images}
Valid images: {valid_images}
Corrupt images: {corrupt_images}

Images with labels: {labeled_images}
Images with missing labels: {missing_labels}
Images with empty labels: {empty_labels}

Total bounding boxes: {total_boxes}
Invalid label rows: {invalid_boxes}

Splits:
{image_df.groupby("split").size().to_string()}

Images per label status:
{image_df["label_status"].value_counts().to_string()}

Boxes per class:
{box_df["class_id"].dropna().astype(int).value_counts().sort_index().to_string() if "class_id" in box_df.columns else "No boxes found"}

Image resolution summary:
{image_df[["width", "height", "aspect_ratio"]].describe().to_string()}

Bounding box summary:
{box_df[["w", "h", "area", "abs_box_width", "abs_box_height", "abs_box_area"]].describe().to_string() if total_boxes > 0 else "No boxes found"}
"""

    (report_dir / "summary.txt").write_text(summary)
    print(summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--report-dir", required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    image_dfs = []
    box_dfs = []

    for split in args.splits:
        image_df, box_df = analyze_split(dataset_root, split)
        image_dfs.append(image_df)
        box_dfs.append(box_df)

    image_df = pd.concat(image_dfs, ignore_index=True)
    box_df = pd.concat(box_dfs, ignore_index=True)

    image_df.to_csv(report_dir / "image_statistics.csv", index=False)
    box_df.to_csv(report_dir / "bbox_statistics.csv", index=False)

    write_summary(image_df, box_df, report_dir)

    plot_hist(image_df["width"], "Image Width Distribution", "Width", report_dir / "image_width_distribution.png")
    plot_hist(image_df["height"], "Image Height Distribution", "Height", report_dir / "image_height_distribution.png")
    plot_hist(image_df["aspect_ratio"], "Aspect Ratio Distribution", "Width / Height", report_dir / "aspect_ratio_distribution.png")

    if not box_df.empty:
        plot_hist(box_df["w"], "Normalized Box Width Distribution", "Box Width", report_dir / "bbox_width_distribution.png")
        plot_hist(box_df["h"], "Normalized Box Height Distribution", "Box Height", report_dir / "bbox_height_distribution.png")
        plot_hist(box_df["area"], "Normalized Box Area Distribution", "Box Area", report_dir / "bbox_area_distribution.png")
        plot_hist(box_df["abs_box_width"], "Absolute Box Width Distribution", "Pixels", report_dir / "bbox_abs_width_distribution.png")
        plot_hist(box_df["abs_box_height"], "Absolute Box Height Distribution", "Pixels", report_dir / "bbox_abs_height_distribution.png")

        plot_class_distribution(box_df, report_dir)
        plot_center_heatmap(box_df, report_dir)

    save_sample_overlays(dataset_root, image_df, report_dir)

    print(f"\nEDA complete. Report saved to: {report_dir}")


if __name__ == "__main__":
    main()