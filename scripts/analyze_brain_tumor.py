import json
import math
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm


RAW_DIR = Path("data/raw/brain_tumor")
MASK_RCNN_DIR = RAW_DIR / "Br35H-Mask-RCNN"
REPORT_DIR = Path("reports/brain_tumor_eda")

ANNOTATION_FILES = {
    "all": MASK_RCNN_DIR / "annotations_all.json",
    "train": MASK_RCNN_DIR / "TRAIN" / "annotations_train.json",
    "val": MASK_RCNN_DIR / "VAL" / "annotations_val.json",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def ensure_dirs():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)


def find_images(root: Path):
    return [p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS]


def load_json(path: Path):
    if not path.exists():
        print(f"[WARN] Missing annotation file: {path}")
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def shape_to_bbox(shape):
    name = shape.get("name")

    if name == "polygon":
        xs = shape.get("all_points_x", [])
        ys = shape.get("all_points_y", [])
        if not xs or not ys:
            return None
        return min(xs), min(ys), max(xs), max(ys), "polygon"

    if name == "ellipse":
        cx = shape.get("cx")
        cy = shape.get("cy")
        rx = shape.get("rx")
        ry = shape.get("ry")
        if None in [cx, cy, rx, ry]:
            return None
        return cx - rx, cy - ry, cx + rx, cy + ry, "ellipse"

    return None


def build_image_index():
    images = find_images(RAW_DIR)
    index = {}

    for p in images:
        index[p.name] = p

    return images, index


def analyze_images(images):
    rows = []

    for img_path in tqdm(images, desc="Analyzing images"):
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)

        if img is None:
            rows.append({
                "path": str(img_path),
                "filename": img_path.name,
                "status": "corrupt",
            })
            continue

        h, w = img.shape[:2]

        if len(img.shape) == 2:
            channels = 1
            gray = img
        else:
            channels = img.shape[2]
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        rows.append({
            "path": str(img_path),
            "filename": img_path.name,
            "folder": img_path.parent.name,
            "width": w,
            "height": h,
            "channels": channels,
            "aspect_ratio": round(w / h, 4),
            "mean_intensity": float(np.mean(gray)),
            "std_intensity": float(np.std(gray)),
            "status": "ok",
        })

    df = pd.DataFrame(rows)
    df.to_csv(REPORT_DIR / "image_statistics.csv", index=False)
    return df


def analyze_annotations(annotation_data, image_index):
    rows = []

    for key, item in annotation_data.items():
        filename = item.get("filename")
        regions = item.get("regions", [])

        image_path = image_index.get(filename)
        image_width = None
        image_height = None

        if image_path and image_path.exists():
            img = cv2.imread(str(image_path))
            if img is not None:
                image_height, image_width = img.shape[:2]

        for region_id, region in enumerate(regions):
            shape = region.get("shape_attributes", {})
            bbox = shape_to_bbox(shape)

            if bbox is None:
                continue

            xmin, ymin, xmax, ymax, shape_type = bbox
            box_w = xmax - xmin
            box_h = ymax - ymin
            box_area = box_w * box_h

            if image_width and image_height:
                rel_area = box_area / (image_width * image_height)
                cx_norm = ((xmin + xmax) / 2) / image_width
                cy_norm = ((ymin + ymax) / 2) / image_height
                w_norm = box_w / image_width
                h_norm = box_h / image_height
            else:
                rel_area = None
                cx_norm = None
                cy_norm = None
                w_norm = None
                h_norm = None

            rows.append({
                "filename": filename,
                "region_id": region_id,
                "shape_type": shape_type,
                "xmin": xmin,
                "ymin": ymin,
                "xmax": xmax,
                "ymax": ymax,
                "box_width": box_w,
                "box_height": box_h,
                "box_area": box_area,
                "image_width": image_width,
                "image_height": image_height,
                "relative_area": rel_area,
                "cx_norm": cx_norm,
                "cy_norm": cy_norm,
                "w_norm": w_norm,
                "h_norm": h_norm,
            })

    df = pd.DataFrame(rows)
    df.to_csv(REPORT_DIR / "annotation_statistics.csv", index=False)
    return df


def save_basic_summary(image_df, ann_df):
    total_images = len(image_df)
    ok_images = int((image_df["status"] == "ok").sum())
    corrupt_images = int((image_df["status"] == "corrupt").sum())

    annotated_images = ann_df["filename"].nunique() if not ann_df.empty else 0
    total_boxes = len(ann_df)

    boxes_per_image = ann_df.groupby("filename").size() if not ann_df.empty else pd.Series(dtype=int)

    summary = {
        "total_images_found": total_images,
        "valid_images": ok_images,
        "corrupt_images": corrupt_images,
        "annotated_images": int(annotated_images),
        "total_tumor_regions": int(total_boxes),
        "avg_regions_per_annotated_image": float(boxes_per_image.mean()) if len(boxes_per_image) else 0,
        "max_regions_in_one_image": int(boxes_per_image.max()) if len(boxes_per_image) else 0,
    }

    with open(REPORT_DIR / "summary.txt", "w", encoding="utf-8") as f:
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")

    print("\n===== DATASET SUMMARY =====")
    for k, v in summary.items():
        print(f"{k}: {v}")


def plot_hist(series, title, xlabel, output_name, bins=40):
    series = series.dropna()

    if series.empty:
        return

    plt.figure(figsize=(8, 5))
    plt.hist(series, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / output_name, dpi=200)
    plt.close()


def generate_plots(image_df, ann_df):
    valid = image_df[image_df["status"] == "ok"]

    plot_hist(valid["width"], "Image Width Distribution", "Width", "image_width_distribution.png")
    plot_hist(valid["height"], "Image Height Distribution", "Height", "image_height_distribution.png")
    plot_hist(valid["aspect_ratio"], "Aspect Ratio Distribution", "Width / Height", "aspect_ratio_distribution.png")
    plot_hist(valid["mean_intensity"], "Mean Intensity Distribution", "Mean Intensity", "mean_intensity_distribution.png")
    plot_hist(valid["std_intensity"], "Intensity Std Distribution", "Std Intensity", "std_intensity_distribution.png")

    if not ann_df.empty:
        plot_hist(ann_df["box_width"], "Tumor Box Width Distribution", "Box Width", "bbox_width_distribution.png")
        plot_hist(ann_df["box_height"], "Tumor Box Height Distribution", "Box Height", "bbox_height_distribution.png")
        plot_hist(ann_df["relative_area"], "Tumor Relative Area Distribution", "Box Area / Image Area", "bbox_relative_area_distribution.png")

        plt.figure(figsize=(6, 6))
        plt.scatter(ann_df["cx_norm"], ann_df["cy_norm"], alpha=0.4, s=10)
        plt.title("Tumor Center Location Scatter")
        plt.xlabel("Normalized X Center")
        plt.ylabel("Normalized Y Center")
        plt.xlim(0, 1)
        plt.ylim(1, 0)
        plt.tight_layout()
        plt.savefig(REPORT_DIR / "tumor_center_scatter.png", dpi=200)
        plt.close()

        plt.figure(figsize=(6, 6))
        plt.hist2d(ann_df["cx_norm"], ann_df["cy_norm"], bins=30)
        plt.title("Tumor Center Heatmap")
        plt.xlabel("Normalized X Center")
        plt.ylabel("Normalized Y Center")
        plt.xlim(0, 1)
        plt.ylim(1, 0)
        plt.colorbar(label="Count")
        plt.tight_layout()
        plt.savefig(REPORT_DIR / "tumor_center_heatmap.png", dpi=200)
        plt.close()


def save_sample_overlays(ann_df, image_index, max_samples=25):
    output_dir = REPORT_DIR / "sample_overlays"
    output_dir.mkdir(parents=True, exist_ok=True)

    if ann_df.empty:
        return

    filenames = ann_df["filename"].drop_duplicates().head(max_samples)

    for filename in filenames:
        image_path = image_index.get(filename)

        if not image_path:
            continue

        img = cv2.imread(str(image_path))
        if img is None:
            continue

        rows = ann_df[ann_df["filename"] == filename]

        for _, row in rows.iterrows():
            xmin = int(row["xmin"])
            ymin = int(row["ymin"])
            xmax = int(row["xmax"])
            ymax = int(row["ymax"])

            cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)

        cv2.imwrite(str(output_dir / filename), img)


def main():
    ensure_dirs()

    print("[INFO] Building image index...")
    images, image_index = build_image_index()

    print("[INFO] Loading annotations...")
    annotation_data = load_json(ANNOTATION_FILES["all"])

    print("[INFO] Running image analysis...")
    image_df = analyze_images(images)

    print("[INFO] Running annotation analysis...")
    ann_df = analyze_annotations(annotation_data, image_index)

    print("[INFO] Saving summary...")
    save_basic_summary(image_df, ann_df)

    print("[INFO] Generating plots...")
    generate_plots(image_df, ann_df)

    print("[INFO] Saving sample overlays...")
    save_sample_overlays(ann_df, image_index)

    print(f"\nDone. EDA report saved to: {REPORT_DIR}")


if __name__ == "__main__":
    main()