from pathlib import Path
import argparse
import shutil
import cv2
from tqdm import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def find_images(path):
    return sorted([p for p in Path(path).rglob("*") if p.suffix.lower() in IMG_EXTS])


def apply_clahe_rgb(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def apply_sharpen(img):
    blurred = cv2.GaussianBlur(img, (0, 0), 1.0)
    return cv2.addWeighted(img, 1.5, blurred, -0.5, 0)


def preprocess_image(img, variant):
    if variant == "baseline":
        return img

    if variant == "clahe":
        return apply_clahe_rgb(img)

    if variant == "clahe_sharpen":
        img = apply_clahe_rgb(img)
        return apply_sharpen(img)

    raise ValueError(f"Unknown variant: {variant}")


def copy_labels(src_label_dir, dst_label_dir):
    dst_label_dir.mkdir(parents=True, exist_ok=True)

    for label_path in src_label_dir.glob("*.txt"):
        shutil.copy2(label_path, dst_label_dir / label_path.name)


def preprocess_split(raw_root, out_root, split, variant):
    src_img_dir = raw_root / "images" / split
    src_lbl_dir = raw_root / "labels" / split

    dst_img_dir = out_root / "images" / split
    dst_lbl_dir = out_root / "labels" / split

    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    images = find_images(src_img_dir)

    corrupt = 0
    processed = 0

    for img_path in tqdm(images, desc=f"{variant} | {split}"):
        img = cv2.imread(str(img_path))

        if img is None:
            corrupt += 1
            continue

        img = preprocess_image(img, variant)

        out_path = dst_img_dir / img_path.name
        cv2.imwrite(str(out_path), img)

        label_path = src_lbl_dir / f"{img_path.stem}.txt"
        out_label_path = dst_lbl_dir / f"{img_path.stem}.txt"

        if label_path.exists():
            shutil.copy2(label_path, out_label_path)
        else:
            out_label_path.touch()

        processed += 1

    return processed, corrupt


def write_yaml(out_root, yaml_path):
    yaml_path.parent.mkdir(parents=True, exist_ok=True)

    content = f"""path: {out_root.as_posix()}
train: images/train
val: images/val

nc: 1
names:
  0: tuberculosis_bacillus
"""

    yaml_path.write_text(content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", default="data/raw/tuborclosis")
    parser.add_argument("--out-root", default="data/processed/tuberculosis_baseline")
    parser.add_argument(
        "--variant",
        choices=["baseline", "clahe", "clahe_sharpen"],
        default="baseline"
    )
    parser.add_argument("--yaml-path", default="configs/datasets/tuberculosis_baseline.yaml")
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    yaml_path = Path(args.yaml_path)

    print(f"Raw root: {raw_root}")
    print(f"Output root: {out_root}")
    print(f"Variant: {args.variant}")

    total_processed = 0
    total_corrupt = 0

    for split in ["train", "val"]:
        processed, corrupt = preprocess_split(raw_root, out_root, split, args.variant)
        total_processed += processed
        total_corrupt += corrupt

    write_yaml(out_root, yaml_path)

    print("\nPreprocessing complete")
    print(f"Processed images: {total_processed}")
    print(f"Corrupt images skipped: {total_corrupt}")
    print(f"Dataset YAML created: {yaml_path}")


if __name__ == "__main__":
    main()