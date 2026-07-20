from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
YOLOV6_ROOT = PROJECT_ROOT / "external" / "YOLOv6"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLOv6 on a project dataset."
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT
        / "configs"
        / "datasets"
        / "kidney-stone-yolov6.yaml",
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=YOLOV6_ROOT / "configs" / "yolov6n_finetune.py",
    )

    parser.add_argument("--img-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=4)

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT
        / "experiments"
        / "kidney-stone-yolov6",
    )

    parser.add_argument(
        "--name",
        type=str,
        default="yolov6n_1024_baseline",
    )

    parser.add_argument(
        "--fuse-ab",
        action="store_true",
        help="Enable YOLOv6 anchor-based auxiliary training branch.",
    )

    parser.add_argument(
        "--check-data",
        action="store_true",
        help="Run YOLOv6 image and label checks.",
    )

    parser.add_argument(
        "--write-train-batch",
        action="store_true",
        help="Write one training batch per epoch to TensorBoard.",
    )

    return parser.parse_args()


def require_file(path: Path, description: str) -> Path:
    resolved = path.resolve()

    if not resolved.is_file():
        raise FileNotFoundError(
            f"{description} was not found:\n{resolved}"
        )

    return resolved


def main() -> None:
    args = parse_args()

    train_script = require_file(
        YOLOV6_ROOT / "tools" / "train.py",
        "YOLOv6 training script",
    )
    data_path = require_file(args.data, "Dataset YAML")
    config_path = require_file(args.config, "YOLOv6 configuration")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        str(train_script),
        "--data-path",
        str(data_path),
        "--conf-file",
        str(config_path),
        "--img-size",
        str(args.img_size),
        "--batch-size",
        str(args.batch_size),
        "--epochs",
        str(args.epochs),
        "--device",
        args.device,
        "--workers",
        str(args.workers),
        "--output-dir",
        str(args.output_dir.resolve()),
        "--name",
        args.name,
    ]

    if args.fuse_ab:
        command.append("--fuse_ab")

    if args.check_data:
        command.extend(["--check-images", "--check-labels"])

    if args.write_train_batch:
        command.append("--write_trainbatch_tb")

    environment = os.environ.copy()

    existing_pythonpath = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = (
        str(YOLOV6_ROOT)
        + (os.pathsep + existing_pythonpath if existing_pythonpath else "")
    )

    print("=" * 78)
    print("YOLOv6 TRAINING")
    print("=" * 78)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"YOLOv6 root: {YOLOV6_ROOT}")
    print(f"Dataset:     {data_path}")
    print(f"Config:      {config_path}")
    print(f"Output:      {args.output_dir.resolve() / args.name}")
    print()
    print("Command:")
    print(" ".join(f'"{part}"' if " " in part else part for part in command))
    print()

    # The project root is intentional. It makes the config path
    # weights/yolov6n.pt resolve to PROJECT_ROOT/weights/yolov6n.pt.
    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=environment,
        check=True,
    )


if __name__ == "__main__":
    main()