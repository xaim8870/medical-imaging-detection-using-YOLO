from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
YOLOV6_ROOT = PROJECT_ROOT / "external" / "YOLOv6"
TRAIN_ENTRY = YOLOV6_ROOT / "tools" / "train.py"


@dataclass
class EpochMetrics:
    epoch: int
    learning_rate: float | None = None
    iou_loss: float | None = None
    dfl_loss: float | None = None
    cls_loss: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    validation_mean_iou: float | None = None
    best_f1_confidence: float | None = None
    map50: float | None = None
    map50_95: float | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a fixed 100-epoch YOLOv6 training job, evaluate every epoch, "
            "save every checkpoint, export per-epoch CSV metrics, and generate "
            "final PR curves and a confusion matrix."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "configs" / "datasets" / "kidney-stone-yolov6.yaml",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=YOLOV6_ROOT / "configs" / "yolov6n_kidney_ct.py",
    )
    parser.add_argument("--img-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "kidney-stone-yolov6",
    )
    parser.add_argument("--name", default="yolov6n_1024_full_100e")
    parser.add_argument(
        "--conf-thres",
        type=float,
        default=0.03,
        help="Confidence threshold used for validation PR metrics.",
    )
    parser.add_argument(
        "--nms-iou-thres",
        type=float,
        default=0.65,
        help="IoU threshold used by NMS during validation.",
    )
    parser.add_argument(
        "--match-iou-thres",
        type=float,
        default=0.50,
        help="IoU threshold used for final matched-IoU calculation.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing experiment directory with the same name.",
    )
    parser.add_argument(
        "--show-full-console",
        action="store_true",
        help=(
            "Print the complete raw YOLOv6 console output. By default, only "
            "concise training summaries are shown; the full output is still "
            "saved to training_console.log."
        ),
    )
    return parser.parse_args()


def require_file(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def prepare_experiment_dir(output_dir: Path, name: str, overwrite: bool) -> Path:
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    experiment_dir = output_dir / name

    if experiment_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Experiment directory already exists: {experiment_dir}\n"
                "Use a different --name or pass --overwrite."
            )
        shutil.rmtree(experiment_dir)

    return experiment_dir


def create_runtime_config(
    source_config: Path,
    destination: Path,
    img_size: int,
    batch_size: int,
    conf_thres: float,
    nms_iou_thres: float,
) -> None:
    original = source_config.read_text(encoding="utf-8")

    appended = f"""

# Added automatically by train_full_yolov6.py.
# Evaluate every epoch with the stable COCO metric path.
# Precision, recall, F1 and matched IoU are computed by the outer runner from
# each epoch's predictions.json. Curves and confusion matrix are generated once,
# after epoch 100.
eval_params = dict(
    batch_size={batch_size},
    img_size={img_size},
    conf_thres={conf_thres},
    iou_thres={nms_iou_thres},
    shrink_size={img_size},
    infer_on_rect=False,
    verbose=False,
    do_coco_metric=True,
    do_pr_metric=False,
    plot_curve=False,
    plot_confusion_matrix=False,
)
"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(original.rstrip() + appended, encoding="utf-8")


def strip_ansi(text: str) -> str:
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    return text.replace("\r", "\n")


def parse_float(value: str) -> float:
    return float(value.strip())


def update_metrics_from_line(
    raw_line: str,
    metrics: dict[int, EpochMetrics],
    epochs: int,
) -> None:
    line = strip_ansi(raw_line).strip()
    if not line:
        return

    # YOLOv6 progress line:
    #  2/99  0.000312  0.8842  0  1.177: 100%|...
    loss_match = re.search(
        rf"(?<!\d)(\d+)/{epochs - 1}\s+"
        r"([0-9.eE+-]+)\s+"
        r"([0-9.eE+-]+)\s+"
        r"([0-9.eE+-]+)\s+"
        r"([0-9.eE+-]+)(?:\s|:)",
        line,
    )
    if loss_match:
        epoch = int(loss_match.group(1))
        record = metrics.setdefault(epoch, EpochMetrics(epoch=epoch + 1))
        record.learning_rate = parse_float(loss_match.group(2))
        record.iou_loss = parse_float(loss_match.group(3))
        record.dfl_loss = parse_float(loss_match.group(4))
        record.cls_loss = parse_float(loss_match.group(5))
        return

    # PR metric summary:
    # all 123 325 0.62 0.51 0.56 0.47 0.16
    pr_match = re.search(
        r"^\s*all\s+\d+\s+\d+\s+"
        r"([0-9.eE+-]+)\s+"
        r"([0-9.eE+-]+)\s+"
        r"([0-9.eE+-]+)\s+"
        r"([0-9.eE+-]+)\s+"
        r"([0-9.eE+-]+)\s*$",
        line,
    )
    if pr_match:
        # The latest epoch record is the epoch currently being evaluated.
        if metrics:
            epoch = max(metrics)
            record = metrics[epoch]
            record.precision = parse_float(pr_match.group(1))
            record.recall = parse_float(pr_match.group(2))
            record.f1 = parse_float(pr_match.group(3))
            # PR mAP values are available, but COCO values below remain authoritative.
        return

    map_match = re.search(
        r"Epoch:\s*(\d+)\s*\|\s*"
        r"mAP@0\.5:\s*([0-9.eE+-]+)\s*\|\s*"
        r"mAP@0\.50:0\.95:\s*([0-9.eE+-]+)",
        line,
    )
    if map_match:
        zero_based_epoch = int(map_match.group(1))
        record = metrics.setdefault(
            zero_based_epoch,
            EpochMetrics(epoch=zero_based_epoch + 1),
        )
        record.map50 = parse_float(map_match.group(2))
        record.map50_95 = parse_float(map_match.group(3))


def write_metrics_csv(path: Path, metrics: dict[int, EpochMetrics]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "epoch",
        "learning_rate",
        "iou_loss",
        "dfl_loss",
        "cls_loss",
        "precision",
        "recall",
        "f1",
        "validation_mean_iou",
        "best_f1_confidence",
        "map50",
        "map50_95",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for epoch_index in sorted(metrics):
            writer.writerow(asdict(metrics[epoch_index]))


def xywh_to_xyxy(box: list[float]) -> tuple[float, float, float, float]:
    x, y, w, h = box
    return x, y, x + w, y + h


def box_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def resolve_annotation_path(data_yaml: Path) -> Path | None:
    with data_yaml.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    explicit = data.get("anno_path")
    if explicit:
        candidate = Path(explicit)
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate
        return candidate.resolve()

    val_path = data.get("val")
    if isinstance(val_path, list):
        val_path = val_path[0] if val_path else None
    if not val_path:
        return None

    val_dir = Path(val_path)
    if not val_dir.is_absolute():
        val_dir = (data_yaml.parent / val_dir).resolve()

    dataset_root = val_dir.parent.parent
    return dataset_root / "annotations" / f"instances_{val_dir.name}.json"


def compute_final_matched_iou(
    annotation_path: Path,
    predictions_path: Path,
    confidence_threshold: float,
    match_iou_threshold: float,
) -> dict[str, Any]:
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))

    gt_by_image: dict[Any, list[dict[str, Any]]] = {}
    for ann in annotations.get("annotations", []):
        gt_by_image.setdefault(ann["image_id"], []).append(ann)

    pred_by_image: dict[Any, list[dict[str, Any]]] = {}
    for pred in predictions:
        if float(pred.get("score", 0.0)) >= confidence_threshold:
            pred_by_image.setdefault(pred["image_id"], []).append(pred)

    matched_ious: list[float] = []
    true_positives = 0
    false_positives = 0
    false_negatives = 0

    all_image_ids = set(gt_by_image) | set(pred_by_image)
    for image_id in all_image_ids:
        ground_truths = gt_by_image.get(image_id, [])
        image_predictions = sorted(
            pred_by_image.get(image_id, []),
            key=lambda item: float(item.get("score", 0.0)),
            reverse=True,
        )

        unmatched_gt = set(range(len(ground_truths)))

        for pred in image_predictions:
            pred_box = xywh_to_xyxy([float(v) for v in pred["bbox"]])
            pred_category = pred.get("category_id")

            best_index: int | None = None
            best_iou = 0.0

            for gt_index in unmatched_gt:
                gt = ground_truths[gt_index]
                if gt.get("category_id") != pred_category:
                    continue

                current_iou = box_iou(
                    pred_box,
                    xywh_to_xyxy([float(v) for v in gt["bbox"]]),
                )
                if current_iou > best_iou:
                    best_iou = current_iou
                    best_index = gt_index

            if best_index is not None and best_iou >= match_iou_threshold:
                unmatched_gt.remove(best_index)
                matched_ious.append(best_iou)
                true_positives += 1
            else:
                false_positives += 1

        false_negatives += len(unmatched_gt)

    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "confidence_threshold": confidence_threshold,
        "match_iou_threshold": match_iou_threshold,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision_at_fixed_threshold": precision,
        "recall_at_fixed_threshold": recall,
        "f1_at_fixed_threshold": f1,
        "mean_matched_iou": (
            sum(matched_ious) / len(matched_ious) if matched_ious else 0.0
        ),
        "median_matched_iou": (
            sorted(matched_ious)[len(matched_ious) // 2]
            if matched_ious
            else 0.0
        ),
        "matched_detection_count": len(matched_ious),
    }


def evaluate_predictions_at_best_f1(
    annotation_path: Path,
    predictions_path: Path,
    match_iou_threshold: float,
) -> dict[str, Any]:
    """
    Compute validation precision, recall, F1 and mean matched IoU.

    Predictions are sorted by confidence. Each prediction is greedily matched
    to one unused ground-truth box of the same image and class. Metrics are
    reported at the confidence threshold that maximizes F1.
    """
    annotation_data = json.loads(annotation_path.read_text(encoding="utf-8"))
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))

    ground_truths: dict[tuple[Any, Any], list[dict[str, Any]]] = {}
    for annotation in annotation_data.get("annotations", []):
        key = (annotation["image_id"], annotation.get("category_id", 0))
        ground_truths.setdefault(key, []).append(annotation)

    total_ground_truths = sum(len(items) for items in ground_truths.values())
    matched_ground_truths: dict[tuple[Any, Any], set[int]] = {
        key: set() for key in ground_truths
    }

    ordered_predictions = sorted(
        predictions,
        key=lambda item: float(item.get("score", 0.0)),
        reverse=True,
    )

    true_positive_flags: list[int] = []
    false_positive_flags: list[int] = []
    prediction_scores: list[float] = []
    matched_ious_by_prediction: list[float] = []

    for prediction in ordered_predictions:
        key = (
            prediction["image_id"],
            prediction.get("category_id", 0),
        )
        prediction_box = xywh_to_xyxy(
            [float(value) for value in prediction["bbox"]]
        )

        best_gt_index: int | None = None
        best_iou = 0.0

        for gt_index, annotation in enumerate(ground_truths.get(key, [])):
            if gt_index in matched_ground_truths.get(key, set()):
                continue

            current_iou = box_iou(
                prediction_box,
                xywh_to_xyxy(
                    [float(value) for value in annotation["bbox"]]
                ),
            )
            if current_iou > best_iou:
                best_iou = current_iou
                best_gt_index = gt_index

        score = float(prediction.get("score", 0.0))
        prediction_scores.append(score)

        if (
            best_gt_index is not None
            and best_iou >= match_iou_threshold
        ):
            matched_ground_truths.setdefault(key, set()).add(best_gt_index)
            true_positive_flags.append(1)
            false_positive_flags.append(0)
            matched_ious_by_prediction.append(best_iou)
        else:
            true_positive_flags.append(0)
            false_positive_flags.append(1)
            matched_ious_by_prediction.append(0.0)

    if not ordered_predictions:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "validation_mean_iou": 0.0,
            "best_f1_confidence": 1.0,
            "true_positives": 0,
            "false_positives": 0,
            "false_negatives": total_ground_truths,
            "prediction_count": 0,
            "ground_truth_count": total_ground_truths,
        }

    cumulative_tp = 0
    cumulative_fp = 0
    best_index = 0
    best_f1 = -1.0
    best_precision = 0.0
    best_recall = 0.0

    for index, (tp_flag, fp_flag) in enumerate(
        zip(true_positive_flags, false_positive_flags)
    ):
        cumulative_tp += tp_flag
        cumulative_fp += fp_flag

        precision = (
            cumulative_tp / (cumulative_tp + cumulative_fp)
            if cumulative_tp + cumulative_fp
            else 0.0
        )
        recall = (
            cumulative_tp / total_ground_truths
            if total_ground_truths
            else 0.0
        )
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        if f1 > best_f1:
            best_f1 = f1
            best_index = index
            best_precision = precision
            best_recall = recall

    selected_tp = sum(true_positive_flags[: best_index + 1])
    selected_fp = sum(false_positive_flags[: best_index + 1])
    selected_fn = max(0, total_ground_truths - selected_tp)
    selected_ious = [
        iou
        for iou in matched_ious_by_prediction[: best_index + 1]
        if iou > 0.0
    ]

    return {
        "precision": best_precision,
        "recall": best_recall,
        "f1": max(0.0, best_f1),
        "validation_mean_iou": (
            sum(selected_ious) / len(selected_ious)
            if selected_ious
            else 0.0
        ),
        "best_f1_confidence": prediction_scores[best_index],
        "true_positives": selected_tp,
        "false_positives": selected_fp,
        "false_negatives": selected_fn,
        "prediction_count": len(ordered_predictions),
        "ground_truth_count": total_ground_truths,
    }


def enrich_epoch_validation_metrics(
    record: EpochMetrics,
    annotation_path: Path | None,
    predictions_path: Path,
    match_iou_threshold: float,
) -> dict[str, Any] | None:
    if (
        annotation_path is None
        or not annotation_path.is_file()
        or not predictions_path.is_file()
    ):
        return None

    result = evaluate_predictions_at_best_f1(
        annotation_path,
        predictions_path,
        match_iou_threshold,
    )
    record.precision = float(result["precision"])
    record.recall = float(result["recall"])
    record.f1 = float(result["f1"])
    record.validation_mean_iou = float(result["validation_mean_iou"])
    record.best_f1_confidence = float(result["best_f1_confidence"])
    return result


def save_final_confusion_matrix(
    output_path: Path,
    validation_metrics: dict[str, Any],
    class_name: str = "stone",
) -> None:
    """Save a one-class object-detection confusion matrix."""
    import matplotlib.pyplot as plt
    import numpy as np

    matrix = np.array(
        [
            [
                int(validation_metrics["true_positives"]),
                int(validation_metrics["false_positives"]),
            ],
            [
                int(validation_metrics["false_negatives"]),
                0,
            ],
        ],
        dtype=int,
    )

    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix)

    axis.set_xticks([0, 1], labels=[class_name, "background"])
    axis.set_yticks([0, 1], labels=[class_name, "background"])
    axis.set_xlabel("True class")
    axis.set_ylabel("Predicted class")
    axis.set_title("Validation confusion matrix")

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
            )

    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=250)
    plt.close(figure)


def print_log_tail(path: Path, lines: int = 100) -> None:
    """Print the useful end of the child-process log after a failure."""
    if not path.is_file():
        return

    try:
        content = path.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines()
    except OSError:
        return

    print("\n" + "=" * 80)
    print("YOLOv6 CHILD PROCESS ERROR — LOG TAIL")
    print("=" * 80)
    for line in content[-lines:]:
        print(strip_ansi(line))
    print("=" * 80)


def is_important_console_line(line: str) -> bool:
    """Return True only for concise, useful terminal messages."""
    normalized = strip_ansi(line).strip()
    if not normalized:
        return False

    important_patterns = (
        r"^YOLOv6 FULL TRAINING RUN$",
        r"^Training start",
        r"^Train: Final numbers of valid images:",
        r"^Val: Final numbers of valid images:",
        r"^Test: Final numbers of valid images:",
        r"^Epoch:\s*\d+\s*\|",
        r"^Results saved to ",
        r"^Training completed in ",
        r"^ERROR",
        r"^Traceback ",
        r"^RuntimeError:",
        r"^FileNotFoundError:",
        r"^ValueError:",
        r"^CUDA out of memory",
        r"^TRAINING COMPLETE$",
    )
    return any(re.search(pattern, normalized) for pattern in important_patterns)


def format_epoch_summary(record: EpochMetrics, epochs: int) -> str:
    def fmt(value: float | None, digits: int = 5) -> str:
        return "n/a" if value is None else f"{value:.{digits}f}"

    return (
        f"Epoch {record.epoch:03d}/{epochs} complete | "
        f"lr={fmt(record.learning_rate, 7)} | "
        f"IoU loss={fmt(record.iou_loss)} | "
        f"DFL={fmt(record.dfl_loss)} | "
        f"CLS={fmt(record.cls_loss)} | "
        f"P={fmt(record.precision, 4)} | "
        f"R={fmt(record.recall, 4)} | "
        f"F1={fmt(record.f1, 4)} | "
        f"val IoU={fmt(record.validation_mean_iou, 4)} | "
        f"best conf={fmt(record.best_f1_confidence, 4)} | "
        f"mAP50={fmt(record.map50, 4)} | "
        f"mAP50-95={fmt(record.map50_95, 4)}"
    )


def finish_live_line(live_state: dict[str, Any]) -> None:
    if live_state.get("active", False):
        sys.stdout.write("\n")
        sys.stdout.flush()
        live_state["active"] = False
        live_state["width"] = 0


def render_live_training_progress(
    normalized: str,
    metrics: dict[int, EpochMetrics],
    epochs: int,
    live_state: dict[str, Any],
) -> bool:
    """Render one clean, in-place batch progress line from YOLOv6 tqdm output."""
    progress_match = re.search(
        rf"(?<!\d)(\d+)/{epochs - 1}\s+"
        r"([0-9.eE+-]+)\s+"
        r"([0-9.eE+-]+)\s+"
        r"([0-9.eE+-]+)\s+"
        r"([0-9.eE+-]+).*?"
        r"(\d{1,3})%\|.*?\|\s*(\d+)/(\d+)",
        normalized,
    )
    if not progress_match:
        return False

    epoch_index = int(progress_match.group(1))
    percent = int(progress_match.group(6))
    batch_index = int(progress_match.group(7))
    total_batches = int(progress_match.group(8))

    # update_metrics_from_line() has already populated this record. Fall back to
    # values directly parsed from the progress line if needed.
    record = metrics.setdefault(epoch_index, EpochMetrics(epoch=epoch_index + 1))
    if record.learning_rate is None:
        record.learning_rate = parse_float(progress_match.group(2))
    if record.iou_loss is None:
        record.iou_loss = parse_float(progress_match.group(3))
    if record.dfl_loss is None:
        record.dfl_loss = parse_float(progress_match.group(4))
    if record.cls_loss is None:
        record.cls_loss = parse_float(progress_match.group(5))

    display = (
        f"Epoch {epoch_index + 1:03d}/{epochs} | "
        f"batch {batch_index:03d}/{total_batches} ({percent:3d}%) | "
        f"lr={record.learning_rate:.7f} | "
        f"IoU={record.iou_loss:.4f} | "
        f"DFL={record.dfl_loss:.4f} | "
        f"CLS={record.cls_loss:.4f}"
    )

    previous_width = int(live_state.get("width", 0))
    padding = " " * max(0, previous_width - len(display))
    sys.stdout.write("\r" + display + padding)
    sys.stdout.flush()

    live_state["active"] = True
    live_state["width"] = len(display)
    live_state["epoch"] = epoch_index

    if percent >= 100 or batch_index >= total_batches:
        finish_live_line(live_state)

    return True


def print_quiet_progress(
    logical_line: str,
    metrics: dict[int, EpochMetrics],
    printed_epochs: set[int],
    epochs: int,
    live_state: dict[str, Any],
) -> None:
    """Print a compact live batch bar plus one metrics line per completed epoch."""
    normalized = strip_ansi(logical_line).strip()
    if not normalized:
        return

    if render_live_training_progress(normalized, metrics, epochs, live_state):
        return

    # Print one message when validation starts, rather than its full tqdm output.
    if "Inferencing model in" in normalized:
        epoch_index = max(metrics) if metrics else -1
        if live_state.get("evaluation_epoch") != epoch_index:
            finish_live_line(live_state)
            print(f"Epoch {epoch_index + 1:03d}/{epochs} | evaluating validation set...", flush=True)
            live_state["evaluation_epoch"] = epoch_index
        return

    map_match = re.search(
        r"Epoch:\s*(\d+)\s*\|\s*"
        r"mAP@0\.5:\s*([0-9.eE+-]+)\s*\|\s*"
        r"mAP@0\.50:0\.95:\s*([0-9.eE+-]+)",
        normalized,
    )
    if map_match:
        finish_live_line(live_state)
        epoch_index = int(map_match.group(1))
        if epoch_index in metrics and epoch_index not in printed_epochs:
            print(format_epoch_summary(metrics[epoch_index], epochs), flush=True)
            printed_epochs.add(epoch_index)
        return

    if is_important_console_line(normalized):
        finish_live_line(live_state)
        print(normalized, flush=True)

def main() -> None:
    args = parse_args()

    if args.epochs != 100:
        raise ValueError(
            "This runner is intended for the requested fixed 100-epoch run. "
            "Use --epochs 100."
        )

    data_path = require_file(args.data, "Dataset YAML")
    config_path = require_file(args.config, "YOLOv6 config")
    require_file(TRAIN_ENTRY, "YOLOv6 training entry point")

    experiment_dir = prepare_experiment_dir(
        args.output_dir,
        args.name,
        args.overwrite,
    )
    runtime_config = (
        args.output_dir.expanduser().resolve()
        / f".{args.name}_runtime_config.py"
    )
    create_runtime_config(
        config_path,
        runtime_config,
        args.img_size,
        args.batch_size,
        args.conf_thres,
        args.nms_iou_thres,
    )

    temp_csv_path = args.output_dir.expanduser().resolve() / f".{args.name}_metrics.csv"
    temp_log_path = args.output_dir.expanduser().resolve() / f".{args.name}_training.log"
    csv_path = experiment_dir / "metrics_100_epochs.csv"
    log_path = experiment_dir / "training_console.log"
    final_metrics_path = experiment_dir / "final_metrics.json"

    command = [
        sys.executable,
        "-u",
        str(TRAIN_ENTRY),
        "--data-path",
        str(data_path),
        "--conf-file",
        str(runtime_config),
        "--img-size",
        str(args.img_size),
        "--batch-size",
        str(args.batch_size),
        "--epochs",
        str(args.epochs),
        "--device",
        str(args.device),
        "--workers",
        str(args.workers),
        "--eval-interval",
        "1",
        "--heavy-eval-range",
        str(args.epochs),
        "--save_ckpt_on_last_n_epoch",
        str(args.epochs),
        "--output-dir",
        str(args.output_dir.expanduser().resolve()),
        "--name",
        args.name,
        "--check-images",
        "--check-labels",
    ]

    print("=" * 80)
    print("YOLOv6 FULL TRAINING RUN")
    print("=" * 80)
    print(f"Experiment: {experiment_dir}")
    print(f"Epochs: {args.epochs} (fixed; no early stopping)")
    print(f"CSV: {csv_path}")
    print("Evaluation: every epoch")
    print("Checkpoint saving: every epoch")
    print("Per-epoch P/R/F1/validation IoU: computed from predictions")
    print("Final confusion matrix: enabled")
    print("Console mode: full" if args.show_full_console else "Console mode: concise")
    if args.show_full_console:
        print("\nCommand:")
        print(" ".join(f'"{part}"' if " " in part else part for part in command))
    print("=" * 80)
    print("Preparing datasets; live batch progress will appear when epoch 1 starts...", flush=True)

    metrics: dict[int, EpochMetrics] = {}
    printed_epochs: set[int] = set()
    live_state: dict[str, Any] = {"active": False, "width": 0}

    annotation_path = resolve_annotation_path(data_path)
    predictions_path = experiment_dir / "predictions.json"
    latest_validation_details: dict[str, Any] | None = None

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    # Suppress known non-actionable warnings in the parent and worker processes.
    warning_filters = [
        "ignore:pkg_resources is deprecated as an API.*:UserWarning",
        r"ignore:torch\.cuda\.amp\.autocast.*:FutureWarning",
        r"ignore:You are using `torch\.load` with `weights_only=False`.*:FutureWarning",
    ]
    existing_warning_filter = env.get("PYTHONWARNINGS", "").strip()
    if existing_warning_filter:
        warning_filters.append(existing_warning_filter)
    env["PYTHONWARNINGS"] = ",".join(warning_filters)

    with temp_log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            command,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )

        assert process.stdout is not None

        try:
            for raw_line in process.stdout:
                # Always preserve the complete output in the log file.
                log_handle.write(raw_line)
                log_handle.flush()

                if args.show_full_console:
                    print(raw_line, end="", flush=True)

                for logical_line in strip_ansi(raw_line).splitlines():
                    update_metrics_from_line(
                        logical_line,
                        metrics,
                        args.epochs,
                    )

                    epoch_result_match = re.search(
                        r"Epoch:\s*(\d+)\s*\|\s*"
                        r"mAP@0\.5:\s*([0-9.eE+-]+)\s*\|\s*"
                        r"mAP@0\.50:0\.95:\s*([0-9.eE+-]+)",
                        strip_ansi(logical_line).strip(),
                    )
                    if epoch_result_match:
                        epoch_index = int(epoch_result_match.group(1))
                        epoch_record = metrics.get(epoch_index)
                        if epoch_record is not None:
                            latest_validation_details = (
                                enrich_epoch_validation_metrics(
                                    epoch_record,
                                    annotation_path,
                                    predictions_path,
                                    args.match_iou_thres,
                                )
                            )

                    if not args.show_full_console:
                        print_quiet_progress(
                            logical_line,
                            metrics,
                            printed_epochs,
                            args.epochs,
                            live_state,
                        )

                # Continuously update the CSV, so completed epochs survive interruption.
                write_metrics_csv(temp_csv_path, metrics)
        except KeyboardInterrupt:
            finish_live_line(live_state)
            process.terminate()
            process.wait()
            write_metrics_csv(temp_csv_path, metrics)
            raise
        finally:
            if process.stdout:
                process.stdout.close()

        return_code = process.wait()

    finish_live_line(live_state)
    write_metrics_csv(temp_csv_path, metrics)

    if return_code != 0:
        print_log_tail(temp_log_path)
        raise RuntimeError(
            f"YOLOv6 training failed with exit code {return_code}. "
            f"See: {temp_log_path}"
        )

    if not experiment_dir.is_dir():
        raise RuntimeError(
            f"Training completed but the expected experiment directory was not created: "
            f"{experiment_dir}"
        )

    shutil.move(str(temp_csv_path), str(csv_path))
    shutil.move(str(temp_log_path), str(log_path))

    final_summary: dict[str, Any] = {
        "epochs_requested": args.epochs,
        "epochs_recorded": len(metrics),
        "completed_all_epochs": len(metrics) == args.epochs,
        "metrics_csv": str(csv_path),
        "training_log": str(log_path),
        "experiment_dir": str(experiment_dir),
        "weights_dir": str(experiment_dir / "weights"),
        "confusion_matrix_expected": str(
            experiment_dir / "confusion_matrix.png"
        ),
    }

    if metrics:
        last_record = metrics[max(metrics)]
        final_summary["last_epoch_metrics"] = asdict(last_record)

    if (
        annotation_path is not None
        and annotation_path.is_file()
        and predictions_path.is_file()
    ):
        final_summary["fixed_threshold_metrics"] = compute_final_matched_iou(
            annotation_path,
            predictions_path,
            args.conf_thres,
            args.match_iou_thres,
        )
        final_summary["annotation_path"] = str(annotation_path)
        final_summary["predictions_path"] = str(predictions_path)
    else:
        final_summary["fixed_threshold_metrics_warning"] = (
            "Final matched IoU could not be computed because the annotation "
            "JSON or predictions.json was not found."
        )
        final_summary["resolved_annotation_path"] = (
            str(annotation_path) if annotation_path else None
        )
        final_summary["predictions_path"] = str(predictions_path)

    confusion_matrix_path = experiment_dir / "confusion_matrix.png"
    if latest_validation_details is not None:
        save_final_confusion_matrix(
            confusion_matrix_path,
            latest_validation_details,
            class_name="stone",
        )
        final_summary["confusion_matrix"] = str(confusion_matrix_path)

    final_metrics_path.write_text(
        json.dumps(final_summary, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"Per-epoch CSV: {csv_path}")
    print(f"Final metrics: {final_metrics_path}")
    print(f"Console log: {log_path}")
    print(f"Checkpoints: {experiment_dir / 'weights'}")
    print(f"Plots: {experiment_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()