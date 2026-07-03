from pathlib import Path
import argparse
import shutil
import re
import pandas as pd


IMPORTANT_FILES = [
    "results.png",
    "confusion_matrix.png",
    "F1_curve.png",
    "P_curve.png",
    "R_curve.png",
    "PR_curve.png",
    "labels.jpg",
    "labels_correlogram.jpg",
    "results.csv",
    "opt.yaml",
    "hyp.yaml",
]


def parse_training_time(run_dir: Path):
    # YOLOv5 does not always store total time cleanly in CSV.
    # For now we record manually later if needed.
    return None


def parse_model_summary(run_dir: Path):
    params = None
    gflops = None

    # Optional: parse train log if you saved terminal output later
    return params, gflops


def get_best_metrics(results_csv: Path):
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]

    map_col = "metrics/mAP_0.5:0.95"
    if map_col not in df.columns:
        raise ValueError(f"Column not found in {results_csv}: {map_col}")

    best_idx = df[map_col].idxmax()
    best = df.loc[best_idx]

    return {
        "best_epoch": int(best["epoch"]) if "epoch" in df.columns else int(best_idx),
        "precision": float(best.get("metrics/precision", 0)),
        "recall": float(best.get("metrics/recall", 0)),
        "mAP50": float(best.get("metrics/mAP_0.5", 0)),
        "mAP50_95": float(best.get("metrics/mAP_0.5:0.95", 0)),
        "box_loss": float(best.get("train/box_loss", 0)),
        "obj_loss": float(best.get("train/obj_loss", 0)),
        "cls_loss": float(best.get("train/cls_loss", 0)),
    }


def copy_artifacts(run_dir: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    copied = []

    for filename in IMPORTANT_FILES:
        src = run_dir / filename
        if src.exists():
            dst = output_dir / filename
            shutil.copy2(src, dst)
            copied.append(filename)

    weights_dir = run_dir / "weights"
    if weights_dir.exists():
        weights_out = output_dir / "weights"
        weights_out.mkdir(exist_ok=True)

        for weight_name in ["best.pt", "last.pt"]:
            src = weights_dir / weight_name
            if src.exists():
                shutil.copy2(src, weights_out / weight_name)
                copied.append(f"weights/{weight_name}")

    return copied


def update_benchmark(row, benchmark_path: Path):
    benchmark_path.parent.mkdir(parents=True, exist_ok=True)

    if benchmark_path.exists():
        df = pd.read_csv(benchmark_path)

        # Remove duplicate same dataset/model/variant row
        mask = ~(
            (df["dataset"] == row["dataset"]) &
            (df["model"] == row["model"]) &
            (df["variant"] == row["variant"])
        )
        df = df[mask]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])

    df = df.sort_values(["dataset", "model", "variant"])
    df.to_csv(benchmark_path, index=False)

    markdown_path = benchmark_path.with_suffix(".md")
    df.to_markdown(markdown_path, index=False)

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--run", required=True)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--training-time-hours", type=float, default=None)
    args = parser.parse_args()

    run_dir = Path(args.run)

    if not run_dir.exists():
        raise FileNotFoundError(f"Run folder not found: {run_dir}")

    results_csv = run_dir / "results.csv"

    if not results_csv.exists():
        raise FileNotFoundError(f"results.csv not found in: {run_dir}")

    metrics = get_best_metrics(results_csv)

    curated_dir = Path("results") / args.dataset / args.model / args.variant
    copied = copy_artifacts(run_dir, curated_dir)

    best_weight = run_dir / "weights" / "best.pt"

    row = {
        "dataset": args.dataset,
        "model": args.model,
        "variant": args.variant,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "epochs": args.epochs,
        "best_epoch": metrics["best_epoch"],
        "precision": round(metrics["precision"], 4),
        "recall": round(metrics["recall"], 4),
        "mAP50": round(metrics["mAP50"], 4),
        "mAP50_95": round(metrics["mAP50_95"], 4),
        "box_loss": round(metrics["box_loss"], 4),
        "obj_loss": round(metrics["obj_loss"], 4),
        "cls_loss": round(metrics["cls_loss"], 4),
        "training_time_hours": args.training_time_hours,
        "run_dir": str(run_dir),
        "best_weight": str(best_weight) if best_weight.exists() else "",
        "curated_dir": str(curated_dir),
    }

    benchmark_path = Path("benchmarks") / "benchmark.csv"
    df = update_benchmark(row, benchmark_path)

    print("\nCollected results successfully.")
    print(f"Curated results saved to: {curated_dir}")
    print(f"Benchmark CSV saved to: {benchmark_path}")
    print(f"Copied files: {copied}")
    print("\nCurrent benchmark table:")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()