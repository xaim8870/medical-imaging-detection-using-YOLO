from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


BENCHMARK_PATH = Path("benchmarks/benchmark.csv")
OUT_DIR = Path("benchmarks/comparison_plots")


def bar_plot(df, metric):
    plt.figure(figsize=(8, 5))
    labels = df["model"] + "_" + df["variant"]
    plt.bar(labels, df[metric])
    plt.title(f"{metric} Comparison")
    plt.xlabel("Model")
    plt.ylabel(metric)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"{metric}_comparison.png", dpi=300)
    plt.close()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(BENCHMARK_PATH)

    metrics = [
        "precision",
        "recall",
        "mAP50",
        "mAP50_95",
        "training_time_hours",
    ]

    for metric in metrics:
        if metric in df.columns:
            bar_plot(df, metric)

    print(f"Benchmark plots saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()