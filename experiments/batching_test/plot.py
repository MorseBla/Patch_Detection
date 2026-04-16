import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Config
# ============================================================

SUMMARY_CSV = "./patch_batch_timing_results/patch_vs_batch_summary.csv"
OUTPUT_DIR = "./patch_batch_timing_results/plots"

# Error bar source column from summary CSV
ERROR_COL = "std_ms"

# Bar order for plotting
TEST_ORDER = [
    ("full_frame", 1,  "Full"),
    ("patch_group", 4, "P-4"),
    ("patch_group", 16, "P-16"),
    ("patch_group", 64, "P-64"),
    ("batch", 4, "B-4"),
    ("batch", 16, "B-16"),
    ("batch", 64, "B-64"),
]


# ============================================================
# Helpers
# ============================================================

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_summary(csv_path):
    df = pd.read_csv(csv_path)
    required_cols = {
        "model", "test_type", "patch_count",
        "mean_ms", "std_ms", "p50_ms", "p90_ms", "p95_ms", "p99_ms"
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in summary CSV: {missing}")
    return df


def get_value(df, model, test_type, patch_count, value_col):
    row = df[
        (df["model"] == model) &
        (df["test_type"] == test_type) &
        (df["patch_count"] == patch_count)
    ]
    if len(row) == 0:
        return np.nan
    return float(row.iloc[0][value_col])


def build_plot_arrays(df, model, error_col="std_ms"):
    labels = []
    means = []
    errs = []

    for test_type, patch_count, label in TEST_ORDER:
        labels.append(label)
        means.append(get_value(df, model, test_type, patch_count, "mean_ms"))
        errs.append(get_value(df, model, test_type, patch_count, error_col))

    return labels, np.array(means, dtype=float), np.array(errs, dtype=float)


# ============================================================
# Plotting
# ============================================================

def plot_model_bar(df, model, output_dir, error_col="std_ms"):
    labels, means, errs = build_plot_arrays(df, model, error_col=error_col)

    x = np.arange(len(labels))

    plt.figure(figsize=(10, 6))
    plt.bar(x, means, yerr=errs, capsize=5)
    plt.xticks(x, labels)
    plt.ylabel("Latency (ms)")
    plt.xlabel("Inference Method")
    plt.title(f"{model}: Patching vs Batching Timing Analysis")
    plt.tight_layout()

    out_path = os.path.join(output_dir, f"{model}_bar_with_error.png")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"Saved: {out_path}")


def plot_all_models_grouped(df, output_dir, error_col="std_ms"):
    models = sorted(df["model"].unique())
    labels = [x[2] for x in TEST_ORDER]
    x = np.arange(len(labels))

    width = 0.8 / max(len(models), 1)

    plt.figure(figsize=(12, 7))

    for i, model in enumerate(models):
        _, means, errs = build_plot_arrays(df, model, error_col=error_col)
        xpos = x + (i - (len(models) - 1) / 2) * width
        plt.bar(xpos, means, width=width, yerr=errs, capsize=4, label=model)

    plt.xticks(x, labels)
    plt.ylabel("Latency (ms)")
    plt.xlabel("Inference Method")
    plt.title("Patching vs Batching Timing Across Models")
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(output_dir, "all_models_grouped_bar_with_error.png")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"Saved: {out_path}")


def plot_speedup_vs_full(df, output_dir, error_col="std_ms"):
    """
    Optional extra plot:
    speedup = full_frame_mean / method_mean
    Error bars are approximate, scaled from method std only.
    """
    models = sorted(df["model"].unique())
    labels = [x[2] for x in TEST_ORDER[1:]]  # exclude Full itself
    x = np.arange(len(labels))
    width = 0.8 / max(len(models), 1)

    plt.figure(figsize=(12, 7))

    for i, model in enumerate(models):
        full_mean = get_value(df, model, "full_frame", 1, "mean_ms")

        speedups = []
        speedup_errs = []

        for test_type, patch_count, _ in TEST_ORDER[1:]:
            mean_val = get_value(df, model, test_type, patch_count, "mean_ms")
            err_val = get_value(df, model, test_type, patch_count, error_col)

            if np.isnan(mean_val) or mean_val <= 0 or np.isnan(full_mean) or full_mean <= 0:
                speedups.append(np.nan)
                speedup_errs.append(np.nan)
            else:
                s = full_mean / mean_val
                e = abs(full_mean / (mean_val ** 2)) * err_val
                speedups.append(s)
                speedup_errs.append(e)

        xpos = x + (i - (len(models) - 1) / 2) * width
        plt.bar(xpos, speedups, width=width, yerr=speedup_errs, capsize=4, label=model)

    plt.xticks(x, labels)
    plt.ylabel("Speedup vs Full Frame (x)")
    plt.xlabel("Inference Method")
    plt.title("Speedup Relative to Full-Frame Inference")
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(output_dir, "speedup_vs_full_with_error.png")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"Saved: {out_path}")


# ============================================================
# Main
# ============================================================

def main():
    ensure_dir(OUTPUT_DIR)

    df = load_summary(SUMMARY_CSV)
    models = sorted(df["model"].unique())

    print("Models found:", models)
    print("Using error bars from:", ERROR_COL)

    for model in models:
        plot_model_bar(df, model, OUTPUT_DIR, error_col=ERROR_COL)

    plot_all_models_grouped(df, OUTPUT_DIR, error_col=ERROR_COL)
    plot_speedup_vs_full(df, OUTPUT_DIR, error_col=ERROR_COL)


if __name__ == "__main__":
    main()
