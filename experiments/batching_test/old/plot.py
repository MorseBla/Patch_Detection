import pandas as pd
import matplotlib.pyplot as plt


CSV_PATH = "patching_vs_batching_16patches_results.csv"


def main():
    df = pd.read_csv(CSV_PATH)

    # Clean model names a bit for plotting
    df["model_label"] = df["model"].str.replace(".pt", "", regex=False).str.replace("../", "", regex=False)
    #df["model_label"] = df["model"].str.replace(".pt", "", regex=False)

    # -----------------------------
    # Plot 1: Mean latency by model
    # -----------------------------
    x = range(len(df))
    width = 0.35

    plt.figure(figsize=(10, 6))
    plt.bar(
        [i - width / 2 for i in x],
        df["group_mode_mean_ms"],
        width=width,
        label="Patch mode"
    )
    plt.bar(
        [i + width / 2 for i in x],
        df["batch_mode_mean_ms"],
        width=width,
        label="Batch mode"
    )
    plt.xticks(list(x), df["model_label"])
    plt.ylabel("Mean total latency (ms)")
    plt.xlabel("Model")
    plt.title("Patching vs Batching Timing Analysis")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot_mean_latency.png", dpi=200)
    #plt.show()

    # ---------------------------------------
    # Plot 2: Mean latency difference by model
    # ---------------------------------------
    plt.figure(figsize=(10, 6))
    plt.bar(df["model_label"], df["batch_minus_group_mean_ms"])
    plt.axhline(0, linewidth=1)
    plt.ylabel("Batch mean - Group mean (ms)")
    plt.xlabel("Model")
    plt.title("Mean Latency Difference by Model")
    plt.tight_layout()
    plt.savefig("plot_latency_difference.png", dpi=200)
    #plt.show()

    # -----------------------------
    # Plot 3: Speedup comparison
    # -----------------------------
    plt.figure(figsize=(10, 6))
    plt.plot(
        df["model_label"],
        df["speedup_group_over_batch"],
        marker="o",
        label="Group over Batch"
    )
    plt.plot(
        df["model_label"],
        df["speedup_batch_over_group"],
        marker="o",
        label="Batch over Group"
    )
    plt.ylabel("Speedup (x)")
    plt.xlabel("Model")
    plt.title("Relative Speedup by Model")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot_speedup.png", dpi=200)
    #plt.show()


if __name__ == "__main__":
    main()
