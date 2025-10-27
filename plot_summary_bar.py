import pandas as pd
import matplotlib.pyplot as plt

# Load your results
bpp1 = pd.read_csv("results/results_bpp1.csv")
bpp2 = pd.read_csv("results/results_bpp2.csv")

def plot_summary(df, problem):
    summary = df.groupby(["pm", "t"])["best_fitness"].mean().reset_index()

    # Prepare plot
    fig, ax = plt.subplots(figsize=(6,4))
    bar_width = 0.35
    x_positions = [0, 1, 3, 4]  # spacing for grouped bars
    labels = [r"$p_m$=0.01, t=3", r"$p_m$=0.05, t=3",
              r"$p_m$=0.01, t=7", r"$p_m$=0.05, t=7"]

    ax.bar(x_positions, summary["best_fitness"], color="steelblue", width=bar_width)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Mean Best Fitness")
    ax.set_title(f"{problem.upper()} — Mean Fitness by Parameter Setting")
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()

    fname = f"results/{problem}_bar_summary.png"
    plt.savefig(fname, dpi=300)
    plt.close()
    print(f"Saved {fname}")

plot_summary(bpp1, "bpp1")
plot_summary(bpp2, "bpp2")
