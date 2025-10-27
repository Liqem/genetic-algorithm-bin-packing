import pandas as pd

# --- Load CSVs ---
bpp1 = pd.read_csv("results/results_bpp1.csv")
bpp2 = pd.read_csv("results/results_bpp2.csv")

def summarize(df, label):
    print(f"\n=== {label.upper()} Summary ===")
    # Group by pm and tournament size
    grouped = df.groupby(["pm", "t"])["best_fitness"]
    
    # Compute mean, std, best
    summary = grouped.agg(["mean", "std", "max"]).reset_index()
    summary = summary.rename(columns={"mean": "Mean_Fitness", "std": "Std_Dev", "max": "Best_Fitness"})
    
    # Round for LaTeX table readability
    summary["Mean_Fitness"] = summary["Mean_Fitness"].round(6)
    summary["Std_Dev"] = summary["Std_Dev"].round(6)
    summary["Best_Fitness"] = summary["Best_Fitness"].round(6)
    
    print(summary.to_string(index=False))
    print("\nLaTeX-friendly format:")
    for _, row in summary.iterrows():
        print(f"{row.pm:.2f} & {int(row.t)} & {row.Best_Fitness:.6f} & {row.Mean_Fitness:.6f} & {row.Std_Dev:.6f} \\\\")
    print()

# --- Run summaries ---
summarize(bpp1, "bpp1")
summarize(bpp2, "bpp2")
