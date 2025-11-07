import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import glob
import numpy as np

TRACES = Path("results/traces")
OUTDIR = Path("results")
OUTDIR.mkdir(exist_ok=True)

# configs you ran
CONFIGS = [
    (0.01, 3),
    (0.01, 7),
    (0.05, 3),
    (0.05, 7),
]

def load_config_traces(problem, pm, t):
    pattern = str(TRACES / f"{problem}_pm{pm}_t{t}_seed*_trace.csv")
    files = glob.glob(pattern)
    runs = []
    for fp in files:
        df = pd.read_csv(fp)
        # ensure integer generation and float fitness
        df["generation"] = df["generation"].astype(int)
        df["best_fitness"] = df["best_fitness"].astype(float)
        runs.append(df[["generation", "best_fitness"]].copy())
    return runs

def mean_curve_across_seeds(runs):
    if not runs:
        return None
    # find max generation common to all runs
    max_common_gen = min(r["generation"].max() for r in runs)
    # align and stack
    aligned = []
    for r in runs:
        r2 = r[r["generation"] <= max_common_gen].set_index("generation")
        aligned.append(r2.reindex(range(0, max_common_gen + 1)))
    mat = np.column_stack([a["best_fitness"].to_numpy() for a in aligned])
    gens = np.arange(0, max_common_gen + 1)
    mean = np.nanmean(mat, axis=1)
    std = np.nanstd(mat, axis=1)
    return gens, mean, std

def plot_problem(problem):
    plt.figure(figsize=(10,6))
    for pm, t in CONFIGS:
        runs = load_config_traces(problem, pm, t)
        if not runs:
            print(f"[WARN] No traces for {problem}, pm={pm}, t={t}")
            continue
        res = mean_curve_across_seeds(runs)
        if res is None:
            continue
        gens, mean, std = res
        label = rf"$p_m={pm:.2f},\ t={t}$"
        plt.plot(gens, mean, linewidth=2, label=label)
        # Optional std band — comment these two lines if you prefer clean lines only
        plt.fill_between(gens, mean-std, mean+std, alpha=0.15)

    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.title(f"GA Performance Comparison by Generation ({problem.upper()})")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    outpath = OUTDIR / f"{problem}_generational_mean.png"
    plt.savefig(outpath, dpi=300)
    plt.close()
    print(f"Saved {outpath}")

plot_problem("bpp1")
plot_problem("bpp2")
