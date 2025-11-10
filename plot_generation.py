# plot_generation.py
"""
Merged plotting helpers:
- Generational mean curves (±1σ) from per-seed traces
- Bar summaries from aggregated CSVs
- Quick text + LaTeX-ish rows for tables

Looks for:
  results/traces/bpp{1,2}_pm{pm}_t{t}_seed{seed}_trace.csv
  results/results_bpp1.csv
  results/results_bpp2.csv
"""

from __future__ import annotations

import glob
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TRACES_DIR = Path("results") / "traces"
OUTDIR = Path("results")
OUTDIR.mkdir(exist_ok=True, parents=True)

# These are the four configs compared
CONFIGS: List[Tuple[float, int]] = [(0.01, 3), (0.01, 7), (0.05, 3), (0.05, 7)]


# Trace loading + mean curves
def load_config_traces(problem: str, pm: float, t: int) -> List[pd.DataFrame]:
    """Load all per-seed traces for a (problem, pm, t) combo; return a list of dfs."""
    pattern = str(TRACES_DIR / f"{problem}_pm{pm}_t{t}_seed*_trace.csv")
    files = sorted(glob.glob(pattern))
    runs: List[pd.DataFrame] = []
    for fp in files:
        try:
            df = pd.read_csv(fp)
        except Exception:
            print(f"[WARN] Failed to read {fp}; skipping.")
            continue
        if "generation" not in df or "best_fitness" not in df:
            print(f"[WARN] Missing columns in {fp}; skipping.")
            continue
        # Keep only what we actually plot, with correct dtypes
        df = df[["generation", "best_fitness"]].copy()
        df["generation"] = df["generation"].astype(int)
        df["best_fitness"] = df["best_fitness"].astype(float)
        runs.append(df)
    if not runs:
        print(f"[WARN] No traces for {problem} pm={pm}, t={t}")
    return runs


def mean_curve_across_seeds(
    runs: Sequence[pd.DataFrame],
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Truncate to the max common generation; return (gens, mean, std)."""
    if not runs:
        return None
    max_common = min(r["generation"].max() for r in runs)
    if max_common < 0:
        return None

    aligned = []
    for r in runs:
        r2 = r[r["generation"] <= max_common].set_index("generation")
        r2 = r2.reindex(range(0, max_common + 1))
        aligned.append(r2)

    mat = np.column_stack([a["best_fitness"].to_numpy() for a in aligned])
    gens = np.arange(0, max_common + 1)
    mean = np.nanmean(mat, axis=1)
    std = np.nanstd(mat, axis=1)
    return gens, mean, std


def plot_generational_means(
    problem: str, configs: Sequence[Tuple[float, int]] = CONFIGS, *, show_std_band: bool = True
) -> Optional[Path]:
    """Plot mean best_fitness vs generation for multiple configs; save PNG."""
    any_plotted = False
    plt.figure(figsize=(10, 6))

    for pm, t in configs:
        runs = load_config_traces(problem, pm, t)
        res = mean_curve_across_seeds(runs)
        if res is None:
            continue
        gens, mean, std = res
        label = rf"$p_m={pm:.2f},\ t={t}$"
        plt.plot(gens, mean, linewidth=2, label=label)
        if show_std_band:
            plt.fill_between(gens, mean - std, mean + std, alpha=0.15)
        any_plotted = True

    if not any_plotted:
        print(f"[INFO] No curves plotted for {problem}.")
        plt.close()
        return None

    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.title(f"GA Performance by Generation ({problem.upper()})")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    outpath = OUTDIR / f"{problem}_generational_mean.png"
    plt.savefig(outpath, dpi=300)
    plt.close()
    print(f"[OK] Saved {outpath}")
    return outpath


# Bar summaries from aggregated CSVs
def plot_bar_summary(df: pd.DataFrame, problem: str) -> Optional[Path]:
    """Bar chart of mean best_fitness grouped by (pm, t)."""
    needed = {"pm", "t", "best_fitness"}
    if not needed.issubset(df.columns):
        print(f"[WARN] Missing columns for {problem} bar summary; skipping.")
        return None

    summary = (
        df.groupby(["pm", "t"])["best_fitness"].mean().reset_index().sort_values(["pm", "t"])
    )

    x = np.arange(len(summary))
    plt.figure(figsize=(7, 4))
    plt.bar(x, summary["best_fitness"], width=0.65)
    xticks = [rf"$p_m$={pm:.3g}, t={int(t)}" for pm, t in summary[["pm", "t"]].to_numpy()]
    plt.xticks(x, xticks, rotation=25, ha="right")
    plt.ylabel("Mean Best Fitness")
    plt.title(f"{problem.upper()} — Mean Fitness by Parameter Setting")
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()

    outpath = OUTDIR / f"{problem}_bar_summary.png"
    plt.savefig(outpath, dpi=300)
    plt.close()
    print(f"[OK] Saved {outpath}")
    return outpath


# Table-ish summaries (console + LaTeX rows)
def print_table_summary(df: pd.DataFrame, label: str) -> None:
    """Print quick grouped stats and LaTeX-friendly rows ."""
    needed = {"pm", "t", "best_fitness"}
    if not needed.issubset(df.columns):
        print(f"[WARN] Missing columns for {label} summary; skipping.")
        return
    grouped = df.groupby(["pm", "t"])["best_fitness"]
    summary = grouped.agg(["mean", "std", "max"]).reset_index()
    summary = summary.rename(
        columns={"mean": "Mean_Fitness", "std": "Std_Dev", "max": "Best_Fitness"}
    )
    summary["Mean_Fitness"] = summary["Mean_Fitness"].round(6)
    summary["Std_Dev"] = summary["Std_Dev"].round(6)
    summary["Best_Fitness"] = summary["Best_Fitness"].round(6)

    print(f"\n=== {label.upper()} Summary ===")
    print(summary.to_string(index=False))

    print("\nLaTeX-friendly rows:")
    for _, row in summary.iterrows():
        print(
            f"{row.pm:.3g} & {int(row.t)} & "
            f"{row.Best_Fitness:.6f} & {row.Mean_Fitness:.6f} & {row.Std_Dev:.6f} \\\\"
        )
    print()


# CSV loader
def load_results_csv(problem: str) -> Optional[pd.DataFrame]:
    """Read results/results_{problem}.csv if present; return df or None."""
    path = OUTDIR / f"results_{problem}.csv"
    if not path.exists():
        print(f"[INFO] {path} not found; skipping CSV-based plots for {problem}.")
        return None
    try:
        df = pd.read_csv(path)
    except Exception:
        print(f"[WARN] Failed to read {path}; skipping.")
        return None
    return df


# Main
def main() -> None:
    """Generate both figure types and print the small tables."""
    # From traces -> generational mean curves
    plot_generational_means("bpp1", CONFIGS, show_std_band=True)
    plot_generational_means("bpp2", CONFIGS, show_std_band=True)

    # From aggregated CSVs -> bar plots + console tables
    for problem in ("bpp1", "bpp2"):
        df = load_results_csv(problem)
        if df is None:
            continue
        # Keep types sane
        for col in ("pm", "t", "best_fitness"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["pm", "t", "best_fitness"])
        plot_bar_summary(df, problem)
        print_table_summary(df, problem)


if __name__ == "__main__":
    main()
