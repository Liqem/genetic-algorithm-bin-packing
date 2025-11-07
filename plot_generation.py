"""
Merged plotting utilities:
- Generational mean curves (with ±1σ bands) from per-seed trace CSVs.
- Bar summaries from aggregated results CSVs.
- Tabular text + LaTeX-friendly rows for report tables.

All outputs are written to the 'results/' directory.

This script replaces:
  - plot_generation.py
  - plot_summary_bar.py
  - the simple print-based summary script

It assumes the following files/structure if present:
  results/
    traces/
      bpp1_pm{pm}_t{t}_seed{seed}_trace.csv
      bpp2_pm{pm}_t{t}_seed{seed}_trace.csv
      (each with columns: generation, best_fitness)
    results_bpp1.csv
    results_bpp2.csv
"""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------

TRACES_DIR = Path("results") / "traces"
OUTDIR = Path("results")
OUTDIR.mkdir(exist_ok=True, parents=True)

#: Default parameter settings used in runs
#: (pm, t) pairs appear on both BPP1 and BPP2 figures.
CONFIGS: List[Tuple[float, int]] = [
    (0.01, 3),
    (0.01, 7),
    (0.05, 3),
    (0.05, 7),
]


# ---------------------------------------------------------------------
# Trace loading + generational curve utilities
# ---------------------------------------------------------------------


def load_config_traces(problem: str, pm: float, t: int) -> List[pd.DataFrame]:
    """
    @brief Load all per-seed trace files for a given (problem, pm, t).

    Each trace CSV is expected to contain columns:
      - generation (int)
      - best_fitness (float)

    @param problem  "bpp1" or "bpp2".
    @param pm       Mutation probability for the configuration.
    @param t        Tournament size for the configuration.
    @return Vector of dataframes (one per seed) aligned on ["generation",
            "best_fitness"]. If no files are found, returns [].
    """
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
        # Ensure types
        df = df.copy()
        df["generation"] = df["generation"].astype(int)
        df["best_fitness"] = df["best_fitness"].astype(float)
        runs.append(df[["generation", "best_fitness"]])
    if not runs:
        print(f"[WARN] No traces found for {problem} pm={pm}, t={t}")
    return runs


def mean_curve_across_seeds(
    runs: Sequence[pd.DataFrame],
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    @brief Compute mean and std best_fitness across seeds per generation.

    Aligns all runs to the maximum common generation index (i.e., truncates
    longer runs). Uses NaN-safe stats to handle any sparse rows.

    @param runs  A sequence of dataframes with columns ["generation",
                 "best_fitness"].
    @return Tuple of (gens, mean, std) arrays, or None if input empty.
    """
    if not runs:
        return None
    max_common_gen = min(r["generation"].max() for r in runs)
    if max_common_gen < 0:
        return None

    aligned = []
    for r in runs:
        r2 = r[r["generation"] <= max_common_gen].set_index("generation")
        # Reindex to ensure all generations present
        r2 = r2.reindex(range(0, max_common_gen + 1))
        aligned.append(r2)

    mat = np.column_stack([a["best_fitness"].to_numpy() for a in aligned])
    gens = np.arange(0, max_common_gen + 1)
    mean = np.nanmean(mat, axis=1)
    std = np.nanstd(mat, axis=1)
    return gens, mean, std


def plot_generational_means(
    problem: str,
    configs: Sequence[Tuple[float, int]] = CONFIGS,
    *,
    show_std_band: bool = True,
) -> Optional[Path]:
    """
    @brief Plot mean best_fitness vs generation for multiple (pm, t) settings.

    @param problem       "bpp1" or "bpp2".
    @param configs       Iterable of (pm, t) pairs to plot.
    @param show_std_band If True, add ±1σ fill_between bands.
    @return Output path to the saved PNG, or None if nothing was plotted.
    """
    plotted_any = False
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
        plotted_any = True

    if not plotted_any:
        print(f"[INFO] No generational curves plotted for {problem}.")
        plt.close()
        return None

    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.title(f"GA Performance Comparison by Generation ({problem.upper()})")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    outpath = OUTDIR / f"{problem}_generational_mean.png"
    plt.savefig(outpath, dpi=300)
    plt.close()
    print(f"[OK] Saved {outpath}")
    return outpath


# ---------------------------------------------------------------------
# Bar summaries from aggregated results CSVs
# ---------------------------------------------------------------------


def plot_bar_summary(df: pd.DataFrame, problem: str) -> Optional[Path]:
    """
    @brief Plot mean best_fitness per (pm, t) combination from results CSV.

    @param df       Dataframe loaded from results/results_{problem}.csv.
                    Must contain columns ["pm", "t", "best_fitness"].
    @param problem  "bpp1" or "bpp2" (used in title/filename).
    @return Output path to the saved PNG, or None if input invalid.
    """
    required = {"pm", "t", "best_fitness"}
    if not required.issubset(df.columns):
        print(f"[WARN] Missing columns for {problem} bar summary; skipping.")
        return None

    summary = (
        df.groupby(["pm", "t"])["best_fitness"].mean().reset_index().sort_values(
            by=["pm", "t"]
        )
    )

    # Create x positions with spacing so (pm=0.01,t=3,7) and (pm=0.05,t=3,7)
    # appear visually grouped in the expected order.
    # If additional (pm, t) appear, we still space them uniformly.
    x = np.arange(len(summary))
    plt.figure(figsize=(7, 4))
    plt.bar(x, summary["best_fitness"], width=0.65)
    xticklabels = [rf"$p_m$={pm:.3g}, t={int(t)}" for pm, t in summary[["pm", "t"]].to_numpy()]
    plt.xticks(x, xticklabels, rotation=25, ha="right")
    plt.ylabel("Mean Best Fitness")
    plt.title(f"{problem.upper()} — Mean Fitness by Parameter Setting")
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()

    outpath = OUTDIR / f"{problem}_bar_summary.png"
    plt.savefig(outpath, dpi=300)
    plt.close()
    print(f"[OK] Saved {outpath}")
    return outpath


# ---------------------------------------------------------------------
# Tabular summaries (console + LaTeX rows)
# ---------------------------------------------------------------------


def print_table_summary(df: pd.DataFrame, label: str) -> None:
    """
    @brief Print grouped aggregate stats and LaTeX-friendly rows.

    @param df     Dataframe loaded from results CSV for a given problem.
                  Must contain columns ["pm", "t", "best_fitness"].
    @param label  Label used in printed headers (e.g., "bpp1", "bpp2").
    """
    required = {"pm", "t", "best_fitness"}
    if not required.issubset(df.columns):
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


# ---------------------------------------------------------------------
# CSV loaders
# ---------------------------------------------------------------------


def load_results_csv(problem: str) -> Optional[pd.DataFrame]:
    """
    @brief Load 'results/results_{problem}.csv' if present.

    @param problem  "bpp1" or "bpp2".
    @return Dataframe or None if file missing/unreadable.
    """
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


# ---------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------


def main() -> None:
    """
    @brief Execute all plots and summaries for BPP1 and BPP2.

    Generates:
      - results/bpp1_generational_mean.png (if traces present)
      - results/bpp2_generational_mean.png (if traces present)
      - results/bpp1_bar_summary.png (if CSV present)
      - results/bpp2_bar_summary.png (if CSV present)
    Prints:
      - grouped summaries and LaTeX rows (if CSV present)
    """
    # Generational mean curves from trace files
    plot_generational_means("bpp1", CONFIGS, show_std_band=True)
    plot_generational_means("bpp2", CONFIGS, show_std_band=True)

    # Bar summaries + tables from aggregated CSVs
    for problem in ("bpp1", "bpp2"):
        df = load_results_csv(problem)
        if df is None:
            continue
        # Ensure numeric types (robustness)
        for col in ("pm", "t", "best_fitness"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["pm", "t", "best_fitness"])
        plot_bar_summary(df, problem)
        print_table_summary(df, problem)


if __name__ == "__main__":
    main()
