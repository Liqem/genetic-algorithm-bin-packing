"""One-off repair of results/results_bpp{1,2}.csv.

The files accumulated three row layouts under a single header because the
GA script's output format changed between runs:
  * 11 fields: the original layout (matches the header)
  * 13 fields: problem, p, p (duplicated), pm, t, pc, xover, budget, seed, ...
  * rows glued together where a newline was missing
This script rewrites each file with one consistent schema.
"""
import csv
import re
from pathlib import Path

HEADER = ["problem", "p", "pm", "t", "pc", "xover", "eval_budget", "seed",
          "best_fitness", "best_d", "final_evals", "plot"]


def split_rows(text: str):
    """Yield raw field lists, splitting rows that were glued on one line."""
    for line in text.splitlines()[1:]:
        if not line.strip():
            continue
        for part in re.split(r"(?<=\.png)(?=bpp[12],)", line):
            yield next(csv.reader([part]))


def normalise(fields):
    if len(fields) == 11:  # original layout, uniform crossover implied
        problem, p, pm, t, pc, budget, seed, fit, d, evals, plot = fields
    elif len(fields) == 13:  # population repeated in column 3
        problem, p, _p_dup, pm, t, pc, _xover, budget, seed, fit, d, evals, plot = fields
    else:
        raise ValueError(f"unexpected row width {len(fields)}: {fields}")
    return [problem, p, pm, t, pc, "uniform", budget, seed, fit, d, evals, plot]


if __name__ == "__main__":
    for name in ("bpp1", "bpp2"):
        path = Path("results") / f"results_{name}.csv"
        rows = [normalise(r) for r in split_rows(path.read_text())]
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(HEADER)
            w.writerows(rows)
        print(f"{path}: {len(rows)} rows")
