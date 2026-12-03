# Nature-Inspired Optimisation: a Genetic Algorithm for Bin Packing

![CI](https://github.com/Liqem/genetic-algorithm-bin-packing/actions/workflows/ci.yml/badge.svg)

A from-scratch genetic algorithm (GA) in pure Python for the 1D bin-packing /
load-balancing problem, with a systematic study of how population size,
tournament size and mutation rate affect solution quality.

A genetic algorithm for the 1D bin-packing problem, written from scratch in Python.

The GA, the experiments and their analysis are my own work. The tests, command-line interface, results-schema repair and this README were added afterwards, with help from Claude Code.

## The problem

Distribute `k` items across `b` bins so the bins are as evenly loaded as
possible. Let `d` be the difference between the heaviest and lightest bin.
The GA maximises `fitness = 100 / (1 + d)`, so a perfect split scores 100.

| Variant | Item weights | Character |
|---------|--------------|-----------|
| BPP1 | `w_i = i` | linear weights |
| BPP2 | `w_i = i^2 / 2` | quadratic weights, much larger imbalances |

## The algorithm

- Chromosome: one gene per item, holding the bin number it is assigned to
- Selection: tournament selection with replacement (size `t`)
- Crossover: uniform crossover, applied with probability `pc` (default 0.8)
- Mutation: per-gene reassignment to a random bin with probability `pm`
- Replacement: generational with elitism (the best individual always survives)
- Budget: every run gets the same number of fitness evaluations (default 10,000), so configurations are compared fairly

## Experiments

An extended grid over population `p` in {50, 100, 200}, tournament size `t` in
{2, 5, 9} and mutation rate `pm` in {0.005, 0.01, 0.02}, with 5 seeds per
configuration, plus a focused comparison of four configurations
(`pm` in {0.01, 0.05} by `t` in {3, 7}, `p=100`) over 10 seeds each (one BPP2 run is missing from the data).

Raw results are in `results/results_bpp1.csv` and `results/results_bpp2.csv`,
per-run convergence traces in `results/traces/`, and summary figures in
`results/`.

### What the results show

Mean final imbalance `d` (lower is better), best and worst grid configurations:

| Problem | Best configuration | Mean d | Worst configuration | Mean d |
|---------|--------------------|--------|---------------------|--------|
| BPP1 | p=50, t=9, pm=0.005 | 49.2 | p=200, t=2, pm=0.02 | 1133.4 |
| BPP2 | p=50, t=9, pm=0.005 | 63,128 | p=200, t=2, pm=0.02 | 394,403 |

- **Selection pressure matters most.** Averaged over the grid, `t=9` gives about 3x lower imbalance than `t=2` on BPP1 (245 vs 721) and about 2x lower on BPP2.
- **Smaller populations win under a fixed budget.** With only 10,000 evaluations, `p=50` gets many more generations than `p=200` (BPP1 mean d 299 vs 605).
- **Low mutation is better here.** `pm=0.005` did best across the grid, and `pm=0.05` was clearly worse than `pm=0.01` in the focused comparison for both `t=3` and `t=7`.

These trends hold for both problems, but the weights in BPP2 make its absolute
imbalances far larger.

![BPP1 configuration comparison](results/bpp1_config_comparison.png)
![BPP1 generational mean](results/bpp1_generational_mean.png)

## Getting started

```bash
pip install -r requirements.txt

# one configuration, several seeds
python ga_code.py run --problem bpp1 -b 10 -k 500 -p 100 -t 7 --mutation-prob 0.01 --seeds 101 102 103

# the extended grid over population, tournament size and mutation rate
python ga_code.py sweep --problem bpp2 -b 50 -k 500 --num-seeds 5 --first-seed 101

python ga_code.py --help    # all options (running with no arguments gives interactive prompts)
python summarise_results.py  # mean / std / best fitness tables
python plot_generation.py    # regenerate the figures from results/
```

`-b` is the number of bins and `-k` the number of items. Each run appends a
row to `results/results_<problem>.csv` and saves a progress plot.
The problem sizes used are BPP1 (`-b 10 -k 500`, item weights `i`) and BPP2 (`-b 50 -k 500`, item weights `i^2 / 2`).

### Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover the fitness function for both problems, tournament selection,
uniform crossover, parameter validation, the command-line interface, and that runs are reproducible for a
given seed and improve on a random assignment.

## Project structure

```
ga_code.py                   GA implementation and command-line driver
plot_generation.py           figures: generational means and bar summaries
plot_generational_means.py   generational mean curves
plot_summary_bar.py          bar summaries
summarise_results.py         summary tables
normalise_results.py         one-off repair of the results CSV layout
results/                     CSVs, traces and summary figures
tests/                       pytest suite
```

## Notes

- The results CSVs were produced over several revisions of the code and had
  inconsistent column layouts. `normalise_results.py` rewrote them into one
  schema (`problem, p, pm, t, pc, xover, eval_budget, seed, best_fitness,
  best_d, final_evals, plot`).
- The per-run progress plots (hundreds of PNGs) are not tracked. Re-running
  `ga_code.py` regenerates them.

## Licence

MIT, see [LICENSE](LICENSE).
