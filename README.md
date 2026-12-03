# A Genetic Algorithm for Bin Packing

![CI](https://github.com/Liqem/genetic-algorithm-bin-packing/actions/workflows/ci.yml/badge.svg)

A from-scratch genetic algorithm (GA) in pure Python for the 1D bin-packing /
load-balancing problem, with a systematic study of how population size,
tournament size and mutation rate affect solution quality.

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

The code supports single runs and a parameter sweep over population size,
tournament size and mutation rate, with several random seeds per configuration
and a fixed budget of fitness evaluations so configurations are compared fairly.

Raw results are in `results/results_bpp1.csv` and `results/results_bpp2.csv`,
per-run convergence traces in `results/traces/`, and summary figures in
`results/`. `summarise_results.py` prints mean, standard deviation and best
fitness per configuration, and `plot_generation.py` regenerates the figures.
I leave the interpretation of the results to the reader.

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
