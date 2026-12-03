# ga_code.py
"""
GA for 1D bin packing (BPP1: linear weights, BPP2: quadratic weights).
- Two modes: "bpp1" or "bpp2".
- Either run a single config or a small sweep over (p, t, pm).
- Writes one PNG progress plot per run and appends to results/results_{problem}.csv.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import matplotlib.pyplot as plt

# Output folder
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

# Defaults used across “quick” runs
DEFAULT_PC = 0.8
DEFAULT_EVAL_BUDGET = 10000


# Crossover
def uniform_crossover(parent1, parent2):
    """Per-gene 50/50 pick from parents—simple and works fine here."""
    child = []
    for i in range(len(parent1)):
        child.append(parent1[i] if random.random() >= 0.5 else parent2[i])
    return child


def make_crossover(xover_type: str):
    """Tiny switch in case we ever add more operators."""
    if xover_type == "uniform":
        return uniform_crossover
    raise ValueError(f"Unknown crossover type: {xover_type}")


# Fitness
def fitness_of(chromosome, b: int, k: int, p_mode: str):
    """
    Map chromosome -> bin loads -> imbalance d -> fitness.
    BPP1 uses w_i = i+1; BPP2 uses w_i = (i+1)^2 / 2. Larger fitness = smaller d.
    """
    sums = [0.0] * b
    for i in range(k):
        w = (i + 1) if p_mode == "bpp1" else ((i + 1) ** 2) / 2.0
        sums[chromosome[i] - 1] += w
    d = max(sums) - min(sums)
    return 100.0 / (1.0 + d), d


# Selection
def tournament_selection(population, fitness, t: int):
    """
    t-way tournament (with replacement). Clamp t to [1, |pop|] and return a copy.
    """
    t = max(1, min(t, len(population)))
    best_idx = None
    best_fit = float("-inf")
    for _ in range(t):
        idx = random.randint(0, len(population) - 1)
        if fitness[idx] > best_fit:
            best_fit = fitness[idx]
            best_idx = idx
    return population[best_idx][:]


# One full GA run
def run_single_trial(
    seed_val: int,
    *,
    p: int,
    pc: float,
    eval_budget: int,
    b: int,
    k: int,
    p_mode: str,
    pm: float,
    t: int,
    xover_type: str,
):
    """
    One GA run from scratch until the evaluation budget is spent.
    Keeps a simple progress trace (best-so-far vs evaluations), saves a PNG,
    and appends one row to results/results_{problem}.csv.
    """
    # Light sanity checks (fail fast on obvious typos)
    if not (isinstance(p, int) and p > 0):
        raise ValueError("p must be a positive int")
    if not (isinstance(b, int) and b > 0):
        raise ValueError("b must be a positive int")
    if not (isinstance(k, int) and k > 0):
        raise ValueError("k must be a positive int")
    if not (0.0 <= pc <= 1.0):
        raise ValueError("pc must be in [0,1]")
    if not (0.0 <= pm <= 1.0):
        raise ValueError("pm must be in [0,1]")
    if not (isinstance(t, int) and t > 0):
        raise ValueError("t must be a positive int")
    if eval_budget < p:
        raise ValueError("eval_budget must be >= population size p")
    if p_mode not in {"bpp1", "bpp2"}:
        raise ValueError("p_mode must be 'bpp1' or 'bpp2'")

    random.seed(seed_val)
    crossover_fn = make_crossover(xover_type)

    # Init population uniformly at random over bins 1..b
    population = [[random.randint(1, b) for _ in range(k)] for _ in range(p)]
    fitness = [fitness_of(ch, b, k, p_mode)[0] for ch in population]

    # Track best-so-far
    best_fit = max(fitness)
    best_chrom = population[fitness.index(best_fit)][:]

    evals = p  # initial pop has been “evaluated”
    log = [(evals, best_fit)]

    # Main loop: replace whole population per generation (elitism = 1)
    while evals < eval_budget:
        next_pop = [best_chrom[:]]  # carry the elite forward

        while len(next_pop) < p and evals < eval_budget:
            p1 = tournament_selection(population, fitness, t)
            p2 = tournament_selection(population, fitness, t)

            # Crossover or straight copy
            child = crossover_fn(p1, p2) if random.random() <= pc else p1[:]

            # Per-gene mutation
            for gi in range(len(child)):
                if random.random() <= pm:
                    child[gi] = random.randint(1, b)

            # Evaluate child; update elite if better
            child_fit, _ = fitness_of(child, b, k, p_mode)
            next_pop.append(child)
            evals += 1
            if child_fit > best_fit:
                best_fit = child_fit
                best_chrom = child[:]
            log.append((evals, best_fit))

        # If the budget ended mid-gen, pad to keep shape (analysis stays simple)
        while len(next_pop) < p:
            idx = random.randint(0, len(population) - 1)
            next_pop.append(population[idx][:])

        population = next_pop
        fitness = [fitness_of(ch, b, k, p_mode)[0] for ch in population]

    # Compute best_d cleanly from the final elite
    best_sums = [0.0] * b
    for i, gene in enumerate(best_chrom):
        w = (i + 1) if p_mode == "bpp1" else ((i + 1) ** 2) / 2.0
        best_sums[gene - 1] += w
    best_d = max(best_sums) - min(best_sums)

    # Quick progress plot (fits in the figures)
    xs, ys = zip(*log)
    plt.figure()
    plt.plot(xs, ys)
    plt.xlabel("Evaluations")
    plt.ylabel("Best Fitness")
    plt.title(
        f"{p_mode.upper()} progress (pm={pm}, t={t}, p={p}, xover=uniform, seed={seed_val})"
    )
    plot_name = f"{p_mode}_pm{pm}_t{t}_p{p}_xuniform_seed{seed_val}.png"
    plt.tight_layout()
    plt.savefig(results_dir / plot_name, dpi=200)
    plt.close()

    # Append a single-line summary (easy to aggregate later)
    summary_csv = results_dir / f"results_{p_mode}.csv"
    new_file = not summary_csv.exists()
    with summary_csv.open("a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(
                [
                    "problem",
                    "p",
                    "pm",
                    "t",
                    "pc",
                    "xover",
                    "eval_budget",
                    "seed",
                    "best_fitness",
                    "best_d",
                    "final_evals",
                    "plot",
                ]
            )
        writer.writerow(
            [
                p_mode,
                p,
                pm,
                t,
                pc,
                "uniform",
                eval_budget,
                seed_val,
                f"{best_fit:.10f}",
                f"{best_d:.10f}",
                xs[-1],
                str(results_dir / plot_name),
            ]
        )

    print(f"[DONE seed={seed_val}] best_fitness={best_fit:.10f}, best_d={best_d:.4f}")
    return best_fit, best_d, best_chrom[:]


# Small sweep used in the “extended parameter grid” bit
def run_extended_parameter_sweep(b: int, k: int, p_mode: str, seeds):
    """Grid over (p, t, pm). Enough to see trends without exploding runtime."""
    p_list = [50, 100, 200]
    t_list = [2, 5, 9]
    pm_list = [0.005, 0.01, 0.02]
    pc = DEFAULT_PC
    eval_budget = DEFAULT_EVAL_BUDGET
    xover_type = "uniform"

    for p in p_list:
        for t in t_list:
            for pm in pm_list:
                for seed in seeds:
                    print(
                        f"[SWEEP] {p_mode} p={p} t={t} pm={pm} xover={xover_type} "
                        f"budget={eval_budget} seed={seed}"
                    )
                    run_single_trial(
                        seed,
                        p=p,
                        pc=pc,
                        eval_budget=eval_budget,
                        b=b,
                        k=k,
                        p_mode=p_mode,
                        pm=pm,
                        t=t,
                        xover_type=xover_type,
                    )


# Interactive mode (kept for running without arguments)
def interactive_main():
    print("Choose mode:")
    print("  1) Single run")
    print("  2) Extended parameter sweep (p, t, pm)")
    choice = input().strip()

    # Problem basics (kept interactive so you can match earlier runs)
    print("Enter b (number of bins):")
    b = int(input())
    print("Enter k (number of items):")
    k = int(input())
    print("Choose problem mode (1 for bpp1 or 2 for bpp2):")
    mode_in = input().strip()
    p_mode = "bpp1" if mode_in == "1" else "bpp2"

    if choice == "1":
        print("Enter population size p (e.g., 100):")
        p = int(input())
        print("Enter crossover probability pc (e.g., 0.8):")
        pc = float(input())
        print("Enter evaluation budget (e.g., 10000):")
        eval_budget = int(input())
        print("Enter mutation probability pm (e.g., 0.01 or 0.05):")
        pm = float(input())
        print("Enter tournament size t (e.g., 3 or 7):")
        t = int(input())
        xover_type = "uniform"

        print("How many runs (trials) for this config?")
        num_runs = int(input())
        seeds = []
        for _ in range(num_runs):
            print("Enter a random seed for this trial (e.g., 101, then 102, ...):")
            seeds.append(int(input()))
        for seed_val in seeds:
            run_single_trial(
                seed_val,
                p=p,
                pc=pc,
                eval_budget=eval_budget,
                b=b,
                k=k,
                p_mode=p_mode,
                pm=pm,
                t=t,
                xover_type=xover_type,
            )
    elif choice == "2":
        print("How many seeds per configuration? (e.g., 5)")
        num_seeds = int(input())
        print("Enter the first seed integer (subsequent seeds will increment by 1):")
        first_seed = int(input())
        seeds = [first_seed + i for i in range(num_seeds)]
        run_extended_parameter_sweep(b, k, p_mode, seeds)
    else:
        print("Invalid choice.")


# Command-line interface
def build_parser():
    import argparse

    parser = argparse.ArgumentParser(
        description="Genetic algorithm for 1D bin packing (BPP1: linear weights, "
        "BPP2: quadratic weights). Run with no arguments for interactive prompts.",
    )
    sub = parser.add_subparsers(dest="command")

    def common(p):
        p.add_argument("--problem", choices=["bpp1", "bpp2"], required=True)
        p.add_argument("--bins", "-b", type=int, required=True, help="number of bins")
        p.add_argument("--items", "-k", type=int, required=True, help="number of items")

    run = sub.add_parser("run", help="single configuration over one or more seeds")
    common(run)
    run.add_argument("--population", "-p", type=int, default=100)
    run.add_argument("--crossover-prob", type=float, default=DEFAULT_PC)
    run.add_argument("--mutation-prob", type=float, default=0.01)
    run.add_argument("--tournament", "-t", type=int, default=3)
    run.add_argument("--budget", type=int, default=DEFAULT_EVAL_BUDGET,
                     help="fitness evaluations per run")
    run.add_argument("--seeds", type=int, nargs="+", default=[101],
                     help="one run per seed")

    sweep = sub.add_parser("sweep", help="grid over population, tournament size, mutation rate")
    common(sweep)
    sweep.add_argument("--num-seeds", type=int, default=5)
    sweep.add_argument("--first-seed", type=int, default=101)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command is None:
        return interactive_main()
    if args.command == "run":
        for seed in args.seeds:
            run_single_trial(
                seed,
                p=args.population,
                pc=args.crossover_prob,
                eval_budget=args.budget,
                b=args.bins,
                k=args.items,
                p_mode=args.problem,
                pm=args.mutation_prob,
                t=args.tournament,
                xover_type="uniform",
            )
    else:
        seeds = [args.first_seed + i for i in range(args.num_seeds)]
        run_extended_parameter_sweep(args.bins, args.items, args.problem, seeds)


if __name__ == "__main__":
    main()
