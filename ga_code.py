import random
import matplotlib.pyplot as plt
import csv
from pathlib import Path

# ----------------------------
# Setup
# ----------------------------
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

DEFAULT_PC = 0.8
DEFAULT_EVAL_BUDGET = 10000


# ----------------------------
# Crossover operators (uniform used here)
# ----------------------------
def uniform_crossover(parent1, parent2):
    child = []
    for x in range(len(parent1)):
        child.append(parent1[x] if random.random() >= 0.5 else parent2[x])
    return child


def make_crossover(xover_type):
    if xover_type == "uniform":
        return uniform_crossover
    else:
        raise ValueError(f"Unknown crossover type: {xover_type}")


# ----------------------------
# Fitness
# ----------------------------
def fitness_of(chromosome, b, k, p_mode):
    sums = [0.0] * b
    for i in range(k):
        w = (i + 1) if p_mode == "bpp1" else ((i + 1) ** 2) / 2.0
        sums[chromosome[i] - 1] += w
    d = max(sums) - min(sums)
    return 100.0 / (1.0 + d), d


# ----------------------------
# Selection
# ----------------------------
def tournament_selection(population, fitness, t):
    t = max(1, min(t, len(population)))
    best_idx = None
    best_fit = -1.0
    for _ in range(t):
        idx = random.randint(0, len(population) - 1)
        if fitness[idx] > best_fit:
            best_fit = fitness[idx]
            best_idx = idx
    return population[best_idx][:]


# ----------------------------
# Single trial runner
# ----------------------------
def run_single_trial(seed_val, *, p, pc, eval_budget, b, k, p_mode, pm, t, xover_type):
    """
    Run a single genetic-algorithm trial with deterministic seeding, logging, plotting, and CSV summary output.
    This function executes a GA experiment from initialization through iterative evolution until a
    specified evaluation budget is exhausted. It performs elitism (keeps the current best individual),
    tournament selection, optional crossover (controlled by pc), per-gene uniform mutation (controlled
    by pm), and recomputes a problem-specific dispersion measure best_d at the end. Progress (best
    fitness vs. evaluations) is plotted and saved as a PNG and a one-line summary is appended to a CSV
    file in the externally provided `results_dir`.
    @param seed_val        int
        Seed value used to initialize the Python random number generator (calls random.seed).
    @param p               int
        Population size (number of chromosomes per generation).
    @param pc              float
        Crossover probability (0.0..1.0). For each offspring, crossover is applied with probability pc;
        otherwise a parent is copied.
    @param eval_budget     int
        Maximum number of fitness evaluations allowed. The initial population evaluation counts towards
        this budget (initialization evaluates p individuals).
    @param b               int
        Number of bins / maximum allele value. Genes are integers in [1..b].
    @param k               int
        Chromosome length (number of genes).
    @param p_mode          str
        Problem mode identifier (e.g. "bpp1", other modes expected by fitness_of). Determines how
        gene positions are weighted when computing fitness and when recomputing best_d.
    @param pm              float
        Per-gene mutation probability (0.0..1.0). When a mutation happens the gene is replaced by a
        new random integer in [1..b].
    @param t               int
        Tournament size used by tournament_selection to pick parents.
    @param xover_type      str
        Key/name passed to make_crossover(...) to obtain the crossover function used when crossover
        is applied.
    @returns tuple(float, float, list[int])
        A triple (best_fit, best_d, best_chrom):
        - best_fit: best fitness value found (float).
        - best_d: recomputed dispersion/difference measure between the largest and smallest weighted
          bin sums for the best chromosome (float).
        - best_chrom: a copy of the best chromosome found (list of ints, length k).
    @sideeffects
        - Calls external helpers: make_crossover(xover_type), fitness_of(...), tournament_selection(...).
        - Uses and seeds the global random module (random.seed(seed_val)).
        - Produces a matplotlib plot (plt) of best fitness vs. evaluations and saves it to
          results_dir / "<p_mode>_pm{pm}_t{t}_p{p}_xuniform_seed{seed_val}.png".
        - Appends a CSV line to results_dir / f"results_{p_mode}.csv", creating the file with a header
          row if it does not already exist.
        - Prints a short completion message to stdout.
    @notes
        - The function assumes the following names/objects are defined in the calling module/global scope:
          results_dir (path-like), plt (matplotlib.pyplot), csv (module), make_crossover, fitness_of,
          tournament_selection. Missing names will raise NameError.
        - Elitism policy: the current best chromosome is copied unchanged into the next generation.
        - Evaluation accounting: the initial population generation is evaluated and counts toward
          eval_budget. Each new child evaluation increments the counter; if the budget ends mid-generation
          the code pads the remainder of the next population by copying individuals from the previous
          population to preserve population size.
        - The recomputed best_d is obtained by aggregating position-weighted contributions into b bins:
          for each gene (index i, 0-based) with allele value g in 1..b add weight w to bin (g-1), where
          w = (i+1) if p_mode == "bpp1" else ((i+1)**2)/2.0 (this matches the fitness weighting used
          by fitness_of for the supported p_mode values).
    @raises
        - ValueError: if numeric arguments are out of expected ranges (e.g., p <= 0, k <= 0, b <= 0) — the
          implementation does not explicitly validate these but downstream calls or behavior will fail or
          be meaningless.
        - NameError: if required globals (results_dir, plt, csv, helper functions) are not available.
        - Any exception propagated from the helper functions (make_crossover, fitness_of,
          tournament_selection) or from I/O (filesystem) operations.
    @example
        >>> # Assuming the required helpers and results_dir are available in scope:
        >>> run_single_trial(42, p=100, pc=0.7, eval_budget=10000, b=10, k=50, p_mode="bpp1", pm=0.01, t=3, xover_type="uniform")
    """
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

    # Initial population
    population = [[random.randint(1, b) for _ in range(k)] for _ in range(p)]
    fitness = []
    for chromosome in population:
        f, _ = fitness_of(chromosome, b, k, p_mode)
        fitness.append(f)

    best_fit = max(fitness)
    best_chrom = population[fitness.index(best_fit)][:]

    evals = p
    log = [(evals, best_fit)]

    # GA loop
    while evals < eval_budget:
        population2 = [best_chrom[:]]  # elitism
        while len(population2) < p and evals < eval_budget:
            parent1 = tournament_selection(population, fitness, t)
            parent2 = tournament_selection(population, fitness, t)

            child = (
                crossover_fn(parent1, parent2) if random.random() <= pc else parent1[:]
            )

            # mutation
            for gene_i in range(len(child)):
                if random.random() <= pm:
                    child[gene_i] = random.randint(1, b)

            child_fitness, _ = fitness_of(child, b, k, p_mode)
            population2.append(child)
            evals += 1

            if child_fitness > best_fit:
                best_fit = child_fitness
                best_chrom = child[:]
            log.append((evals, best_fit))

        # If budget ended mid-generation, pad with old pop to keep size
        while len(population2) < p:
            idx = random.randint(0, len(population) - 1)
            population2.append(population[idx][:])

        population = population2
        fitness = [fitness_of(ch, b, k, p_mode)[0] for ch in population]

    # best_d recompute
    best_sums = [0.0] * b
    for i, gene in enumerate(best_chrom):
        w = (i + 1) if p_mode == "bpp1" else ((i + 1) ** 2) / 2.0
        best_sums[gene - 1] += w
    best_d = max(best_sums) - min(best_sums)

    # Plot progress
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

    # CSV append
    summary_csv = results_dir / f"results_{p_mode}.csv"
    new_file = not summary_csv.exists()
    with summary_csv.open("a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(
                [
                    "problem",
                    "population",
                    "bins_b",
                    "items_k",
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
                b,
                k,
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


# ----------------------------
# Extended Parameter Sweep (population/selection/mutation)
# ----------------------------
def run_extended_parameter_sweep(b, k, p_mode, seeds):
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
                        f"[SWEEP] {p_mode} p={p} t={t} pm={pm} xover={xover_type} budget={eval_budget} seed={seed}"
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


# ----------------------------
# Simple menu: single run or extended sweep
# ----------------------------
def main():
    print("Choose mode:")
    print("  1) Single run")
    print("  2) Extended parameter sweep (p, t, pm)")
    choice = input().strip()

    # Problem settings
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


if __name__ == "__main__":
    main()
