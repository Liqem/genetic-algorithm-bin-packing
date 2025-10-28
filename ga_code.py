import random
import matplotlib.pyplot as plt
import os
import csv
from pathlib import Path

# Results directory
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)


#Number of chromosomes in population(p), crossover probability(pc) and evaluation budget(eval_budget)
p = 100
pc = 0.8
eval_budget = 10000

# Inputs for the GA run; number of bins(b), items(k), problem mode, mutation probabilty(pm), tournament size(t), number of runs(num_runs)
print("Enter b (number of bins):")
b = int(input())

print("Enter k (number of items):")
k = int(input())

print("Choose problem mode (1 for bpp1 or 2 for bpp2):")
mode_in = input().strip()
p_mode = "bpp1" if mode_in == "1" else "bpp2"

print("Enter mutation probability pm (e.g., 0.01 or 0.05):")
pm = float(input())

print("Enter tournament size t (e.g., 3 or 7):")
t = int(input())

print("How many runs (trials) for this config?")
num_runs = int(input())

# Crossover function; uniform crossover implementation by gene selection from either parent with equal probability
def uniform_crossover(parent1, parent2):
    child = []
    for x in range(len(parent1)):
        # Adding a gene from either parent with 50% chance
        if random.random() >= 0.5:
            child.append(parent1[x])
        else:
            child.append(parent2[x])
    return child

# Fitness function; computes fitness based on bin load imbalance
def fitness_of(chromosome, b, k, p_mode):
    # Compute bin loads
    sums = [0.0] * b
    for i in range(k):
        # weight calculation differs between BPP1 and BPP2
        if p_mode == "bpp1":
            w = (i + 1)
        else:
            w = ((i + 1) ** 2) / 2.0
        sums[chromosome[i] - 1] += w
    d = max(sums) - min(sums)
    return 100.0 / (1.0 + d), d

# Tournament selection function; selects the best chromosome from a random sample of size t and returns a copy
def tournament_selection(population, fitness, t):
    tournament_chromosome = []
    tournament_fitness = []
    # Select t random chromosomes for the tournament
    for _ in range(t):
        chrom_index = random.randint(0, len(population) - 1)
        tournament_chromosome.append(population[chrom_index])
        tournament_fitness.append(fitness[chrom_index])
    # Return the chromosome with the highest fitness from the tournament
    return tournament_chromosome[tournament_fitness.index(max(tournament_fitness))][:]

# Single trial run function; runs the GA for one seed value and logs results
def run_single_trial(seed_val):
    random.seed(seed_val)
    # Create initial population by random assignment of items to bins
    population = []
    for _ in range(p):
        individual = []
        for _ in range(k):
            individual.append(random.randint(1, b))
        population.append(individual)

    # Calculate initial fitness values using the fitness function
    fitness = []
    d_list = []
    for chromosome in population:
        f, d = fitness_of(chromosome, b, k, p_mode)
        fitness.append(f)
        d_list.append(d)

    # identify initial best chromosome and fitness
    best_fit = max(fitness)
    best_chrom = population[fitness.index(best_fit)][:]
    evals = p

    # Tracking log for plotting
    log = []
    log.append((evals, best_fit))

    # Main GA loop for generations until evaluation budget is reached
    while evals < eval_budget:
        # New generation population starts with best chromosome
        population2 = [best_chrom[:]]

        # Fill the rest of the new population by selecting 2 parents, performing crossover and mutation
        while len(population2) < p and evals < eval_budget:
            # parent selection
            parent1 = tournament_selection(population, fitness, t)
            parent2 = tournament_selection(population, fitness, t)
            
            if random.random() <= pc:
                child = uniform_crossover(parent1, parent2)
            else:
                child = parent1[:]

            for gene_i in range(len(child)):
                if random.random() <= pm:
                    child[gene_i] = random.randint(1, b)

            # Evaluate child fitness and update global best if needed
            child_fitness, child_d = fitness_of(child, b, k, p_mode)
            population2.append(child)
            evals += 1

            if child_fitness > best_fit:
                best_fit = child_fitness
                best_chrom = child[:]

            # Log current best fitness for plotting
            log.append((evals, best_fit))

        # If population2 is still not full (due to eval_budget), fill randomly from current population
        while len(population2) < p:
            idx = random.randint(0, len(population) - 1)
            population2.append(population[idx][:])

        # Update population for next generation
        population = population2

        # Calculate fitness for new population
        fitness = []
        d_list = []
        for chromosome in population:
            f, d = fitness_of(chromosome, b, k, p_mode)
            fitness.append(f)
            d_list.append(d)

    # Calculate best difference for final best chromosome
    best_sums = [0.0] * b
    for i, gene in enumerate(best_chrom):
        if p_mode == "bpp1":
            w = (i + 1)
        else:
            w = ((i + 1) ** 2) / 2.0
        best_sums[gene - 1] += w
    best_d = max(best_sums) - min(best_sums)

    # Save plot of fitness over evaluations and log results to CSV
    xs, ys = zip(*log)
    plt.figure()
    plt.plot(xs, ys)
    plt.xlabel('Evaluations')
    plt.ylabel('Best Fitness')
    plt.title(f"{p_mode.upper()} progress (pm={pm}, t={t}, seed={seed_val})")
    plot_name = f"{p_mode}_pm{pm}_t{t}_seed{seed_val}.png"
    plt.tight_layout()
    plt.savefig(results_dir / plot_name, dpi=200)
    plt.close()

    summary_csv = results_dir / f"results_{p_mode}.csv"
    new_file = not summary_csv.exists()

    with summary_csv.open("a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow([
                "problem","p","pm","t","pc","eval_budget","seed",
                "best_fitness","best_d","final_evals","plot"
            ])
        writer.writerow([
            p_mode, p, pm, t, pc, eval_budget, seed_val,
            f"{best_fit:.10f}", f"{best_d:.10f}",
            xs[-1], str(results_dir / plot_name)
        ])

    # Print summary as a confirmation check
    print(f"[DONE seed={seed_val}] best_fitness={best_fit}, best_d={best_d}")
    return best_fit, best_d, best_chrom[:]

# Main execution loop for the specified number of runs
for _ in range(num_runs):
    print("Enter a random seed for this trial (e.g. 101, then 102, ...):")
    seed_val = int(input())
    best_fit, best_d, best_chrom = run_single_trial(seed_val)
    print("Final best fitness:", best_fit)
    print("Final best chromosome (first 20 genes):", best_chrom[:20])
    print("---")
