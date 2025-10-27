# ADD COMMENTS
import random
import matplotlib.pyplot as plt
import os
import csv
from pathlib import Path

# Optional env overrides for automation (keep your defaults)
P_MODE = os.getenv("MODE", "bpp1")  # "bpp1" or "bpp2"
SEED = os.getenv("SEED")  # string or None
if SEED is not None:
    random.seed(int(SEED))
# else you already call random.seed() below; keep that as fallback

# Allow pm/t/pc/p/budget override via env for automation


# Results directory
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


# ----------------- your inputs -----------------
print("Enter b (number of bins):")
b = int(input())
print("Enter k (number of items):")
k = int(input())
print("Choose problem mode (1 for bpp1 or 2 for bpp2):")
BPP_MODE = "bpp1" if input() == "1" else "bpp2"
P_MODE = BPP_MODE  # for later use in plot titles and filenames
# then in fitness_of:
p = 100
pc = 0.8
print("Enter mutation probability pm (e.g., 0.1):")
pm = float(input())
print("Enter tournament size t (e.g., 3):")
t = int(input())
eval_budget = 10000
pm = float(os.getenv("PM", pm))
t = int(os.getenv("T", t))
pc = float(os.getenv("PC", pc))
p = int(os.getenv("POP", p))
eval_budget = int(os.getenv("BUDGET", eval_budget))

print("Enter a random seed (e.g. 101):")
seed_val = int(input())
random.seed(seed_val)
SEED = str(seed_val)  # so SEED is correct when you log CSV

# ----------------- helper(s) placed BEFORE use -----------------
def uniform_crossover(parent1, parent2):
    child = []
    for x in range(len(parent1)):
        coin = random.random()
        if coin >= 0.5:
            child.append(parent1[x])
        else:
            child.append(parent2[x])
    return child

def fitness_of(chromosome, b, k):
    sums = [0.0] * b
    for i in range(k):
        w = (i + 1) if P_MODE == "bpp1" else ((i + 1) ** 2) / 2.0
        sums[chromosome[i] - 1] += w
    d = max(sums) - min(sums)
    return 100.0 / (1.0 + d), d  # return both fitness and d

def tournament_selection(population, fitness, t):
    tournamentChromosome = []
    tournamentFitness = []
    for _ in range(t):
        chromIndex = random.randint(0, len(population) - 1)
        tournamentChromosome.append(population[chromIndex])
        tournamentFitness.append(fitness[chromIndex])
    return tournamentChromosome[tournamentFitness.index(max(tournamentFitness))][:]

# ----------------- init population (your style, no empty stray) -----------------
population = []
for x in range(p):
    population.append([])
    for w in range(k):
        population[x].append(random.randint(1, b))

# ----------------- initial fitness list (per your logic) -----------------
fitness = []
d_list = []
for chromosome in population:
    f, d = fitness_of(chromosome, b, k)
    fitness.append(f)
    d_list.append(d)

best = [max(fitness), population[fitness.index(max(fitness))]]

evals = p

# ----------------- GA loop (keep your logic, fix bugs) -----------------
log = []
while (evals < eval_budget):
    # FIX: start a new generation each time (reset population2 INSIDE the outer loop)
    population2 = []

    # keep your elitist copy
    population2.append(best[1])

    # inner loop: fill the rest of the generation under budget
    while (len(population2) < p and evals < eval_budget):
        # ----------------- parent1 via tournament -----------------
        # FIX: build tournament lists OUTSIDE the for-loop and APPEND inside
        parent1 = tournament_selection(population, fitness, t)
        # ----------------- parent2 via tournament -----------------
        parent2 = tournament_selection(population, fitness, t)  

        # crossover or copy (your logic)
        if (random.random() <= pc):
            child = uniform_crossover(parent1, parent2)
        else:
            # DO LATER MAKE BETTER PARENT (keeping your placeholder)
            child = parent1[:]

        # mutate (your logic)
        for x in range(len(child)):
            if (random.random() <= pm):
                child[x] = random.randint(1, b)

        # FIX: correct child fitness (was summing bin indices before)
        #      compute fitness 100/(1+d)
        sums = [0.0] * b
        for i in range(k):
            sums[child[i] - 1] += i + 1
        d = max(sums) - min(sums)
        childFitness, childD = fitness_of(child, b, k)
        population2.append(child)
        evals += 1

        # update best (your logic, but with correct childFitness)
        if (childFitness > best[0]):
            best[1] = child[:]
            best[0] = childFitness
        
        log.append((evals, best[0]))

        # (optional) progress prints
        # print(evals)
        # print(len(population2))

    # FIX: if budget hit mid-generation and we didn't fill to p,
    #      pad with survivors WITHOUT re-evaluating (keeps your eval semantics)
    if len(population2) < p:
        while len(population2) < p:
            idx = random.randint(0, len(population) - 1)
            population2.append(population[idx][:])

    # move to next generation
    population = population2

    # FIX: recompute fitness list for the new population for the next tournaments
    #      (per your logic, we do NOT increment evals here)
    fitness = []
    d_list = []
    for chromosome in population:
        f, d = fitness_of(chromosome, b, k)
        fitness.append(f)
        d_list.append(d)


# final best
print("Final best fitness:", best[0])
print("Final best chromosome (first 20 genes):", best[1][:20])
# Save progress plot
import matplotlib.pyplot as plt
xs, ys = zip(*log)
plt.figure()
plt.plot(xs, ys)
plt.xlabel('Evaluations')
plt.ylabel('Best Fitness')
plt.title(f"{P_MODE.upper()} progress (pm={pm}, t={t})")
plot_name = f"{P_MODE}_progress_pm{pm}_t{t}_seed{SEED or 'rnd'}.png"
plt.tight_layout()
plt.savefig(RESULTS_DIR / plot_name, dpi=200)
plt.close()

# Save a per-run summary row (append)
summary_csv = RESULTS_DIR / f"results_{P_MODE}.csv"
summary_csv_exists = summary_csv.exists()

# Re-compute best_d quickly from best chromosome
best_sums = [0.0]*b
for i, gene in enumerate(best[1]):
    w = (i + 1) if P_MODE == "bpp1" else ((i + 1) ** 2) / 2.0
    best_sums[gene - 1] += w
best_d = max(best_sums) - min(best_sums)

with summary_csv.open("a", newline="") as f:
    writer = csv.writer(f)
    if not summary_csv_exists:
        writer.writerow(["problem","p","pm","t","pc","eval_budget","seed","best_fitness","best_d","final_evals","plot"])
    writer.writerow([P_MODE, p, pm, t, pc, eval_budget, SEED or "rnd",
                     f"{best[0]:.10f}", f"{best_d:.10f}", len(xs) and xs[-1] or eval_budget, str(RESULTS_DIR / plot_name)])
