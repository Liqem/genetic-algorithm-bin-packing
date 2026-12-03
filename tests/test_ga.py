import random

import pytest

import ga_code as ga


def test_fitness_perfectly_balanced():
    # 2 bins, 4 items, weights 1..4: {1,4} and {2,3} both sum to 5
    fit, d = ga.fitness_of([1, 2, 2, 1], b=2, k=4, p_mode="bpp1")
    assert d == 0
    assert fit == 100.0


def test_fitness_imbalance_bpp1():
    # all items in bin 1: loads are 10 and 0
    fit, d = ga.fitness_of([1, 1, 1, 1], b=2, k=4, p_mode="bpp1")
    assert d == 10
    assert fit == pytest.approx(100 / 11)


def test_fitness_bpp2_uses_quadratic_weights():
    # weights (i^2)/2 = 0.5, 2.0 -> loads 0.5 and 2.0
    _, d = ga.fitness_of([1, 2], b=2, k=2, p_mode="bpp2")
    assert d == pytest.approx(1.5)


def test_tournament_returns_copy_of_fittest_when_t_covers_population():
    random.seed(0)
    pop = [[1, 1], [2, 2], [1, 2]]
    fit = [1.0, 5.0, 2.0]
    winner = ga.tournament_selection(pop, fit, t=1000)
    assert winner == [2, 2]
    assert winner is not pop[1]


def test_uniform_crossover_genes_come_from_parents():
    random.seed(1)
    p1, p2 = [1] * 20, [2] * 20
    child = ga.uniform_crossover(p1, p2)
    assert len(child) == 20 and set(child) <= {1, 2}


def test_unknown_crossover_rejected():
    with pytest.raises(ValueError):
        ga.make_crossover("two_point")


def test_run_is_reproducible_and_improves(tmp_path, monkeypatch):
    monkeypatch.setattr(ga, "results_dir", tmp_path)
    kw = dict(p=20, pc=0.8, eval_budget=600, b=5, k=30, p_mode="bpp1", pm=0.02, t=3, xover_type="uniform")
    a = ga.run_single_trial(7, **kw)
    b = ga.run_single_trial(7, **kw)
    assert a == b
    # random assignment of 30 items is far from balanced; the GA should do much better
    random.seed(7)
    random_d = ga.fitness_of([random.randint(1, 5) for _ in range(30)], 5, 30, "bpp1")[1]
    assert a[1] <= random_d


def test_invalid_parameters_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(ga, "results_dir", tmp_path)
    with pytest.raises(ValueError):
        ga.run_single_trial(1, p=10, pc=2.0, eval_budget=100, b=2, k=4, p_mode="bpp1", pm=0.1, t=2, xover_type="uniform")


def test_cli_run_writes_results(tmp_path, monkeypatch):
    monkeypatch.setattr(ga, "results_dir", tmp_path)
    ga.main(["run", "--problem", "bpp1", "-b", "4", "-k", "20", "-p", "10",
             "--budget", "200", "--seeds", "1", "2"])
    lines = (tmp_path / "results_bpp1.csv").read_text().splitlines()
    assert lines[0].startswith("problem,p,pm,t")
    assert len(lines) == 3


def test_cli_rejects_missing_arguments():
    with pytest.raises(SystemExit):
        ga.main(["run", "--problem", "bpp1"])
