import numpy as np
import pytest

from sudoku_ga import GAConfig, MemeticSudokuGA, conflicts, is_solution, propagate, solve
from sudoku_ga.oracle import solve as exact


def _naive_conflicts(g):
    n = g.shape[0]
    b = int(n**0.5)
    total = 0
    for c in range(n):
        total += n - len(set(g[:, c].tolist()))
    for br in range(0, n, b):
        for bc in range(0, n, b):
            total += n - len(set(g[br : br + b, bc : bc + b].ravel().tolist()))
    return total


def _check_invariants(ga, pop):
    fixed = ga.fixed
    n = ga.n
    for ind in pop:
        assert np.array_equal(ind[fixed], ga.prop.grid[fixed])
        assert (np.sort(ind, axis=1) == np.arange(1, n + 1)).all()


@pytest.fixture
def ga(top95):
    return MemeticSudokuGA(top95[0], GAConfig(pop_size=40, elites=5), seed=7)


def test_fitness_matches_naive(ga):
    pop = ga.init_population(20)
    assert np.array_equal(conflicts(pop), [_naive_conflicts(g) for g in pop])


def test_fitness_zero_iff_solution(top95, instances):
    for p in [top95[0], instances[9]]:  # 9x9 and 16x16
        sol = exact(p)
        assert conflicts(sol)[0] == 0
        bad = sol.copy()
        bad[0, [0, 1]] = bad[0, [1, 0]]
        assert conflicts(bad)[0] > 0


def test_operators_preserve_row_permutations_and_givens(ga):
    pop = ga.init_population(40)
    _check_invariants(ga, pop)
    kids = ga.crossover(pop[:20], pop[20:])
    _check_invariants(ga, kids)
    ga.mutate(kids, strength=3.0)
    _check_invariants(ga, kids)
    ga.local_search(kids, steps=10, sideways=3)
    _check_invariants(ga, kids)


def test_mutation_never_leaves_domains(ga):
    pop = ga.init_population(40)
    rows, cols = np.indices((9, 9))

    def outside(p):
        return (~ga.domains[rows, cols, p - 1]).sum(axis=(1, 2))

    before = outside(pop)
    ga.mutate(pop, strength=5.0)
    assert (outside(pop) <= before).all()


def test_local_search_never_worsens(ga):
    pop = ga.init_population(30)
    before = conflicts(pop)
    ga.local_search(pop, steps=20)
    assert (conflicts(pop) <= before).all()
    assert (conflicts(pop) < before).any()


def test_solution_matches_oracle(easy):
    hard_ones = [p for p in easy if not propagate(p).solved][:3]
    for p in hard_ones:
        r = solve(p, seed=0, config=GAConfig(time_limit=30))
        assert r.solved and is_solution(r.grid, p)
        assert np.array_equal(r.grid, exact(p))  # unique-solution puzzles
        assert r.generations > 0 and r.fitness_evals > 0


def test_seed_reproducibility(easy):
    p = next(p for p in easy if not propagate(p).solved)
    a = solve(p, seed=3, config=GAConfig(max_generations=60))
    b = solve(p, seed=3, config=GAConfig(max_generations=60))
    assert a.history == b.history and a.fitness_evals == b.fitness_evals


def test_propagation_only_path(instances):
    r = solve(instances[1], seed=0)  # instance-2 is finished by singles
    assert r.solved and r.solved_by_propagation and r.generations == 0


def test_large_instances_solve(instances):
    for p in instances[9:]:
        r = solve(p, seed=0, config=GAConfig(time_limit=30))
        assert r.solved and is_solution(r.grid, p)


def test_ga_runs_on_16x16_without_propagation(instances):
    p = instances[14]  # instance-15, 16x16
    r = solve(p, seed=0, config=GAConfig(propagation=False, time_limit=30))
    assert r.solved and is_solution(r.grid, p) and r.generations >= 1


def test_callback_can_stop_run(top95):
    from sudoku_ga import GAConfig, MemeticSudokuGA

    ga = MemeticSudokuGA(top95[12], GAConfig(max_generations=10_000), seed=0)
    res = ga.run(callback=lambda gen, best, grid: gen >= 4)
    assert res.stopped and not res.solved
    assert res.generations == 5
    assert res.best_fitness == min(res.history)
