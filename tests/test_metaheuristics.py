"""ACO, SA and ABC: valid solutions, determinism, stop, and the generator."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from sudoku_ga import is_solution, propagate
from sudoku_ga.abc_bee import ABCConfig, ABCSudoku
from sudoku_ga.aco import ACOConfig, ACOSudoku
from sudoku_ga.cpboard import Board
from sudoku_ga.instances import generate, random_full_grid
from sudoku_ga.sa import SAConfig, SASudoku

SOLVERS = [
    (ACOSudoku, ACOConfig),
    (SASudoku, SAConfig),
    (ABCSudoku, ABCConfig),
]


@pytest.mark.parametrize("cls,cfg", SOLVERS)
def test_solves_small_instances(cls, cfg, easy, instances):
    for p in [easy[6], instances[9], generate(9, 0.4, 3)[0]]:  # 9x9, 16x16, generated
        r = cls(p, cfg(time_limit=20), seed=0).run()
        assert r.solved, (cls.__name__, r.best_cost)
        assert is_solution(r.grid, p)
        assert r.best_cost == 0


@pytest.mark.parametrize("cls,cfg", SOLVERS)
def test_deterministic_with_seed(cls, cfg, top95):
    def run(seed):
        hist = []
        r = cls(top95[12], cfg(max_iterations=30), seed=seed).run(
            lambda it, best, g: hist.append((it, best, g.tobytes())) and False
        )
        return hist, r.grid.tobytes(), r.best_cost

    assert run(5) == run(5)


@pytest.mark.parametrize("cls,cfg", SOLVERS)
def test_callback_and_event_stop(cls, cfg):
    puzzle = generate(25, 0.45, 11)[0]  # hard region: none of them solves it in 0.5 s
    r = cls(puzzle, cfg(), seed=0).run(lambda *_: True)
    assert r.stopped and not r.solved
    ev = threading.Event()
    threading.Timer(0.3, ev.set).start()
    r = cls(puzzle, cfg(time_limit=30), seed=0).run(stop=ev)
    assert r.stopped and r.seconds < 3


@pytest.mark.parametrize("cls,cfg", SOLVERS)
def test_time_limit_respected(cls, cfg):
    puzzle = generate(25, 0.45, 11)[0]
    r = cls(puzzle, cfg(time_limit=0.5), seed=1).run()
    assert r.seconds < 3
    assert r.solved == bool(is_solution(r.grid, puzzle))


def test_cpboard_matches_numpy_propagation(easy, top95, instances):
    for p in easy[:20] + top95[:20] + instances:
        assert np.array_equal(Board.from_grid(p).grid(), propagate(p).grid)


def test_generator_is_seeded_and_valid():
    for n in (9, 16, 25):
        p1, f1 = generate(n, 0.4, 7)
        p2, f2 = generate(n, 0.4, 7)
        assert np.array_equal(p1, p2) and np.array_equal(f1, f2)
        assert is_solution(f1)
        given = p1 > 0
        assert np.array_equal(p1[given], f1[given])
        assert 0.25 < given.mean() < 0.55
    assert is_solution(random_full_grid(36, np.random.default_rng(0)))
