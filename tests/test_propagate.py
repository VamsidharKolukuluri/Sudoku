import numpy as np

from sudoku_ga.oracle import solve
from sudoku_ga.propagate import propagate


def _consistent_with(prop, sol):
    n = sol.shape[0]
    filled = prop.grid > 0
    assert np.array_equal(prop.grid[filled], sol[filled])
    rows, cols = np.indices((n, n))
    assert prop.domains[rows, cols, sol - 1].all(), "propagation removed a solution value"


def test_propagation_is_sound(easy, top95, instances):
    for p in easy[:15] + top95[:10] + [i for i in instances if (i > 0).any()]:
        prop = propagate(p)
        assert not prop.contradiction
        _consistent_with(prop, solve(p))


def test_singles_solve_most_easy_puzzles(easy):
    solved = sum(propagate(p).solved for p in easy)
    assert solved >= 35  # 40/50 with naked + hidden singles


def test_naked_single():
    p = np.zeros((9, 9), dtype=np.int8)
    p[0, :8] = [1, 2, 3, 4, 5, 6, 7, 8]
    prop = propagate(p)
    assert prop.grid[0, 8] == 9 and prop.forced >= 1


def test_hidden_single():
    # Digit 1 is excluded from every cell of box 0 except (0, 0).
    p = np.zeros((9, 9), dtype=np.int8)
    p[1, 3] = 1
    p[2, 6] = 1
    p[3, 1] = 1
    p[6, 2] = 1
    prop = propagate(p)
    assert prop.grid[0, 0] == 1


def test_no_singles_mode_fixes_nothing(easy):
    p = easy[0]
    prop = propagate(p, singles=False)
    assert np.array_equal(prop.grid, p) and prop.forced == 0
    # ...but domains still exclude the givens' digits from peers.
    assert prop.domains.sum() < propagate(np.zeros_like(p), singles=False).domains.sum()


def test_contradiction_detected():
    p = np.zeros((9, 9), dtype=np.int8)
    p[0, :8] = [1, 2, 3, 4, 5, 6, 7, 8]
    p[1, 8] = 9  # cell (0, 8) can now hold nothing
    assert propagate(p).contradiction
