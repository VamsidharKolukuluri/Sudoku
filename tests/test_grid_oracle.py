import numpy as np
import pytest

from sudoku_ga.grid import format_grid, is_solution, parse_line, to_string
from sudoku_ga.oracle import solve, solve_exact


def test_parse_roundtrip(easy):
    s = to_string(easy[0])
    assert np.array_equal(parse_line(s), easy[0])
    assert np.array_equal(parse_line(s.replace(".", "0")), easy[0])


def test_parse_rejects_bad_length():
    with pytest.raises(ValueError):
        parse_line("123")


def test_instances_shapes(instances):
    shapes = {p.shape for p in instances}
    assert shapes == {(9, 9), (16, 16), (25, 25)}


def test_oracle_solutions_are_valid(easy, top95, instances):
    for p in easy[:5] + top95[:3] + instances:
        sol = solve(p)
        assert sol is not None and is_solution(sol, p)
        assert format_grid(sol)


def test_is_solution_detects_errors(easy):
    sol = solve(easy[0])
    bad = sol.copy()
    bad[0, [0, 1]] = bad[0, [1, 0]]  # row still a permutation, columns broken
    assert not is_solution(bad)
    other = sol.copy()
    free = np.argwhere(easy[0] == 0)[0]
    other[tuple(free)] = 0
    assert not is_solution(other)


def test_oracle_counts_multiple_solutions(instances):
    sols, _ = solve_exact(instances[0], count_limit=2)  # instance-1 is not unique
    assert len(sols) == 2 and all(is_solution(s, instances[0]) for s in sols)


def test_oracle_rejects_inconsistent_givens():
    p = np.zeros((9, 9), dtype=np.int8)
    p[0, 0] = p[0, 1] = 5
    assert solve(p) is None
