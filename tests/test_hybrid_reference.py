"""Hybrids, stronger exact references and the CLI solver switch."""

from __future__ import annotations

import json
import threading

import numpy as np
import pytest

from sudoku_ga import is_solution
from sudoku_ga.cli import main
from sudoku_ga.hybrid import MODES, HybridConfig, HybridSudoku, luby, ordered_dfs
from sudoku_ga.instances import generate
from sudoku_ga.oracle import solve_exact
from sudoku_ga.reference import solve_dfs_prop, solve_dlx, timed


def test_luby_sequence():
    assert [luby(i) for i in range(1, 16)] == [1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8]


def test_ordered_dfs_matches_baseline(top95, instances):
    # With the default (ascending) order it is the baseline search: same nodes, same grid.
    for p in top95[10:14] + instances[:3]:
        sols, nodes = solve_exact(p)
        sol, n2, status = ordered_dfs(p, None, None, lambda *_: False)
        assert status == "solved" and n2 == nodes and np.array_equal(sol, sols[0])


@pytest.mark.parametrize("mode", MODES)
def test_hybrids_solve_and_are_deterministic(mode, top95):
    p = top95[12]
    r1 = HybridSudoku(p, HybridConfig(mode=mode, time_limit=20), seed=3).run()
    assert r1.solved and is_solution(r1.grid, p)
    if not mode.startswith("portfolio"):  # thread races are not reproducible
        r2 = HybridSudoku(p, HybridConfig(mode=mode, time_limit=20), seed=3).run()
        assert np.array_equal(r1.grid, r2.grid) and r1.nodes == r2.nodes


@pytest.mark.parametrize("mode", MODES)
def test_hybrid_stop(mode):
    p = generate(36, 0.45, 5)[0]
    ev = threading.Event()
    threading.Timer(0.3, ev.set).start()
    r = HybridSudoku(p, HybridConfig(mode=mode, time_limit=30), seed=0).run(stop=ev)
    assert r.solved or (r.stopped and r.seconds < 3)


def test_restarts_are_complete_on_small_puzzles(top95):
    cfg = HybridConfig(mode="restarts", luby_unit=100, time_limit=20)  # tiny cutoffs
    r = HybridSudoku(top95[12], cfg, seed=0).run()
    assert r.solved and r.restarts > 0


def test_reference_solvers(top95, instances):
    for fn in (solve_dlx, solve_dfs_prop):
        for p in top95[10:13] + instances[9:11]:
            r = timed(fn, p, 20)
            assert r["grid"] is not None and is_solution(r["grid"], p)
    bad = np.zeros((9, 9), dtype=np.int8)
    bad[0, :2] = 5
    assert solve_dlx(bad)[0] is None


def test_sat_reference(top95):
    pytest.importorskip("pysat")
    from sudoku_ga.reference import solve_sat, solve_sat_capped

    p = generate(25, 0.45, 1)[0]
    g, _, secs = solve_sat(p)
    assert is_solution(g, p) and secs > 0
    r = solve_sat_capped(top95[12], 20)
    assert not r["stopped"] and is_solution(r["grid"], top95[12])
    r = solve_sat_capped(generate(36, 0.45, 101)[0], 0.01)  # cannot finish in 10 ms
    assert r["stopped"] and r["grid"] is None


@pytest.mark.parametrize("solver", ["oracle", "aco", "sa", "h-restarts"])
def test_cli_solver_switch(solver, capsys):
    line = "4.....8.5.3..........7......2.....6.....8.4......1.......6.3.7.5..2.....1.4......"
    code = main(["solve", line, "--solver", solver, "--time-limit", "20", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["solver"] == solver and out["valid"] == out["solved"]
    assert code == (0 if out["solved"] else 1)
    if solver != "sa":
        assert out["solved"]


@pytest.mark.parametrize("mode", ["prop-restarts", "prop-guided-restarts", "prop-interleaved"])
def test_prop_hybrids(mode, top95):
    from sudoku_ga.hybrid_prop import PropHybridSudoku, ordered_prop_dfs

    p = top95[12]
    r = PropHybridSudoku(p, HybridConfig(mode=mode, time_limit=20), seed=1).run()
    assert r.solved and is_solution(r.grid, p)
    sol, _, status = ordered_prop_dfs(p, None, None, lambda *_: False)
    assert status == "solved" and is_solution(sol, p)
    big = generate(36, 0.45, 5)[0]
    ev = threading.Event()
    threading.Timer(0.3, ev.set).start()
    r = PropHybridSudoku(big, HybridConfig(mode=mode, time_limit=30), seed=0).run(stop=ev)
    assert r.solved or (r.stopped and r.seconds < 3)
