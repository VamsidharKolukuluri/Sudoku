"""Tests of the compiled solvers (cpp/acs_hybrid.cpp) and the study's analysis code.

The compiled tests need the binary built by ``cpp/build.sh`` and
``SUDOKU_ACS_BIN`` pointing at it; they are skipped otherwise.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from sudoku_ga.grid import is_solution
from sudoku_ga.hybrid import luby
from sudoku_ga.oracle import solve_exact

ROOT = Path(__file__).resolve().parents[1]
HAVE_BIN = bool(os.environ.get("SUDOKU_ACS_BIN")) and os.path.exists(
    os.environ.get("SUDOKU_ACS_BIN", "")
)
needs_bin = pytest.mark.skipif(not HAVE_BIN, reason="SUDOKU_ACS_BIN not built (cpp/build.sh)")


def _generated(n: int, limit: int = 4) -> list[np.ndarray]:
    rows = [json.loads(line) for line in (ROOT / "puzzles/generated/test.jsonl").open()]
    return [np.array(r["cells"], dtype=np.int8).reshape(n, n) for r in rows if r["n"] == n][:limit]


@needs_bin
def test_dfs_agrees_with_oracle(top95, instances):
    from sudoku_ga.compiled import run_cpp

    for pz in [*top95[:10], *instances, *_generated(9, 12), *_generated(16, 6)]:
        d = run_cpp(pz, "dfs", 20)
        sols, _ = solve_exact(pz) if pz.shape[0] == 9 else (None, 0)
        assert d["solved"] == 1 and is_solution(d["grid"], pz)
        if sols is not None:
            assert len(sols) == 1


@needs_bin
def test_count_matches_oracle(top95):
    from sudoku_ga.compiled import run_cpp

    rng = np.random.default_rng(0)
    for pz in top95[:6]:
        pz = pz.copy()
        givens = np.flatnonzero(pz)
        pz.ravel()[rng.choice(givens, size=5, replace=False)] = 0  # several solutions
        want, _ = solve_exact(pz, count_limit=40)
        d = run_cpp(pz, "count", 20, luby_unit=40)
        assert d["count"] == len(want)
    bad = top95[0].copy()
    r, c = np.argwhere(bad > 0)[0]
    j = (c + 1) % 9
    bad[r, j] = bad[r, c]  # two equal digits in a row: no solution
    assert run_cpp(bad, "count", 20, luby_unit=5)["count"] == 0


@needs_bin
@pytest.mark.parametrize("mode", ["acs", "colony", "guided", "interleaved"])
def test_modes_return_valid_solutions(mode, top95):
    from sudoku_ga.compiled import run_cpp

    for pz in [*top95[:3], *_generated(16, 3), *_generated(25, 2)[1:]]:
        d = run_cpp(pz, mode, 20, seed=3)
        assert d["solved"] == 1 and is_solution(d["grid"], pz)
        assert d["finisher"] in ("aco", "dfs")


@needs_bin
def test_guided_luby_budget_and_time_split():
    """Restart i stops at the first multiple of 64 above luby(i) * unit nodes."""
    from sudoku_ga.compiled import run_cpp

    rows = [json.loads(line) for line in (ROOT / "puzzles/generated/tuning.jsonl").open()]
    r = next(r for r in rows if r["n"] == 36)
    pz = np.array(r["cells"], dtype=np.int8).reshape(36, 36)
    d = run_cpp(pz, "interleaved", 3.0, seed=1, luby_unit=200)
    k = d["restarts"]
    assert k >= 3
    cut = lambda i: (luby(i) * 200 // 64 + 1) * 64  # noqa: E731
    full = sum(cut(i) for i in range(1, k + 1))
    assert full <= d["nodes"] <= full + cut(k + 1)
    assert d["cycles"] >= 1
    if not d["solved"]:  # equal-time rule: the colony catches up before each restart
        assert d["aco_time"] >= 0.3 * d["dfs_time"]


@needs_bin
def test_cap_is_enforced():
    from sudoku_ga.compiled import run_cpp

    rows = [json.loads(line) for line in (ROOT / "puzzles/generated/test.jsonl").open()]
    r = next(r for r in rows if r["n"] == 49)
    pz = np.array(r["cells"], dtype=np.int8).reshape(49, 49)
    d = run_cpp(pz, "guided", 1.0, seed=0)
    assert d["seconds"] < 3.0
    if d["solved"]:
        assert is_solution(d["grid"], pz)


# ---------------------------------------------------------------- analysis
def _analyze():
    spec = importlib.util.spec_from_file_location("analyze", ROOT / "bench/prereg/analyze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sign_test_and_holm():
    a = _analyze()
    assert a.sign_test(0, 0) == 1.0
    assert math.isclose(a.sign_test(15, 4), 0.01921, rel_tol=1e-3)
    assert math.isclose(a.sign_test(4, 15), a.sign_test(15, 4))
    assert a.sign_test(10, 9) == 1.0
    adj = a.holm({"H1": 0.01, "H2": 0.04, "H3": 0.03})
    assert adj == pytest.approx({"H1": 0.03, "H3": 0.06, "H2": 0.06})


def test_wilcoxon_and_median():
    a = _analyze()
    p, n = a.wilcoxon(np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]))
    assert n == 9 and p < 0.01
    p, _ = a.wilcoxon(np.array([1.0, -1.0, 2.0, -2.0]))
    assert p > 0.5
    # per-puzzle median of 5 runs = 3rd smallest, +inf counts as largest
    assert a.med([1.0, math.inf, 2.0, math.inf, 3.0]) == 3.0
    assert math.isinf(a.med([1.0, math.inf, 2.0, math.inf, math.inf]))
