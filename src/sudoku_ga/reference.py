"""Stronger exact solvers, used only as *context* in the large-instance benchmark.

The baseline that the randomised methods are compared against is
``oracle.solve_exact`` (plain DFS + MRV). These two are stronger exact
methods, so that a "win" over the baseline can be put in perspective:

* ``solve_dlx``: Knuth's Algorithm X on the exact-cover formulation
  (cell / row-digit / column-digit / box-digit constraints), choosing the
  column with the fewest rows (MRV over all four constraint kinds, which
  includes hidden singles). Pure Python, dict-of-sets representation (the
  well-known formulation popularised by Ali Assaf), iterative so 49x49
  does not hit the recursion limit. It is Algorithm X, not a pointer-based
  dancing-links implementation; the search tree is the same.
* ``solve_dfs_prop``: DFS + MRV with naked/hidden-singles propagation after
  every assignment (``cpboard.Board``), i.e. the baseline plus the same
  propagation the ant colony gets; it separates "propagation" from "ants".
* ``solve_sat``: the standard SAT encoding (every cell / unit-digit at least
  once, at most once pairwise, givens as unit clauses) solved by CaDiCaL
  1.9.5 through PySAT (``uv sync --group bench``). A compiled CDCL solver,
  so it is not a like-for-like comparison with the Python solvers.

``solve_dlx`` and ``solve_dfs_prop`` return ``(grid or None, work, stopped)``
and poll a ``stop()`` predicate; the SAT solver cannot be interrupted through
PySAT, so the benchmark runs it in a child process killed at the cap
(``solve_sat_capped``).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections.abc import Callable

import numpy as np

from .grid import box_size


def solve_dlx(
    puzzle: np.ndarray, stop: Callable[[], bool] | None = None
) -> tuple[np.ndarray | None, int, bool]:
    puzzle = np.asarray(puzzle)
    b = box_size(puzzle)
    n = b * b
    # Rows of the exact-cover matrix: (r, c, v); columns are tuples.
    Y: dict[tuple[int, int, int], list[tuple]] = {}
    for r in range(n):
        for c in range(n):
            bx = (r // b) * b + c // b
            for v in range(1, n + 1):
                Y[(r, c, v)] = [("rc", r, c), ("rn", r, v), ("cn", c, v), ("bn", bx, v)]
    X: dict[tuple, set] = {}
    for row, cols in Y.items():
        for col in cols:
            X.setdefault(col, set()).add(row)

    def select(row):
        removed = []
        for j in Y[row]:
            for i in X[j]:
                for k in Y[i]:
                    if k != j:
                        X[k].remove(i)
            removed.append(X.pop(j))
        return removed

    def deselect(row, removed):
        for j in reversed(Y[row]):
            X[j] = removed.pop()
            for i in X[j]:
                for k in Y[i]:
                    if k != j:
                        X[k].add(i)

    solution = []
    for (r, c), v in np.ndenumerate(puzzle):
        if v:
            row = (r, c, int(v))
            if any(col not in X or row not in X[col] for col in Y[row]):
                return None, 0, False  # inconsistent givens
            select(row)
            solution.append(row)
    nodes = 0
    # Iterative search: stack of (candidate rows, index, removed of the current choice).
    stack: list[list] = []

    def open_frame() -> bool:
        if not X:
            return True
        col = min(X, key=lambda k: len(X[k]))
        stack.append([sorted(X[col]), 0, None])
        return False

    if open_frame():
        return _dlx_grid(solution, n), nodes, False
    while stack:
        frame = stack[-1]
        cands, idx, removed = frame
        if removed is not None:  # undo the previous choice of this frame
            deselect(solution.pop(), removed)
            frame[2] = None
        if idx >= len(cands):
            stack.pop()
            continue
        row = cands[idx]
        frame[1] = idx + 1
        frame[2] = select(row)
        solution.append(row)
        nodes += 1
        if stop is not None and nodes % 1024 == 0 and stop():
            return None, nodes, True
        if open_frame():
            return _dlx_grid(solution, n), nodes, False
    return None, nodes, False


def solve_dfs_prop(
    puzzle: np.ndarray, stop: Callable[[], bool] | None = None
) -> tuple[np.ndarray | None, int, bool]:
    """DFS + MRV with naked/hidden-singles propagation after every assignment.

    The same propagation the ant colony uses (``cpboard.Board``), with
    ascending value order and copy-on-branch; this is the kind of
    backtracking baseline ("BS") Lloyd & Amos compare against.
    """
    import sys

    from .cpboard import Board

    board = Board.from_grid(np.asarray(puzzle))
    n = board.n
    nodes = [0]
    if sys.getrecursionlimit() < n * n + 200:
        sys.setrecursionlimit(n * n + 200)

    class _Stop(Exception):
        pass

    def search(bd: Board) -> Board | None:
        dom = bd.dom
        best_i, best_c = -1, n + 1
        for i, d in enumerate(dom):
            if d == 0:
                return None
            if d & (d - 1):
                c = d.bit_count()
                if c < best_c:
                    best_i, best_c = i, c
        if best_i < 0:
            return bd
        d = dom[best_i]
        for k in range(n):
            if d >> k & 1:
                nodes[0] += 1
                if stop is not None and nodes[0] % 256 == 0 and stop():
                    raise _Stop
                child = bd.copy()
                child.assign(best_i, k)
                got = search(child)
                if got is not None:
                    return got
        return None

    try:
        got = search(board)
    except _Stop:
        return None, nodes[0], True
    return (got.grid() if got is not None else None), nodes[0], False


def _dlx_grid(solution, n) -> np.ndarray:
    g = np.zeros((n, n), dtype=np.int8)
    for r, c, v in solution:
        g[r, c] = v
    return g


def sat_clauses(puzzle: np.ndarray) -> tuple[list[list[int]], Callable[[int, int, int], int]]:
    puzzle = np.asarray(puzzle)
    b = box_size(puzzle)
    n = b * b

    def var(r: int, c: int, v: int) -> int:  # v in 0..n-1
        return (r * n + c) * n + v + 1

    clauses: list[list[int]] = []
    units = []
    for k in range(n):
        units.append([(k, c) for c in range(n)])
        units.append([(r, k) for r in range(n)])
        br, bc = (k // b) * b, (k % b) * b
        units.append([(br + i // b, bc + i % b) for i in range(n)])
    for r in range(n):
        for c in range(n):
            lits = [var(r, c, v) for v in range(n)]
            clauses.append(lits)
            clauses += [[-lits[i], -lits[j]] for i in range(n) for j in range(i + 1, n)]
    for cells in units:
        for v in range(n):
            lits = [var(r, c, v) for r, c in cells]
            clauses.append(lits)
            clauses += [[-lits[i], -lits[j]] for i in range(n) for j in range(i + 1, n)]
    for (r, c), v in np.ndenumerate(puzzle):
        if v:
            clauses.append([var(r, c, int(v) - 1)])
    return clauses, var


def solve_sat(puzzle: np.ndarray) -> tuple[np.ndarray | None, int, float]:
    """Solve in-process with CaDiCaL; returns ``(grid or None, conflicts, seconds)``.

    PySAT's CaDiCaL binding cannot be interrupted, so use
    ``solve_sat_capped`` when a time cap matters.
    """
    from pysat.solvers import Solver  # optional dependency (bench group)

    t0 = time.perf_counter()
    puzzle = np.asarray(puzzle)
    n = puzzle.shape[0]
    clauses, var = sat_clauses(puzzle)
    with Solver(name="cadical195", bootstrap_with=clauses) as s:
        ok = s.solve()
        stats = s.accum_stats() or {}
        work = int(stats.get("conflicts", 0))
        model = set(lit for lit in s.get_model() if lit > 0) if ok else set()
    if not ok:
        return None, work, time.perf_counter() - t0
    g = np.zeros((n, n), dtype=np.int8)
    for r in range(n):
        for c in range(n):
            for v in range(n):
                if var(r, c, v) in model:
                    g[r, c] = v + 1
    return g, work, time.perf_counter() - t0


def _sat_child() -> None:
    data = json.loads(sys.stdin.read())
    n = int(round(len(data) ** 0.5))
    g, work, secs = solve_sat(np.array(data, dtype=np.int8).reshape(n, n))
    print(json.dumps({"grid": None if g is None else g.ravel().tolist(), "work": work,
                      "seconds": secs}))  # fmt: skip


def solve_sat_capped(puzzle: np.ndarray, limit: float) -> dict:
    """``solve_sat`` in a child process that is killed after ``limit`` seconds.

    ``seconds`` is measured inside the child (encoding + solving, without
    interpreter start-up); a run counts only if it finished within ``limit``.
    """
    puzzle = np.asarray(puzzle)
    code = "from sudoku_ga.reference import _sat_child; _sat_child()"
    try:
        out = subprocess.run(
            [sys.executable, "-c", code],
            input=json.dumps(puzzle.ravel().tolist()),
            capture_output=True,
            text=True,
            timeout=limit + 3.0,  # + start-up allowance; the cap is checked below
            check=True,
        )
    except subprocess.TimeoutExpired:
        return {"grid": None, "work": 0, "stopped": True, "seconds": limit}
    d = json.loads(out.stdout)
    n = puzzle.shape[0]
    grid = None if d["grid"] is None else np.array(d["grid"], dtype=np.int8).reshape(n, n)
    if d["seconds"] > limit:
        return {"grid": None, "work": d["work"], "stopped": True, "seconds": limit}
    return {"grid": grid, "work": d["work"], "stopped": False, "seconds": d["seconds"]}


def timed(fn, puzzle: np.ndarray, limit: float, stop_event=None) -> dict:
    """Run a reference solver with a wall-clock cap; return a result dict."""
    t0 = time.perf_counter()

    def stop() -> bool:
        return time.perf_counter() - t0 > limit or (stop_event is not None and stop_event.is_set())

    grid, work, stopped = fn(puzzle, stop)
    return {"grid": grid, "work": work, "stopped": stopped, "seconds": time.perf_counter() - t0}
