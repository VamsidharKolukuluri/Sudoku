"""Simulated annealing for Sudoku after Lewis (2007).

    R. Lewis, "Metaheuristics can solve sudoku puzzles", Journal of
    Heuristics 13(4):387-401, 2007, doi:10.1007/s10732-007-9012-8
    R. Lewis, "On the combination of constraint programming and stochastic
    search: the Sudoku case", Hybrid Metaheuristics (HM 2007), LNCS 4771,
    pp. 96-107, doi:10.1007/978-3-540-75514-2_8

* Representation: every box holds a permutation of 1..n (its givens plus its
  missing digits placed at random), so box constraints always hold.
* Move: pick a non-fixed cell uniformly at random, then a different
  non-fixed cell of the same box, and swap their digits.
* Cost: for every row and every column, the number of digits 1..n missing
  from it, summed; 0 = solved. Moves are delta-evaluated from per-row and
  per-column digit counts (only 2 rows and 2 columns change).
* Acceptance: improving or equal moves always, worse ones with
  ``exp(-delta / t)``.
* Initial temperature ``t0``: standard deviation of the cost over ``t0_moves``
  (100) random moves from the initial solution (journal paper; the count
  100 is from the LNCS paper).
* Cooling ``t <- alpha t`` with ``alpha = 0.99`` after each Markov chain of
  ``(#non-fixed cells)**2`` moves.
* Reheat after ``reheat_after = 20`` Markov chains "without improvement in
  cost": ``t <- t0`` and (journal version, ``restart_on_reheat=True``) a new
  random initial solution; the LNCS version only resets ``t``. The papers do
  not define "improvement" precisely; we count consecutive chains whose final
  cost is not lower than the previous chain's final cost. (Comparing with
  the best cost since the last reheat instead reheats every ~20 chains while
  the temperature is still high, so the search never cools; Lewis's Fig. 3
  shows runs that cool for millions of moves before one reheat.)
* ``propagation=True`` (default) applies the LNCS preprocessing: naked and
  hidden singles to a fixpoint before the search, so forced cells become
  fixed. ``propagation=False`` is the journal version (givens only).
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .common import RunResult, Timer
from .grid import box_size, is_solution
from .propagate import propagate


@dataclass
class SAConfig:
    alpha: float = 0.99
    reheat_after: int = 20  # Markov chains without improvement
    restart_on_reheat: bool = True
    t0_moves: int = 100
    propagation: bool = True
    report_every: int = 4096  # moves between callbacks / stop checks
    max_iterations: int = 10**12  # moves
    time_limit: float | None = None


class BoxProblem:
    """Box-permutation encoding shared by SA and ABC: setup, random fill, counts."""

    def __init__(self, puzzle: np.ndarray, propagation: bool, seed: int | None):
        self.puzzle = np.asarray(puzzle, dtype=np.int8)
        self.b = b = box_size(self.puzzle)
        self.n = n = b * b
        self.rng = random.Random(seed)
        prop = propagate(self.puzzle, singles=propagation)
        self.contradiction = prop.contradiction
        self.start = prop.grid.astype(np.int64).ravel().tolist()
        self.forced = int(prop.forced)
        self.fixed = [v != 0 for v in self.start]
        # Free cells per box and the box of every cell.
        self.box_of = [((i // n) // b) * b + (i % n) // b for i in range(n * n)]
        self.box_free: list[list[int]] = [[] for _ in range(n)]
        for i in range(n * n):
            if not self.fixed[i]:
                self.box_free[self.box_of[i]].append(i)
        # Cells that can move (a box with one free cell is already complete).
        self.free = [
            i for i in range(n * n) if not self.fixed[i] and len(self.box_free[self.box_of[i]]) > 1
        ]

    # ------------------------------------------------------------ helpers
    def _random_solution(self) -> list[int]:
        g = self.start[:]
        n = self.n
        for bx in range(n):
            cells = self.box_free[bx]
            if not cells:
                continue
            bb = self.b
            r0, c0 = (bx // bb) * bb, (bx % bb) * bb
            present = {g[(r0 + i // bb) * n + c0 + i % bb] for i in range(n)}
            missing = [v for v in range(1, n + 1) if v not in present]
            self.rng.shuffle(missing)
            for i, v in zip(cells, missing, strict=True):
                g[i] = v
        return g

    def _counts(self, g: list[int]) -> tuple[list[int], list[int], int]:
        n = self.n
        rowc = [0] * (n * (n + 1))
        colc = [0] * (n * (n + 1))
        for i, v in enumerate(g):
            r, c = divmod(i, n)
            rowc[r * (n + 1) + v] += 1
            colc[c * (n + 1) + v] += 1
        missing = sum(1 for x in range(n) for v in range(1, n + 1) if rowc[x * (n + 1) + v] == 0)
        missing += sum(1 for x in range(n) for v in range(1, n + 1) if colc[x * (n + 1) + v] == 0)
        return rowc, colc, missing


class SASudoku(BoxProblem):
    def __init__(self, puzzle: np.ndarray, config: SAConfig | None = None, seed: int | None = None):
        t = time.perf_counter()
        self.cfg = config or SAConfig()
        super().__init__(puzzle, self.cfg.propagation, seed)
        self.moves = 0
        self.setup_seconds = time.perf_counter() - t

    # ---------------------------------------------------------------- run
    def run(
        self,
        callback: Callable[[int, int, np.ndarray], bool | None] | None = None,
        stop=None,
    ) -> RunResult:
        cfg, n = self.cfg, self.n
        n1 = n + 1
        t0 = time.perf_counter() - self.setup_seconds
        timer = Timer(t0, cfg.time_limit, stop)
        rng = self.rng
        rand, randrange = rng.random, rng.randrange
        history: list[int] = []
        restarts = 0

        def as_grid(g: list[int]) -> np.ndarray:
            return np.array(g, dtype=np.int8).reshape(n, n)

        def result(solved, g, best, it, stopped=False) -> RunResult:
            return RunResult(
                solved=solved,
                grid=as_grid(g),
                best_cost=best,
                iterations=it,
                evals=self.moves,
                seconds=time.perf_counter() - t0,
                forced_cells=self.forced,
                history=history,
                stopped=stopped,
                restarts=restarts,
            )

        if self.contradiction:
            return result(False, self.start, 10**6, 0)
        g = self._random_solution()
        rowc, colc, cost = self._counts(g)
        if cost == 0 or not self.free:
            ok = cost == 0 and is_solution(as_grid(g), self.puzzle)
            if callback:
                callback(0, cost, as_grid(g))
            return result(ok, g, cost, 0)
        free, box_free, box_of = self.free, self.box_free, self.box_of
        nfree = len(free)

        def move() -> tuple[int, int, int]:
            """Propose a swap; return (a, b, delta) without applying it."""
            a = free[randrange(nfree)]
            cells = box_free[box_of[a]]
            bcell = cells[randrange(len(cells))]
            while bcell == a:
                bcell = cells[randrange(len(cells))]
            return a, bcell, delta(a, bcell)

        def delta(a: int, bcell: int) -> int:
            x, y = g[a], g[bcell]
            ra, ca = divmod(a, n)
            rb, cb = divmod(bcell, n)
            d = 0
            if ra != rb:  # row a loses x gains y, row b loses y gains x
                d += (rowc[ra * n1 + x] == 1) - (rowc[ra * n1 + y] == 0)
                d += (rowc[rb * n1 + y] == 1) - (rowc[rb * n1 + x] == 0)
            if ca != cb:
                d += (colc[ca * n1 + x] == 1) - (colc[ca * n1 + y] == 0)
                d += (colc[cb * n1 + y] == 1) - (colc[cb * n1 + x] == 0)
            return d

        def apply(a: int, bcell: int) -> None:
            x, y = g[a], g[bcell]
            ra, ca = divmod(a, n)
            rb, cb = divmod(bcell, n)
            rowc[ra * n1 + x] -= 1
            rowc[ra * n1 + y] += 1
            rowc[rb * n1 + y] -= 1
            rowc[rb * n1 + x] += 1
            colc[ca * n1 + x] -= 1
            colc[ca * n1 + y] += 1
            colc[cb * n1 + y] -= 1
            colc[cb * n1 + x] += 1
            g[a], g[bcell] = y, x

        def initial_temperature() -> float:
            nonlocal cost
            costs = []
            for _ in range(cfg.t0_moves):
                a, bcell, d = move()
                apply(a, bcell)
                cost += d
                costs.append(cost)
            m = sum(costs) / len(costs)
            return max(math.sqrt(sum((c - m) ** 2 for c in costs) / len(costs)), 1e-3)

        t_init = initial_temperature()
        temp = t_init
        best, best_g = cost, g[:]
        chain_start = cost  # cost at the end of the previous Markov chain
        chain_len = nfree * nfree
        in_chain, stale, block = 0, 0, 0
        report = cfg.report_every
        exp = math.exp
        while self.moves < cfg.max_iterations:
            for _ in range(report):
                a, bcell, d = move()
                if d <= 0 or rand() < exp(-d / temp):
                    apply(a, bcell)
                    cost += d
                    if cost < best:
                        best, best_g = cost, g[:]
                        if cost == 0:
                            break
                in_chain += 1
                if in_chain >= chain_len:
                    in_chain = 0
                    temp *= cfg.alpha
                    stale = 0 if cost < chain_start else stale + 1
                    chain_start = cost
                    if stale >= cfg.reheat_after:  # reheat
                        stale = 0
                        temp = t_init
                        restarts += 1
                        if cfg.restart_on_reheat:
                            g[:] = self._random_solution()
                            rowc[:], colc[:], cost = self._counts(g)
            self.moves += report
            block += 1
            history.append(cost)
            if best == 0:
                ok = is_solution(as_grid(best_g), self.puzzle)
                if callback:
                    callback(block, 0, as_grid(best_g))
                return result(ok, best_g, 0, block)
            if callback and callback(block, cost, as_grid(g)):
                return result(False, best_g, best, block, stopped=True)
            if timer.stopped():
                return result(False, best_g, best, block, stopped=True)
            if timer.expired(time.perf_counter()):
                break
        return result(False, best_g, best, block)


def solve(puzzle, seed=None, config: SAConfig | None = None, callback=None, stop=None) -> RunResult:
    return SASudoku(puzzle, config, seed).run(callback, stop)
