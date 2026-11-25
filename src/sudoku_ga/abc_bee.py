"""Artificial bee colony (ABC) for Sudoku, in the spirit of Pacurib et al. (2009).

    J. A. Pacurib, G. M. M. Seno, J. P. T. Yusiong, "Solving Sudoku Puzzles
    Using Improved Artificial Bee Colony Algorithm", 4th Int. Conf. on
    Innovative Computing, Information and Control (ICICIC 2009),
    pp. 885-888, doi:10.1109/ICICIC.2009.334

**Caveat.** The full text of that paper is not openly available and we could
not read it, so this is *not* a verified reproduction: its specific
"improvements", parameter values and results are unverified. What follows
is Karaboga's standard ABC (employed / onlooker / scout bees, a ``limit``
on unimproved trials) applied to the same box-permutation encoding and
row+column cost as Lewis's SA (``sa.BoxProblem``), which is how ABC for
Sudoku is usually described. It is included as a data point only.

* Food source: a grid whose boxes are permutations (givens fixed).
* Neighbour of source ``x_i`` (employed and onlooker bees): pick a free cell
  ``j`` and a random other source ``x_k``; the target digit is
  ``v = round(x_ij + phi (x_ij - x_kj))``, ``phi ~ U[-1, 1]``, clipped to
  1..n. If ``v`` sits in another free cell of the same box the two cells are
  swapped (the permutation stays valid); otherwise a random free cell of
  the box is used. Greedy replacement: the neighbour is kept only if its
  cost is strictly lower (else the source's trial counter grows).
* Onlookers pick sources with probability proportional to
  ``1 / (1 + cost)``.
* Scout: the source with the most trials is re-initialised at random once
  its trials exceed ``limit``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .common import RunResult, Timer
from .grid import is_solution
from .sa import BoxProblem


@dataclass
class ABCConfig:
    colony: int = 100  # employed + onlooker bees; food sources = colony // 2
    limit: int | None = None  # default: food sources * free cells (Karaboga)
    propagation: bool = True
    report_every: int = 20  # cycles between callbacks / stop checks
    max_iterations: int = 10**9  # cycles
    time_limit: float | None = None


class _Source:
    __slots__ = ("g", "rowc", "colc", "cost", "trials")


class ABCSudoku(BoxProblem):
    def __init__(
        self, puzzle: np.ndarray, config: ABCConfig | None = None, seed: int | None = None
    ):
        t = time.perf_counter()
        self.cfg = config or ABCConfig()
        super().__init__(puzzle, self.cfg.propagation, seed)
        self.sn = max(2, self.cfg.colony // 2)
        self.limit = self.cfg.limit or self.sn * max(1, len(self.free))
        self.evals = 0
        self.setup_seconds = time.perf_counter() - t

    def _new_source(self) -> _Source:
        s = _Source()
        s.g = self._random_solution()
        s.rowc, s.colc, s.cost = self._counts(s.g)
        s.trials = 0
        return s

    def _try_neighbour(self, s: _Source, other: _Source) -> bool:
        """One ABC neighbour move on ``s`` (in place if accepted)."""
        rng, n = self.rng, self.n
        n1 = n + 1
        g = s.g
        a = self.free[rng.randrange(len(self.free))]
        cells = self.box_free[self.box_of[a]]
        v = round(g[a] + rng.uniform(-1.0, 1.0) * (g[a] - other.g[a]))
        v = min(max(v, 1), n)
        bcell = next((c for c in cells if g[c] == v and c != a), -1)
        if bcell < 0:
            bcell = cells[rng.randrange(len(cells))]
            while bcell == a:
                bcell = cells[rng.randrange(len(cells))]
        x, y = g[a], g[bcell]
        ra, ca = divmod(a, n)
        rb, cb = divmod(bcell, n)
        rowc, colc = s.rowc, s.colc
        d = 0
        if ra != rb:
            d += (rowc[ra * n1 + x] == 1) - (rowc[ra * n1 + y] == 0)
            d += (rowc[rb * n1 + y] == 1) - (rowc[rb * n1 + x] == 0)
        if ca != cb:
            d += (colc[ca * n1 + x] == 1) - (colc[ca * n1 + y] == 0)
            d += (colc[cb * n1 + y] == 1) - (colc[cb * n1 + x] == 0)
        self.evals += 1
        if d < 0:
            rowc[ra * n1 + x] -= 1
            rowc[ra * n1 + y] += 1
            rowc[rb * n1 + y] -= 1
            rowc[rb * n1 + x] += 1
            colc[ca * n1 + x] -= 1
            colc[ca * n1 + y] += 1
            colc[cb * n1 + y] -= 1
            colc[cb * n1 + x] += 1
            g[a], g[bcell] = y, x
            s.cost += d
            s.trials = 0
            return True
        s.trials += 1
        return False

    def run(
        self,
        callback: Callable[[int, int, np.ndarray], bool | None] | None = None,
        stop=None,
    ) -> RunResult:
        cfg, n = self.cfg, self.n
        t0 = time.perf_counter() - self.setup_seconds
        timer = Timer(t0, cfg.time_limit, stop)
        rng = self.rng
        history: list[int] = []
        scouts = 0

        def as_grid(g):
            return np.array(g, dtype=np.int8).reshape(n, n)

        best_cost, best_g = 10**6, self.start

        def result(solved, it, stopped=False):
            return RunResult(
                solved=solved,
                grid=as_grid(best_g),
                best_cost=best_cost,
                iterations=it,
                evals=self.evals,
                seconds=time.perf_counter() - t0,
                forced_cells=self.forced,
                history=history,
                stopped=stopped,
                restarts=scouts,
            )

        if self.contradiction:
            return result(False, 0)
        foods = [self._new_source() for _ in range(self.sn)]
        sn = self.sn
        it = 0
        cur = min(foods, key=lambda s: s.cost)
        best_cost, best_g = cur.cost, cur.g[:]
        while it < cfg.max_iterations and best_cost > 0 and self.free:
            it += 1
            for i in range(sn):  # employed bees
                k = rng.randrange(sn - 1)
                self._try_neighbour(foods[i], foods[k + (k >= i)])
            weights = [1.0 / (1.0 + s.cost) for s in foods]
            picks = rng.choices(range(sn), weights=weights, k=sn)
            for i in picks:  # onlooker bees
                k = rng.randrange(sn - 1)
                self._try_neighbour(foods[i], foods[k + (k >= i)])
            worst = max(range(sn), key=lambda i: foods[i].trials)
            if foods[worst].trials > self.limit:  # scout bee
                foods[worst] = self._new_source()
                scouts += 1
            cur = min(foods, key=lambda s: s.cost)
            if cur.cost < best_cost:
                best_cost, best_g = cur.cost, cur.g[:]
            if it % cfg.report_every == 0 or cur.cost == 0:
                history.append(cur.cost)
                if callback and callback(it, cur.cost, as_grid(cur.g)) and cur.cost:
                    return result(False, it, stopped=True)
                if timer.stopped():
                    return result(False, it, stopped=True)
                if timer.expired(time.perf_counter()):
                    break
        ok = best_cost == 0 and is_solution(as_grid(best_g), self.puzzle)
        if ok and callback and (not history or history[-1] != 0):
            callback(it, 0, as_grid(best_g))
        return result(ok, it)


def solve(puzzle, seed=None, config: ABCConfig | None = None, callback=None, stop=None):
    return ABCSudoku(puzzle, config, seed).run(callback, stop)
