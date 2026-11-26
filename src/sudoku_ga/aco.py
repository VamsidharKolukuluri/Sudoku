"""Ant colony optimisation with constraint propagation (Lloyd & Amos, 2020).

A Python implementation of the Ant Colony System of

    H. Lloyd and M. Amos, "Solving Sudoku With Ant Colony Optimization",
    IEEE Transactions on Games 12(3):302-311, 2020, doi:10.1109/TG.2019.2942773
    (preprint arXiv:1805.03545; reference C++ code github.com/huwlloyd-mmu/sudoku_acs)

written for this repository (its own bitmask domains, pheromone layout and
propagation, ``cpboard.Board``). No code is copied from the reference
implementation, whose repository has no licence; where the paper leaves a
detail open, the behaviour follows the reference code, as noted below.

* Pheromone ``tau[cell][value]``, initialised to ``tau0 = 1 / c`` (``c = n*n``).
* Each cycle, every ant starts from the propagated puzzle at its own random
  cell and sweeps all cells in index order (wrapping around); the ants move
  in lockstep, one cell each per step. At an open cell the ant picks a value
  from the cell's current candidates: with probability ``1 - q0`` greedily
  (highest pheromone), otherwise by pheromone-weighted roulette. Note that
  in both the paper and the reference code the *greedy* branch is taken when
  ``random() > q0``, so with ``q0 = 0.9`` greedy choices are the minority
  (the reverse of the usual ACS convention); we follow the reference.
* After each assignment the ant runs constraint propagation (naked + hidden
  singles, ``cpboard.Board``). A cell whose candidates run out is a failed
  cell and is skipped; the ant never backtracks.
* Local update on each choice: ``tau <- (1 - xi) tau + xi tau0``.
* Global update with the best-so-far ant only:
  ``tau <- (1 - rho) tau + rho * dtau_best`` on its fixed (cell, value)
  pairs, ``dtau = c / (c - f)`` for ``f`` fixed cells.
* Best-value evaporation: ``dtau_best <- dtau_best (1 - f_bve)`` every cycle,
  and a cycle's best ant replaces the best-so-far only if its ``dtau``
  exceeds the decayed value.

Published parameters (also the reference code's defaults): 10 ants,
``q0 = 0.9``, ``rho = 0.9``, ``xi = 0.1``, ``tau0 = 1/c``, ``f_bve = 0.005``.
Cost reported to callbacks = cells not fixed by the cycle's best ant (0 =
solved).
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .common import RunResult, Timer
from .cpboard import Board
from .grid import box_size, is_solution


@dataclass
class ACOConfig:
    ants: int = 10
    q0: float = 0.9
    rho: float = 0.9
    xi: float = 0.1
    bve: float = 0.005  # best-value evaporation rate f_BVE
    max_iterations: int = 10**9
    time_limit: float | None = None


class ACOSudoku:
    def __init__(
        self, puzzle: np.ndarray, config: ACOConfig | None = None, seed: int | None = None
    ):
        t = time.perf_counter()
        self.puzzle = np.asarray(puzzle, dtype=np.int8)
        self.cfg = config or ACOConfig()
        self.n = box_size(self.puzzle) ** 2
        self.c = self.n * self.n
        self.rng = random.Random(seed)
        self.base = Board.from_grid(self.puzzle)
        self.forced = self.base.fixed_count() - int((self.puzzle > 0).sum())
        self.tau0 = 1.0 / self.c
        # Flattened pheromone matrix: tau[cell * n + k] for digit k + 1.
        self.tau = [self.tau0] * (self.c * self.n)
        self.steps = 0
        self.cycles = 0
        self.best_sol: Board | None = None  # best-so-far ant
        self.best_pher = 0.0  # its (decaying) dtau
        self.best_f = -1
        # Optional hook called with the first ant every 64 steps of a cycle (the
        # browser demo uses it to stream ants mid-cycle on large grids).
        self.peek: Callable[[Board], None] | None = None
        self.setup_seconds = time.perf_counter() - t

    def _choose(self, cell: int, d: int) -> int:
        n, tau, rnd = self.n, self.tau, self.rng.random
        base = cell * n
        if rnd() > self.cfg.q0:  # greedy (reference: random() > q0)
            best_k, best_t = -1, -1.0
            while d:
                low = d & -d
                d ^= low
                k = low.bit_length() - 1
                t = tau[base + k]
                if t > best_t:
                    best_k, best_t = k, t
            return best_k
        ks, cum, tot = [], [], 0.0
        while d:
            low = d & -d
            d ^= low
            k = low.bit_length() - 1
            tot += tau[base + k]
            ks.append(k)
            cum.append(tot)
        x = tot * rnd()
        for k, cu in zip(ks, cum, strict=True):
            if cu > x:
                return k
        return ks[-1]

    def cycle(self, timer: Timer | None = None) -> tuple[int, Board] | None:
        """One colony cycle: construct, then global update and BVE.

        Returns ``(f, ant)`` for the cycle's best ant (``f`` fixed cells), or
        ``None`` if ``timer`` expired / was stopped mid-cycle (no update).
        """
        cfg, c, n = self.cfg, self.c, self.n
        tau, tau0, xi = self.tau, self.tau0, cfg.xi
        ants = [self.base.copy() for _ in range(cfg.ants)]
        pos = [self.rng.randrange(c) for _ in range(cfg.ants)]
        peek = self.peek
        for step in range(c):
            if step & 63 == 0:
                if timer is not None and (timer.stopped() or timer.expired(time.perf_counter())):
                    return None
                if peek is not None:
                    peek(ants[0])
            for a, ant in enumerate(ants):
                cell = pos[a]
                d = ant.dom[cell]
                if d & (d - 1):  # open (not fixed, not failed)
                    k = self._choose(cell, d)
                    ant.assign(cell, k)
                    j = cell * n + k
                    tau[j] = tau[j] * (1.0 - xi) + tau0 * xi
                pos[a] = cell + 1 if cell + 1 < c else 0
        self.steps += c * cfg.ants
        self.cycles += 1
        fs = [ant.fixed_count() for ant in ants]
        ib = max(range(cfg.ants), key=fs.__getitem__)  # first ant with the max
        f = fs[ib]
        add = c / (c - f) if f < c else float("inf")
        if add > self.best_pher:
            self.best_sol, self.best_pher, self.best_f = ants[ib], add, f
        if f < c:
            # Global update with the best-so-far solution, then BVE.
            for cell, dd in enumerate(self.best_sol.dom):
                if dd and not dd & (dd - 1):
                    j = cell * n + dd.bit_length() - 1
                    tau[j] = tau[j] * (1.0 - cfg.rho) + cfg.rho * self.best_pher
            self.best_pher *= 1.0 - cfg.bve
        return f, ants[ib]

    def run(
        self,
        callback: Callable[[int, int, np.ndarray], bool | None] | None = None,
        stop=None,
    ) -> RunResult:
        cfg, c = self.cfg, self.c
        t0 = time.perf_counter() - self.setup_seconds
        timer = Timer(t0, cfg.time_limit, stop)
        history: list[int] = []

        def result(solved: bool, grid: np.ndarray, it: int, stopped: bool = False) -> RunResult:
            return RunResult(
                solved=solved,
                grid=grid,
                best_cost=c - max(self.best_f, 0) if not solved else 0,
                iterations=it,
                evals=self.steps,
                seconds=time.perf_counter() - t0,
                forced_cells=self.forced,
                history=history,
                stopped=stopped,
            )

        if self.base.fixed_count() == c:
            g = self.base.grid()
            if is_solution(g, self.puzzle):
                if callback:
                    callback(0, 0, g)
                return result(True, g, 0)
        it = 0
        for it in range(1, cfg.max_iterations + 1):
            out = self.cycle(timer)
            if out is None:
                return result(False, self.best_grid(), it - 1, timer.stopped())
            f, ant = out
            if f == c:
                g = ant.grid()
                if is_solution(g, self.puzzle):  # always true; checked anyway
                    history.append(0)
                    if callback:
                        callback(it, 0, g)
                    return result(True, g, it)
            history.append(c - f)
            if callback and callback(it, c - f, ant.grid()):
                return result(False, self.best_grid(), it, stopped=True)
            if timer.stopped():
                return result(False, self.best_grid(), it, stopped=True)
            if timer.expired(time.perf_counter()):
                break
        return result(False, self.best_grid(), it)

    def best_grid(self) -> np.ndarray:
        return (self.best_sol or self.base).grid()

    def pheromone(self) -> np.ndarray:
        """Current pheromone as an ``(n*n, n)`` array (used by the hybrids)."""
        return np.array(self.tau).reshape(self.c, self.n)


def solve(
    puzzle: np.ndarray,
    seed: int | None = None,
    config: ACOConfig | None = None,
    callback=None,
    stop=None,
) -> RunResult:
    return ACOSudoku(puzzle, config, seed).run(callback, stop)
