"""Shared result type and run interface for the stochastic solvers.

Every solver in this package (``ga.MemeticSudokuGA``, ``aco.ACOSudoku``,
``sa.SASudoku``, ``abc_bee.ABCSudoku``, ``hybrid.*``) is constructed from a
puzzle, a config dataclass and a seed, and exposes

    run(callback=None, stop=None) -> result

``callback(iteration, best_cost, grid)`` is called once per iteration (a GA
generation, an ACO colony cycle, a block of SA moves, an ABC cycle, ...)
with the current best cost (0 = solved) and a grid to display; a truthy
return stops the run (``result.stopped``). ``stop`` is an optional object
with ``is_set()`` (e.g. ``threading.Event``) that is also polled *inside*
long iterations, so a Stop takes effect within milliseconds even on 49x49
grids where one ACO cycle can take seconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RunResult:
    solved: bool
    grid: np.ndarray
    best_cost: int
    iterations: int
    evals: int  # solver-specific work counter (ant steps, SA moves, ...)
    seconds: float
    forced_cells: int = 0  # cells fixed by the initial propagation
    history: list[int] = field(default_factory=list)
    stopped: bool = False
    restarts: int = 0
    nodes: int = 0  # search nodes, for the exact/hybrid solvers


class Timer:
    """Wall-clock budget plus external stop flag, cheap to poll."""

    def __init__(self, t0: float, limit: float | None, stop=None):
        self.t0, self.limit, self.stop = t0, limit, stop

    def expired(self, now: float) -> bool:
        return self.limit is not None and now - self.t0 > self.limit

    def stopped(self) -> bool:
        return self.stop is not None and self.stop.is_set()
