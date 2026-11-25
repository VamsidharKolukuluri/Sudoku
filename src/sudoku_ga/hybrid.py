"""Hybrids of the exact DFS+MRV solver with the ant colony (phase 2 experiment).

All variants stay *complete*: they are the same depth-first search with
minimum-remaining-values branching as ``oracle.solve_exact`` (same bitmask
state, same MRV scan, no extra propagation); only the order in which a
branching cell's candidate values are tried and/or the restart policy
changes. Given unlimited time every variant finds a solution (Luby cutoffs
grow without bound).

Variants (``HybridConfig.mode``):

* ``"guided"`` (G, guidance only): run ``warmup_cycles`` cycles of the
  Lloyd & Amos ACS (``aco.ACOSudoku``), then one DFS+MRV run to the end
  whose value order at every cell is descending pheromone ``tau[cell][v]``.
* ``"restarts"`` (R, restarts only): DFS+MRV with a uniformly random value
  order, restarted with fresh randomness when a node cutoff is hit; cutoffs
  follow the Luby sequence (1, 1, 2, 1, 1, 2, 4, ...) times ``luby_unit``.
* ``"guided-restarts"`` (G+R): R, but between restarts the ACS runs for as
  long as the DFS has run so far (equal time share), and each restart orders
  values by a pheromone-weighted random permutation (Efraimidis-Spirakis
  sampling, keys ``-log(u) / tau``).
* ``"portfolio"`` (P0): the unmodified baseline ``oracle.solve_exact`` and
  the ACS race in two threads (sharing one core under the GIL); first
  to finish wins. No information is shared.
* ``"portfolio-shared"`` (P): the ACS and the G+R restart DFS race in two
  threads and the DFS reads the colony's *live* pheromone at each restart.

If the ACS itself completes the grid during warm-up or a time slice, that
counts as the hybrid's solution (reported in ``RunResult.restarts`` /
``nodes`` stats; the bench records which component finished).
"""

from __future__ import annotations

import math
import random
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .aco import ACOConfig, ACOSudoku
from .common import RunResult, Timer
from .grid import box_size, is_solution
from .oracle import solve_exact

MODES = ("guided", "restarts", "guided-restarts", "portfolio", "portfolio-shared")


@dataclass
class HybridConfig:
    mode: str = "guided-restarts"
    warmup_cycles: int = 80  # "guided": ACS cycles before the single DFS (tuned: 5/20/80)
    luby_unit: int = 200  # nodes; cutoff = luby(i) * luby_unit (tuned: 200/2000/20000)
    aco: ACOConfig = field(default_factory=ACOConfig)
    report_every: int = 256  # DFS nodes between callbacks / stop checks
    time_limit: float | None = None
    max_iterations: int = 10**9  # restarts


def luby(i: int) -> int:
    """The i-th term (1-based) of the Luby sequence 1,1,2,1,1,2,4,1,1,2,..."""
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    while (1 << k) - 1 != i:
        i -= (1 << (k - 1)) - 1
        k = 1
        while (1 << k) - 1 < i:
            k += 1
    return 1 << (k - 1)


class _Abort(Exception):
    pass


class _Cutoff(Exception):
    pass


def ordered_dfs(
    puzzle: np.ndarray,
    order: Callable[[int, int], list[int]] | None,
    node_limit: int | None,
    poll: Callable[[int, list[int]], bool],
    every: int = 256,
) -> tuple[np.ndarray | None, int, str]:
    """DFS+MRV identical to ``oracle.solve_exact`` except for value order.

    ``order(cell, mask)`` returns the candidate digits (``mask`` has bit ``v``
    for digit ``v``) in the order to try; ``None`` = ascending, exactly as the
    baseline. Returns ``(solution, nodes, status)`` with status ``"solved"``,
    ``"exhausted"`` (no solution), ``"cutoff"`` or ``"stopped"``.
    """
    puzzle = np.asarray(puzzle)
    bs = box_size(puzzle)
    n = bs * bs
    full = ((1 << n) - 1) << 1
    grid = [int(v) for v in puzzle.ravel()]
    rows, cols, boxes = [0] * n, [0] * n, [0] * n
    empties = []
    for i, v in enumerate(grid):
        r, c = divmod(i, n)
        b = (r // bs) * bs + c // bs
        if v:
            bit = 1 << v
            if (rows[r] | cols[c] | boxes[b]) & bit:
                return None, 0, "exhausted"
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
        else:
            empties.append((i, r, c, b))
    found: list[np.ndarray] = []
    nodes = 0

    def search(open_cells: list) -> bool:
        nonlocal nodes
        nodes += 1
        if nodes % every == 0:
            if poll(nodes, grid):
                raise _Abort
            if node_limit is not None and nodes > node_limit:
                raise _Cutoff
        if not open_cells:
            found.append(np.array(grid, dtype=np.int8).reshape(n, n))
            return True
        best_j, best_mask, best_n = -1, 0, n + 1
        for j, (_, r, c, b) in enumerate(open_cells):
            mask = full & ~(rows[r] | cols[c] | boxes[b])
            cnt = mask.bit_count()
            if cnt < best_n:
                best_j, best_mask, best_n = j, mask, cnt
                if cnt <= 1:
                    break
        if best_n == 0:
            return False
        i, r, c, b = open_cells[best_j]
        rest = open_cells[:best_j] + open_cells[best_j + 1 :]
        if order is None:
            vals = [v for v in range(1, n + 1) if best_mask >> v & 1]
        else:
            vals = order(i, best_mask)
        for v in vals:
            bit = 1 << v
            grid[i] = v
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            if search(rest):
                return True
            rows[r] ^= bit
            cols[c] ^= bit
            boxes[b] ^= bit
        grid[i] = 0
        return False

    if sys.getrecursionlimit() < len(empties) + 200:
        sys.setrecursionlimit(len(empties) + 200)
    try:
        ok = search(empties)
    except _Abort:
        return None, nodes, "stopped"
    except _Cutoff:
        return None, nodes, "cutoff"
    return (found[0], nodes, "solved") if ok else (None, nodes, "exhausted")


class HybridSudoku:
    def __init__(
        self, puzzle: np.ndarray, config: HybridConfig | None = None, seed: int | None = None
    ):
        self.puzzle = np.asarray(puzzle, dtype=np.int8)
        self.cfg = config or HybridConfig()
        if self.cfg.mode not in MODES:
            raise ValueError(f"unknown hybrid mode {self.cfg.mode!r}")
        self.n = box_size(self.puzzle) ** 2
        self.rng = random.Random(seed)
        self.seed = seed
        self.nodes = 0
        self.restarts = 0
        self.finisher = ""  # "dfs" or "aco": which component found the solution
        self.dfs = ordered_dfs  # restart-loop search engine (hybrid_prop swaps it)
        self.use_pheromone = True  # False: interleave the colony but order values at random

    # ------------------------------------------------------------ orderings
    def _random_order(self, _cell: int, mask: int) -> list[int]:
        vals = [v for v in range(1, self.n + 1) if mask >> v & 1]
        self.rng.shuffle(vals)
        return vals

    def _greedy_order(self, tau: list[float]):
        n = self.n

        def order(cell: int, mask: int) -> list[int]:
            base = cell * n - 1
            vals = [v for v in range(1, n + 1) if mask >> v & 1]
            vals.sort(key=lambda v: -tau[base + v])
            return vals

        return order

    def _sampled_order(self, tau: list[float]):
        n, rnd, log = self.n, self.rng.random, math.log

        def order(cell: int, mask: int) -> list[int]:
            base = cell * n - 1
            keyed = [
                (-log(1.0 - rnd()) / tau[base + v], v) for v in range(1, n + 1) if mask >> v & 1
            ]
            keyed.sort()
            return [v for _, v in keyed]

        return order

    # ------------------------------------------------------------------ run
    def run(
        self,
        callback: Callable[[int, int, np.ndarray], bool | None] | None = None,
        stop=None,
    ) -> RunResult:
        cfg, n = self.cfg, self.n
        t0 = time.perf_counter()
        timer = Timer(t0, cfg.time_limit, stop)
        history: list[int] = []
        cb_stop = [False]
        last_cb = [0.0]

        def poll(nodes: int, grid: list[int]) -> bool:
            now = time.perf_counter()
            if callback is not None and now - last_cb[0] > 0.004:
                last_cb[0] = now
                open_ = grid.count(0)
                history.append(open_)
                if callback(self.restarts, open_, np.array(grid, dtype=np.int8).reshape(n, n)):
                    cb_stop[0] = True
            return cb_stop[0] or timer.stopped() or timer.expired(now)

        def result(grid: np.ndarray | None, aco: ACOSudoku | None = None) -> RunResult:
            solved = grid is not None and bool(is_solution(grid, self.puzzle))
            if grid is None:
                grid = aco.best_grid() if aco is not None else self.puzzle.copy()
            if solved and callback:
                callback(self.restarts, 0, grid)
            return RunResult(
                solved=solved,
                grid=grid,
                best_cost=0 if solved else int((grid == 0).sum()),
                iterations=self.restarts,
                evals=aco.steps if aco is not None else 0,
                seconds=time.perf_counter() - t0,
                history=history,
                stopped=not solved and (cb_stop[0] or timer.stopped()),
                restarts=self.restarts,
                nodes=self.nodes,
            )

        mode = cfg.mode
        if mode == "restarts":
            return result(self._restart_loop(poll, timer, None))
        aco_cfg = ACOConfig(**{**cfg.aco.__dict__, "time_limit": None})
        aco = ACOSudoku(self.puzzle, aco_cfg, seed=self.seed)
        if mode == "guided":
            for _ in range(cfg.warmup_cycles):
                out = aco.cycle(timer)
                if out is None:
                    return result(None, aco)
                if out[0] == aco.c:
                    self.finisher = "aco"
                    return result(out[1].grid(), aco)
            sol, nodes, _ = ordered_dfs(self.puzzle, self._greedy_order(aco.tau), None, poll)
            self.nodes += nodes
            self.finisher = "dfs" if sol is not None else ""
            return result(sol, aco)
        if mode == "guided-restarts":
            return result(self._restart_loop(poll, timer, aco), aco)
        return result(self._portfolio(poll, timer, aco, shared=mode == "portfolio-shared"), aco)

    def _restart_loop(self, poll, timer: Timer, aco: ACOSudoku | None) -> np.ndarray | None:
        """Luby restarts; with ``aco``, interleave equal-time ACS slices."""
        cfg = self.cfg
        dfs_time = 0.0
        aco_time = 0.0
        i = 0
        while i < cfg.max_iterations:
            if aco is not None:
                # Give the colony as much time as the DFS has had (at least one cycle).
                while aco.cycles == 0 or aco_time < dfs_time:
                    ts = time.perf_counter()
                    out = aco.cycle(timer)
                    aco_time += time.perf_counter() - ts
                    if out is None:
                        return None
                    if out[0] == aco.c:
                        self.finisher = "aco"
                        return out[1].grid()
            i += 1
            guided = aco is not None and self.use_pheromone
            order = self._sampled_order(aco.tau) if guided else self._random_order
            ts = time.perf_counter()
            sol, nodes, status = self.dfs(self.puzzle, order, luby(i) * cfg.luby_unit, poll)
            dfs_time += time.perf_counter() - ts
            self.nodes += nodes
            if status == "solved":
                self.finisher = "dfs"
                return sol
            if status in ("stopped", "exhausted"):
                return None
            self.restarts += 1
        return None

    def _portfolio(self, poll, timer: Timer, aco: ACOSudoku, shared: bool) -> np.ndarray | None:
        """Race the colony against a DFS in two threads; first solution wins."""
        done = threading.Event()
        found: list[tuple[str, np.ndarray]] = []
        lock = threading.Lock()

        def finish(who: str, grid: np.ndarray) -> None:
            with lock:
                if not found:
                    found.append((who, grid))
            done.set()

        class _Either:  # stop flag for the colony: external stop or the DFS won
            def is_set(self_inner) -> bool:
                return done.is_set() or timer.stopped()

        def colony() -> None:
            aco_timer = Timer(timer.t0, timer.limit, _Either())
            while not done.is_set():
                out = aco.cycle(aco_timer)
                if out is None:
                    return
                if out[0] == aco.c:
                    finish("aco", out[1].grid())
                    return

        def dfs_poll(nodes: int, grid: list[int]) -> bool:
            return done.is_set() or poll(nodes, grid)

        def search() -> None:
            if not shared:
                sols, nodes = solve_exact(self.puzzle, progress=dfs_poll)
                self.nodes += nodes
                if sols:
                    finish("dfs", sols[0])
                return
            i = 0
            while not done.is_set():
                i += 1
                order = self._sampled_order(aco.tau)  # live pheromone
                sol, nodes, status = ordered_dfs(
                    self.puzzle, order, luby(i) * self.cfg.luby_unit, dfs_poll
                )
                self.nodes += nodes
                if status == "solved":
                    finish("dfs", sol)
                    return
                if status != "cutoff":
                    return
                self.restarts += 1

        threads = [threading.Thread(target=colony), threading.Thread(target=search)]
        for t in threads:
            t.start()
        while not done.wait(0.01):
            if all(not t.is_alive() for t in threads):
                break
        done.set()
        for t in threads:
            t.join()
        if found:
            self.finisher = found[0][0]
            return found[0][1]
        return None


def solve(puzzle, seed=None, config: HybridConfig | None = None, callback=None, stop=None):
    return HybridSudoku(puzzle, config, seed).run(callback, stop)
