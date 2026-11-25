"""Memetic genetic algorithm for Sudoku.

Pipeline
--------
1. Constraint propagation (naked + hidden singles) fixes forced cells and
   shrinks every open cell's domain.
2. Chromosome: a full grid in which every row is a permutation of 1..n that
   agrees with the fixed cells. Row constraints therefore always hold and the
   search only has to remove column and box conflicts.
3. Fitness = number of column + box conflicts, ``sum_unit (n - distinct)``;
   0 means solved. Lower is better.
4. Each generation: tournament selection, row-wise uniform crossover (whole
   rows are inherited, so row validity is preserved), Poisson-distributed
   swap mutation restricted to swaps that keep both cells inside their
   domains, and a batched best-improvement swap hill climb on the elites.
5. Mutation strength grows with stagnation; after ``restart_after``
   generations without improvement the population is re-seeded.

All population-level operations are vectorised with numpy; the only Python
loops are over generations, hill-climb steps and (re)initialisation.
Works for any ``n = b * b`` grid (9x9, 16x16, 25x25).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .grid import box_size
from .propagate import propagate


@dataclass
class GAConfig:
    pop_size: int = 150
    elites: int = 10
    tournament: int = 3
    crossover_rate: float = 0.9
    mutation_strength: float = 1.0  # expected swaps per child when not stagnating
    mutation_growth: float = 50.0  # generations of stagnation that add +1 expected swap
    max_mutation_strength: float = 6.0
    local_search: bool = True
    ls_steps: int = 30
    ls_sideways: int = 0  # max zero-delta (plateau) moves per hill climb
    propagation: bool = True
    restart_after: int = 50
    max_generations: int = 5000
    time_limit: float | None = None  # seconds


@dataclass
class GAResult:
    solved: bool
    grid: np.ndarray
    best_fitness: int
    generations: int
    fitness_evals: int
    ls_neighbour_evals: int
    restarts: int
    seconds: float
    forced_cells: int
    solved_by_propagation: bool
    history: list[int] = field(default_factory=list)
    stopped: bool = False  # the callback asked the run to stop early


def _onehot_counts(pop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Digit counts per column and per box: two (N, n, n) arrays [ind, unit, digit-1]."""
    m, n = pop.shape[0], pop.shape[1]
    b = box_size(pop[0])
    onehot = pop[..., None] == np.arange(1, n + 1, dtype=pop.dtype)  # (N, n, n, n)
    colc = onehot.sum(axis=1, dtype=np.int16)
    boxc = (
        onehot.reshape(m, b, b, b, b, n)
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(m, n, n, n)
        .sum(axis=2, dtype=np.int16)
    )
    return colc, boxc


def conflicts(pop: np.ndarray) -> np.ndarray:
    """Column + box conflicts for a population of grids, (N, n, n) -> (N,).

    For one unit, ``n - #distinct digits`` equals the number of surplus
    duplicates; rows are permutations by construction and are not counted.
    """
    pop = np.asarray(pop)
    if pop.ndim == 2:
        pop = pop[None]
    n = pop.shape[1]
    colc, boxc = _onehot_counts(pop)
    distinct = (colc > 0).sum(axis=(1, 2)) + (boxc > 0).sum(axis=(1, 2))
    return (2 * n * n - distinct).astype(np.int32)


class MemeticSudokuGA:
    def __init__(self, puzzle: np.ndarray, config: GAConfig | None = None, seed: int | None = None):
        self.puzzle = np.asarray(puzzle, dtype=np.int8)
        self.cfg = config or GAConfig()
        t_setup = time.perf_counter()
        self.rng = np.random.default_rng(seed)
        self.prop = propagate(self.puzzle, singles=self.cfg.propagation)
        self.b = b = box_size(self.puzzle)
        self.n = n = b * b
        self.fixed = self.prop.grid > 0
        self.domains = self.prop.domains
        # Per-row free cells and the digits they must hold.
        digits = np.arange(1, n + 1, dtype=np.int8)
        self.free_cols = [np.flatnonzero(~self.fixed[r]) for r in range(n)]
        self.missing = [
            np.setdiff1d(digits, self.prop.grid[r][self.fixed[r]]).astype(np.int8) for r in range(n)
        ]
        # Every within-row pair of free cells: the swap neighbourhood.
        pr, pa, pb = [], [], []
        for r in range(n):
            f = self.free_cols[r]
            for i in range(len(f)):
                for j in range(i + 1, len(f)):
                    pr.append(r)
                    pa.append(f[i])
                    pb.append(f[j])
        self.pr = np.array(pr, dtype=np.intp)
        self.pa = np.array(pa, dtype=np.intp)
        self.pb = np.array(pb, dtype=np.intp)
        # Plain-Python views of the domains for the (sequential) row initialiser.
        self._dom_size = self.domains.sum(axis=2).tolist()
        self._allowed = [
            [set((np.flatnonzero(self.domains[r, c]) + 1).tolist()) for c in range(n)]
            for r in range(n)
        ]
        self.box_a = (self.pr // b) * b + self.pa // b
        self.box_b = (self.pr // b) * b + self.pb // b
        self.fitness_evals = 0
        self.ls_evals = 0
        # Propagation + neighbourhood setup is part of the solve time.
        self.setup_seconds = time.perf_counter() - t_setup

    # ------------------------------------------------------------------ init
    def _random_row(self, r: int) -> np.ndarray:
        """Fill row ``r`` with its missing digits, honouring domains greedily.

        Uses plain Python sets/ints (numpy scalar indexing was ~4x slower here);
        the random draws are the same as before, so seeded runs are unchanged.
        """
        row = self.prop.grid[r].copy()
        cols = self.free_cols[r]
        if len(cols) == 0:
            return row
        remaining = self.rng.permutation(self.missing[r]).tolist()
        size, allowed = self._dom_size[r], self._allowed[r]
        # Most constrained cells first, random tie-break.
        order = sorted(cols.tolist(), key=lambda c: (size[c], self.rng.random()))
        for c in order:
            ok = allowed[c]
            v = next((v for v in remaining if v in ok), remaining[0])
            row[c] = v
            remaining.remove(v)
        return row

    def init_population(self, n: int) -> np.ndarray:
        pop = np.empty((n, self.n, self.n), dtype=np.int8)
        for i in range(n):
            for r in range(self.n):
                pop[i, r] = self._random_row(r)
        return pop

    def evaluate(self, pop: np.ndarray) -> np.ndarray:
        self.fitness_evals += pop.shape[0]
        return conflicts(pop)

    # ------------------------------------------------------------ operators
    def tournament(self, fit: np.ndarray, n: int) -> np.ndarray:
        idx = self.rng.integers(0, len(fit), size=(n, self.cfg.tournament))
        return idx[np.arange(n), np.argmin(fit[idx], axis=1)]

    def crossover(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Row-wise uniform crossover: each child row is copied from one parent."""
        n = a.shape[0]
        take_b = self.rng.random((n, self.n)) < 0.5
        take_b &= (self.rng.random(n) < self.cfg.crossover_rate)[:, None]
        return np.where(take_b[:, :, None], b, a)

    def _legal(self, pop: np.ndarray, who: np.ndarray, k: np.ndarray) -> np.ndarray:
        """Is swapping pair ``k`` in individual ``who`` domain-legal?"""
        r, a, b = self.pr[k], self.pa[k], self.pb[k]
        x = pop[who, r, a].astype(np.intp) - 1
        y = pop[who, r, b].astype(np.intp) - 1
        return self.domains[r, a, y] & self.domains[r, b, x]

    def mutate(self, pop: np.ndarray, strength: float, tries: int = 4) -> None:
        """In-place: Poisson(strength) domain-legal swaps per individual."""
        if len(self.pr) == 0:
            return
        n = pop.shape[0]
        swaps = self.rng.poisson(strength, size=n)
        for s in range(int(swaps.max(initial=0))):
            who = np.flatnonzero(swaps > s)
            cand = self.rng.integers(0, len(self.pr), size=(len(who), tries))
            legal = self._legal(pop, np.repeat(who, tries), cand.ravel()).reshape(-1, tries)
            ok = legal.any(axis=1)
            k = cand[np.arange(len(who)), np.argmax(legal, axis=1)][ok]
            who = who[ok]
            r, a, b = self.pr[k], self.pa[k], self.pb[k]
            va = pop[who, r, a].copy()
            pop[who, r, a] = pop[who, r, b]
            pop[who, r, b] = va

    def local_search(self, pop: np.ndarray, steps: int, sideways: int = 0) -> None:
        """In-place batched best-improvement swap hill climb.

        For every individual the change in column+box conflicts of every
        domain-legal within-row swap is computed from unit digit counts in
        O(#pairs); the best strictly improving swap is applied. If none exists,
        up to ``sideways`` random plateau (zero-delta) moves are allowed.
        """
        n = pop.shape[0]
        if len(self.pr) == 0 or n == 0:
            return
        pr, pa, pb, ba, bb = self.pr, self.pa, self.pb, self.box_a, self.box_b
        diff_box = ba != bb
        active = np.ones(n, dtype=bool)
        side_left = np.full(n, sideways)
        ar = np.arange(n)[:, None]
        for _ in range(steps):
            idx = np.flatnonzero(active)
            if len(idx) == 0:
                break
            sub = pop[idx]
            m = len(idx)
            colc, boxc = _onehot_counts(sub)  # (m, unit, digit-1)
            x = sub[:, pr, pa].astype(np.intp) - 1  # (m, P)
            y = sub[:, pr, pb].astype(np.intp) - 1
            rr = ar[:m]
            d = (
                (colc[rr, pa, y] >= 1).astype(np.int8)
                - (colc[rr, pa, x] >= 2)
                + (colc[rr, pb, x] >= 1)
                - (colc[rr, pb, y] >= 2)
            )
            dbox = (
                (boxc[rr, ba, y] >= 1).astype(np.int8)
                - (boxc[rr, ba, x] >= 2)
                + (boxc[rr, bb, x] >= 1)
                - (boxc[rr, bb, y] >= 2)
            )
            d = d + dbox * diff_box
            legal = self.domains[pr, pa, y] & self.domains[pr, pb, x]
            score = np.where(legal, d, 99) + self.rng.random(d.shape) * 0.5  # random tie-break
            self.ls_evals += d.size
            best = np.argmin(score, axis=1)
            dbest = d[np.arange(m), best]
            ok = legal[np.arange(m), best]
            plateau = ok & (dbest == 0) & (side_left[idx] > 0)
            improving = (ok & (dbest < 0)) | plateau
            side_left[idx[plateau]] -= 1
            active[idx[~improving]] = False
            who = idx[improving]
            k = best[improving]
            r, a, b = pr[k], pa[k], pb[k]
            va = pop[who, r, a].copy()
            pop[who, r, a] = pop[who, r, b]
            pop[who, r, b] = va

    # ------------------------------------------------------------------ run
    def run(
        self, callback: Callable[[int, int, np.ndarray], bool | None] | None = None
    ) -> GAResult:
        """Evolve until solved, ``max_generations`` or ``time_limit``.

        ``callback(generation, best_fitness, best_grid)`` is called once per
        generation; if it returns a truthy value the run stops and returns the
        best grid found so far with ``stopped=True``.
        """
        cfg = self.cfg
        t0 = time.perf_counter() - self.setup_seconds
        history: list[int] = []

        def result(
            solved: bool, grid: np.ndarray, best: int, gens: int, restarts: int, stopped=False
        ):
            return GAResult(
                solved=solved,
                grid=grid,
                best_fitness=best,
                generations=gens,
                fitness_evals=self.fitness_evals,
                ls_neighbour_evals=self.ls_evals,
                restarts=restarts,
                seconds=time.perf_counter() - t0,
                forced_cells=self.prop.forced,
                solved_by_propagation=self.prop.solved,
                history=history,
                stopped=stopped,
            )

        if self.prop.contradiction:
            return result(False, self.prop.grid, 10**6, 0, 0)
        if self.prop.solved:
            if callback:
                callback(0, 0, self.prop.grid)
            return result(True, self.prop.grid, 0, 0, 0)

        n, ne = cfg.pop_size, min(cfg.elites, cfg.pop_size)
        pop = self.init_population(n)
        fit = self.evaluate(pop)
        best_run = 10**6  # best fitness since the last (re)start, drives stagnation
        best_all, best_grid = 10**6, pop[0].copy()
        stall, restarts, gen = 0, 0, 0
        for gen in range(cfg.max_generations):
            order = np.argsort(fit, kind="stable")
            pop, fit = pop[order], fit[order]
            if cfg.local_search:
                # pop[:ne] is a view, so the elites are improved in place.
                self.local_search(pop[:ne], cfg.ls_steps, cfg.ls_sideways)
                fit[:ne] = self.evaluate(pop[:ne])
                order = np.argsort(fit, kind="stable")
                pop, fit = pop[order], fit[order]
            best = int(fit[0])
            history.append(best)
            stop = bool(callback(gen, best, pop[0])) if callback else False
            if best < best_all:
                best_all, best_grid = best, pop[0].copy()
            if best < best_run:
                best_run, stall = best, 0
            else:
                stall += 1
            if best == 0:
                return result(True, pop[0].copy(), 0, gen + 1, restarts)
            if stop:
                return result(False, best_grid, best_all, gen + 1, restarts, stopped=True)
            if cfg.time_limit is not None and time.perf_counter() - t0 > cfg.time_limit:
                break
            if stall >= cfg.restart_after:
                restarts += 1
                pop = self.init_population(n)
                fit = self.evaluate(pop)
                best_run, stall = 10**6, 0
                continue
            strength = min(
                cfg.mutation_strength + stall / cfg.mutation_growth, cfg.max_mutation_strength
            )
            nc = n - ne
            p1 = pop[self.tournament(fit, nc)]
            p2 = pop[self.tournament(fit, nc)]
            children = self.crossover(p1, p2)
            self.mutate(children, strength)
            cfit = self.evaluate(children)
            pop = np.concatenate([pop[:ne], children])
            fit = np.concatenate([fit[:ne], cfit])
        return result(False, best_grid, best_all, gen + 1, restarts)


def solve(
    puzzle: np.ndarray,
    seed: int | None = None,
    config: GAConfig | None = None,
    callback: Callable[[int, int, np.ndarray], bool | None] | None = None,
) -> GAResult:
    return MemeticSudokuGA(puzzle, config, seed).run(callback)
