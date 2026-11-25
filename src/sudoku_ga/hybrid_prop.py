"""Hybrid variants on a *propagating* DFS (follow-up ablation).

``hybrid.py`` keeps the exact search identical to the baseline (DFS + MRV
without propagation) and only changes value order / restarts. Its tuning
runs showed why that cannot help on hard 25x25+ puzzles: the plain DFS
rarely gets anywhere within the cap, whatever the value order. These
variants ask the same question of a stronger complete search, DFS + MRV
with naked/hidden-singles propagation after every assignment
(``reference.solve_dfs_prop``, the same propagation the ant colony uses):

* ``"prop-restarts"``: propagating DFS, random value order, Luby restarts.
* ``"prop-guided-restarts"``: the same, with pheromone-sampled value order
  and equal-time ACS slices between restarts (as ``guided-restarts``).
* ``"prop-interleaved"``: control for the previous one: the same equal-time
  ACS slices, but the DFS ignores the pheromone (random value order), so
  any difference between the two is due to the guidance, not to running
  the colony as well.

Compared against ``dfs-prop`` (no restarts, ascending order) this isolates
what restarts and pheromone guidance add once propagation is present.
"""

from __future__ import annotations

import sys
from collections.abc import Callable

import numpy as np

from .cpboard import Board
from .hybrid import MODES as BASE_MODES
from .hybrid import HybridConfig, HybridSudoku

MODES = ("prop-restarts", "prop-guided-restarts", "prop-interleaved")


class _Abort(Exception):
    pass


class _Cutoff(Exception):
    pass


def ordered_prop_dfs(
    puzzle: np.ndarray,
    order: Callable[[int, int], list[int]] | None,
    node_limit: int | None,
    poll: Callable[[int, list[int]], bool],
    every: int = 64,
) -> tuple[np.ndarray | None, int, str]:
    """Propagating DFS+MRV; ``order(cell, mask)`` as in ``hybrid.ordered_dfs``
    (``mask`` bit ``v`` = digit ``v``). Same return contract."""
    base = Board.from_grid(np.asarray(puzzle))
    n = base.n
    nodes = 0
    if sys.getrecursionlimit() < n * n + 200:
        sys.setrecursionlimit(n * n + 200)

    def search(bd: Board) -> Board | None:
        nonlocal nodes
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
        mask = dom[best_i] << 1
        if order is None:
            vals = [v for v in range(1, n + 1) if mask >> v & 1]
        else:
            vals = order(best_i, mask)
        for v in vals:
            nodes += 1
            if nodes % every == 0:
                if poll(nodes, [x.bit_length() if x and not x & (x - 1) else 0 for x in bd.dom]):
                    raise _Abort
                if node_limit is not None and nodes > node_limit:
                    raise _Cutoff
            child = bd.copy()
            child.assign(best_i, v - 1)
            got = search(child)
            if got is not None:
                return got
        return None

    try:
        got = search(base)
    except _Abort:
        return None, nodes, "stopped"
    except _Cutoff:
        return None, nodes, "cutoff"
    if got is None:
        return None, nodes, "exhausted"
    return got.grid(), nodes, "solved"


class PropHybridSudoku(HybridSudoku):
    """``HybridSudoku`` whose restart loop uses the propagating DFS."""

    def __init__(self, puzzle, config: HybridConfig | None = None, seed: int | None = None):
        cfg = config or HybridConfig(mode="prop-guided-restarts")
        if cfg.mode not in MODES:
            raise ValueError(f"unknown mode {cfg.mode!r}")
        self.prop_mode = cfg.mode
        base_mode = "restarts" if cfg.mode == "prop-restarts" else "guided-restarts"
        super().__init__(puzzle, HybridConfig(**{**cfg.__dict__, "mode": base_mode}), seed)
        self.dfs = ordered_prop_dfs
        self.use_pheromone = cfg.mode != "prop-interleaved"


assert set(MODES).isdisjoint(BASE_MODES)
