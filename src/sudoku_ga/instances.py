"""Random instance generation in the style of Lewis (2007).

1. A random *full* valid grid is produced by an exact randomised search on
   the empty grid: depth-first search with constraint propagation
   (``cpboard.Board``: naked + hidden singles), minimum-remaining-values
   branching and a random value order, restarted with fresh randomness after
   a node cutoff. (The plain DFS+MRV of ``oracle.py`` with a random value
   order also works up to 25x25, but on 36x36 and 49x49 empty grids it is
   slow and heavy-tailed, so generation uses the stronger search.) Every
   grid is checked with ``grid.is_solution``.
2. Each cell is then kept as a given independently with probability ``p``
   (the *given fraction*) and blanked otherwise, as in Lewis (2007) and
   Lloyd & Amos (2020).

The resulting puzzles always have at least one solution (the full grid) but
may have many; any valid completion counts as solved.
"""

from __future__ import annotations

import sys

import numpy as np

from .cpboard import Board
from .grid import is_solution


def _random_dfs(board: Board, rng: np.random.Generator, budget: list[int]) -> Board | None:
    dom = board.dom
    if any(d == 0 for d in dom):
        return None
    best_i, best_c = -1, board.n + 1
    for i, d in enumerate(dom):
        if d & (d - 1):
            c = d.bit_count()
            if c < best_c:
                best_i, best_c = i, c
                if c == 2:
                    break
    if best_i < 0:
        return board
    d = dom[best_i]
    ks = [k for k in range(board.n) if d >> k & 1]
    for j in rng.permutation(len(ks)):
        budget[0] -= 1
        if budget[0] < 0:
            return None
        child = board.copy()
        child.assign(best_i, ks[j])
        found = _random_dfs(child, rng, budget)
        if found is not None:
            return found
    return None


def random_full_grid(n: int, rng: np.random.Generator, max_restarts: int = 1000) -> np.ndarray:
    """A random complete ``n x n`` Sudoku grid (``n`` a perfect square)."""
    if sys.getrecursionlimit() < n * n + 200:
        sys.setrecursionlimit(n * n + 200)
    empty = Board.from_grid(np.zeros((n, n), dtype=np.int8))
    for _ in range(max_restarts):
        found = _random_dfs(empty.copy(), rng, [4 * n * n])
        if found is not None:
            grid = found.grid()
            if is_solution(grid):
                return grid
    raise RuntimeError(f"no {n}x{n} grid after {max_restarts} restarts")


def make_puzzle(full: np.ndarray, p: float, rng: np.random.Generator) -> np.ndarray:
    """Keep each cell of ``full`` with probability ``p``; blank the rest."""
    keep = rng.random(full.shape) < p
    return np.where(keep, full, 0).astype(np.int8)


def generate(n: int, p: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``(puzzle, full_grid)`` for size ``n``, given fraction ``p`` and ``seed``."""
    rng = np.random.default_rng(seed)
    full = random_full_grid(n, rng)
    return make_puzzle(full, p, rng), full
