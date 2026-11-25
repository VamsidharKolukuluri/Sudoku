"""Exact reference solver: depth-first search with bitmasks and MRV.

Used as a correctness oracle in tests and as a speed reference point in the
benchmark. It is deliberately small; it is not part of the GA.
"""

from __future__ import annotations

import sys
from collections.abc import Callable

import numpy as np

from .grid import box_size


class _Abort(Exception):
    pass


def solve_exact(
    puzzle: np.ndarray,
    count_limit: int = 1,
    progress: Callable[[int, list[int]], bool | None] | None = None,
    every: int = 256,
) -> tuple[list[np.ndarray], int]:
    """Return up to ``count_limit`` solutions and the number of search nodes.

    If given, ``progress(nodes, flat_grid)`` is called every ``every`` nodes
    with the current partial assignment; returning True aborts the search
    (the solutions found so far are returned).
    """
    puzzle = np.asarray(puzzle)
    bs = box_size(puzzle)
    n = bs * bs
    full = ((1 << n) - 1) << 1  # bits 1..n

    def _box(r: int, c: int) -> int:
        return (r // bs) * bs + c // bs

    grid = [int(v) for v in puzzle.ravel()]
    rows, cols, boxes = [0] * n, [0] * n, [0] * n
    empties = []
    for i, v in enumerate(grid):
        r, c = divmod(i, n)
        if v:
            bit = 1 << v
            b = _box(r, c)
            if (rows[r] | cols[c] | boxes[b]) & bit:
                return [], 0
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
        else:
            empties.append((i, r, c, _box(r, c)))

    solutions: list[np.ndarray] = []
    nodes = 0

    def search(open_cells: list) -> bool:
        nonlocal nodes
        nodes += 1
        if progress is not None and nodes % every == 0 and progress(nodes, grid):
            raise _Abort
        if not open_cells:
            solutions.append(np.array(grid, dtype=np.int8).reshape(n, n))
            return len(solutions) >= count_limit
        # Minimum-remaining-values: branch on the most constrained cell.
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
        mask = best_mask
        while mask:
            bit = mask & -mask
            mask ^= bit
            grid[i] = bit.bit_length() - 1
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

    # One recursion level per open cell: 36x36 and larger grids exceed the
    # default limit of 1000 (pure-Python frames, no C stack growth on 3.11+).
    # Only ever raised, never restored, so concurrent solves cannot race.
    if sys.getrecursionlimit() < len(empties) + 200:
        sys.setrecursionlimit(len(empties) + 200)
    try:
        search(empties)
    except _Abort:
        pass
    return solutions, nodes


def solve(puzzle: np.ndarray) -> np.ndarray | None:
    sols, _ = solve_exact(puzzle, 1)
    return sols[0] if sols else None
