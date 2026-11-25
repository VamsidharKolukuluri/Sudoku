"""Incremental bitmask constraint propagation for the stochastic solvers.

``Board`` keeps one candidate bitmask per cell (bit ``k`` = digit ``k + 1``)
and, for every unit (row, column, box) and digit, the number of cells of the
unit that still allow the digit. Assigning a value runs Norvig-style
propagation to a fixpoint with a work list (no recursion):

* rule 1 (naked single): a cell reduced to one candidate removes it from
  all its peers;
* rule 2 (hidden single): a digit with exactly one possible place left in a
  unit is assigned there.

Unlike ``propagate.py`` (numpy, used once before a solve) this is built for
many cheap copies and assignments, as in the ant colony of Lloyd & Amos
(2020), where every ant propagates after each value it sets. A contradiction
(a cell left with no candidates) does not raise: the cell simply stays empty
and the caller decides what that means (an ACO ant counts it as a failed
cell and moves on).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=16)
def geometry(n: int) -> tuple[list[tuple[int, int, int]], list[list[int]], list[list[int]]]:
    """``(units_of, unit_cells, peers)`` for an ``n x n`` grid, cached."""
    b = int(round(n**0.5))
    units_of, peers = [], []
    unit_cells: list[list[int]] = [[] for _ in range(3 * n)]
    for i in range(n * n):
        r, c = divmod(i, n)
        bx = (r // b) * b + c // b
        units_of.append((r, n + c, 2 * n + bx))
        unit_cells[r].append(i)
        unit_cells[n + c].append(i)
        unit_cells[2 * n + bx].append(i)
    for i in range(n * n):
        ps = set()
        for u in units_of[i]:
            ps.update(unit_cells[u])
        ps.discard(i)
        peers.append(sorted(ps))
    return units_of, unit_cells, peers


class Board:
    __slots__ = ("n", "dom", "cnt", "done", "_g")

    def __init__(self, n: int, dom: list[int], cnt: list[int], done: list[bool]):
        self.n = n
        self.dom = dom  # candidate bitmask per cell
        self.cnt = cnt  # cnt[u * n + k]: cells of unit u allowing digit k + 1
        self.done = done  # singleton already pushed to the peers
        self._g = geometry(n)

    @classmethod
    def from_grid(cls, grid: np.ndarray) -> Board:
        """Empty domains, then assign every given (with propagation)."""
        n = grid.shape[0]
        full = (1 << n) - 1
        board = cls(n, [full] * (n * n), [n] * (3 * n * n), [False] * (n * n))
        for i, v in enumerate(np.asarray(grid).ravel().tolist()):
            if v and board.dom[i] != 1 << (v - 1):
                board.assign(i, v - 1)
        return board

    def copy(self) -> Board:
        return Board(self.n, self.dom[:], self.cnt[:], self.done[:])

    # ---------------------------------------------------------------- queries
    def fixed_count(self) -> int:
        """Cells with exactly one candidate (a consistent partial solution)."""
        return sum(1 for d in self.dom if d and not d & (d - 1))

    def grid(self) -> np.ndarray:
        """Singleton cells as digits, everything else 0."""
        vals = [d.bit_length() if d and not d & (d - 1) else 0 for d in self.dom]
        return np.array(vals, dtype=np.int8).reshape(self.n, self.n)

    # ------------------------------------------------------------ propagation
    def assign(self, i: int, k: int) -> None:
        """Set cell ``i`` to digit ``k + 1`` and propagate to a fixpoint."""
        n, dom, cnt, done = self.n, self.dom, self.cnt, self.done
        units_of, unit_cells, peers = self._g
        singles: list[int] = []
        hidden: list[tuple[int, int]] = []

        def remove(j: int, bits: int) -> None:
            # Remove the candidate ``bits`` (subset of dom[j]) from cell j.
            d = dom[j] & ~bits
            dom[j] = d
            uj = units_of[j]
            while bits:
                low = bits & -bits
                bits ^= low
                kk = low.bit_length() - 1
                for u in uj:
                    idx = u * n + kk
                    c = cnt[idx] - 1
                    cnt[idx] = c
                    if c == 1:
                        hidden.append((u, kk))
            if d and not d & (d - 1) and not done[j]:
                singles.append(j)

        remove(i, dom[i] & ~(1 << k))
        if dom[i] == 1 << k and not done[i]:
            singles.append(i)
        while singles or hidden:
            while singles:
                j = singles.pop()
                d = dom[j]
                if done[j] or not d or d & (d - 1):
                    continue
                done[j] = True
                for p in peers[j]:
                    if dom[p] & d:
                        remove(p, d)
            if hidden:
                u, kk = hidden.pop()
                bit = 1 << kk
                if cnt[u * n + kk] != 1:
                    continue
                for j in unit_cells[u]:
                    if dom[j] & bit:
                        if dom[j] != bit:
                            remove(j, dom[j] & ~bit)
                        break
