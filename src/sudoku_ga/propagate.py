"""Constraint propagation: candidate domains, naked singles and hidden singles.

``domains[r, c, v - 1]`` is True when digit ``v`` is still allowed in cell
``(r, c)``. Propagation is sound: it only removes values that cannot appear in
any solution, so every solution of the puzzle is also consistent with the
returned grid and domains. Works for any ``n = b * b`` grid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grid import box_size, givens_consistent


@dataclass
class Propagation:
    grid: np.ndarray  # (n, n) int8, 0 = still open
    domains: np.ndarray  # (n, n, n) bool
    contradiction: bool
    forced: int  # cells filled by propagation (beyond the givens)

    @property
    def solved(self) -> bool:
        return not self.contradiction and bool((self.grid > 0).all())


def _eliminate_peers(domains: np.ndarray, b: int, r: int, c: int, v: int) -> None:
    k = v - 1
    domains[r, :, k] = False
    domains[:, c, k] = False
    br, bc = b * (r // b), b * (c // b)
    domains[br : br + b, bc : bc + b, k] = False
    domains[r, c, :] = False
    domains[r, c, k] = True


def initial_domains(puzzle: np.ndarray) -> tuple[np.ndarray, bool]:
    """Domains after eliminating the givens' digits from their peers only."""
    b = box_size(puzzle)
    n = b * b
    domains = np.ones((n, n, n), dtype=bool)
    for r, c in zip(*np.nonzero(puzzle), strict=True):
        v = int(puzzle[r, c])
        if not domains[r, c, v - 1]:
            return domains, True
        _eliminate_peers(domains, b, int(r), int(c), v)
    return domains, False


def _box_view(a: np.ndarray, b: int) -> np.ndarray:
    """(n, n, n) cell-major array -> (box, cell-in-box, value)."""
    n = b * b
    return a.reshape(b, b, b, b, n).transpose(0, 2, 1, 3, 4).reshape(n, n, n)


def _hidden_single(grid: np.ndarray, domains: np.ndarray, b: int):
    """Find one (r, c, v) that is the only place for ``v`` in some unit.

    Returns ``"x"`` if some unit has no place left for a digit it still needs.
    """
    open_ = (grid == 0)[:, :, None]
    placed = domains & ~open_  # digit fixed in a filled cell
    cand = domains & open_
    views = (
        (cand, placed, lambda u, i: (u, i)),  # rows
        (cand.transpose(1, 0, 2), placed.transpose(1, 0, 2), lambda u, i: (i, u)),
        (
            _box_view(cand, b),
            _box_view(placed, b),
            lambda u, i: (b * (u // b) + i // b, b * (u % b) + i % b),
        ),
    )
    for c_view, p_view, to_rc in views:
        counts = c_view.sum(axis=1)  # (unit, value)
        done = p_view.any(axis=1)
        if ((counts == 0) & ~done).any():
            return "x"
        units, vals = np.nonzero((counts == 1) & ~done)
        if len(units):
            u, k = int(units[0]), int(vals[0])
            i = int(np.argmax(c_view[u, :, k]))
            r, c = to_rc(u, i)
            return r, c, k + 1
    return None


def propagate(puzzle: np.ndarray, singles: bool = True) -> Propagation:
    """Compute domains and (optionally) fill forced cells to a fixpoint.

    With ``singles=False`` only the givens are eliminated from their peers
    (the "no propagation" ablation): no new cell is fixed.
    """
    grid = np.array(puzzle, dtype=np.int8, copy=True)
    b = box_size(grid)
    domains, bad = initial_domains(grid)
    if bad or not singles:
        empty_dom = ((grid == 0) & ~domains.any(axis=2)).any()
        return Propagation(grid, domains, bool(bad or empty_dom), 0)

    def fail():
        return Propagation(grid, domains, True, forced)

    forced = 0
    while (grid == 0).any():
        open_ = grid == 0
        sizes = domains.sum(axis=2)
        if (open_ & (sizes == 0)).any():
            return fail()
        naked = np.argwhere(open_ & (sizes == 1))
        if len(naked):
            for r, c in naked:
                v = int(np.argmax(domains[r, c])) + 1
                if not domains[r, c, v - 1]:  # emptied by an earlier assignment
                    return fail()
                grid[r, c] = v
                _eliminate_peers(domains, b, int(r), int(c), v)
                forced += 1
            continue
        hs = _hidden_single(grid, domains, b)
        if hs == "x":
            return fail()
        if hs is None:
            break
        r, c, v = hs
        grid[r, c] = v
        _eliminate_peers(domains, b, r, c, v)
        forced += 1
    # Final consistency check (e.g. two naked singles that clash).
    if not givens_consistent(grid):
        return fail()
    return Propagation(grid, domains, False, forced)
