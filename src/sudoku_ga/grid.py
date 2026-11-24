"""Puzzle I/O and validity checks.

A grid is an ``(n, n)`` ``numpy.int8`` array with ``0`` for an empty cell,
where ``n = b * b`` (``b = 3`` for classic Sudoku; the repo instances also
include 16x16 and 25x25 puzzles).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def box_size(grid: np.ndarray) -> int:
    n = grid.shape[0]
    b = math.isqrt(n)
    if b * b != n or grid.shape != (n, n):
        raise ValueError(f"grid shape {grid.shape} is not (b*b, b*b)")
    return b


def parse_line(text: str) -> np.ndarray:
    """Parse an 81-character puzzle string; ``0`` or ``.`` mark blanks."""
    chars = [ch for ch in text if ch.isdigit() or ch == "."]
    if len(chars) != 81:
        raise ValueError(f"expected 81 cells, got {len(chars)}")
    vals = [0 if ch == "." else int(ch) for ch in chars]
    return np.array(vals, dtype=np.int8).reshape(9, 9)


def parse_instance(text: str) -> np.ndarray:
    """Parse the repo's ``instances/*.txt`` format.

    Two header lines (box size ``b``, then ``1``), then ``b*b`` rows of
    whitespace-separated integers where ``-1`` marks a blank.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    b = int(lines[0])
    n = b * b
    rows = [[int(tok) for tok in ln.split()] for ln in lines[2 : 2 + n]]
    grid = np.array(rows, dtype=np.int8)
    if grid.shape != (n, n):
        raise ValueError(f"bad instance shape {grid.shape}")
    grid[grid < 0] = 0
    return grid


def load_puzzles(source: str | Path) -> list[np.ndarray]:
    """Load one or more puzzles from a file path or a literal 81-char string.

    Files may be in the repo instance format (one puzzle) or contain one
    81-character puzzle per line (Norvig's format).
    """
    p = Path(source)
    if not p.exists():
        return [parse_line(str(source))]
    text = p.read_text()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines and len(lines[0].split()) == 1 and len(lines[0]) < 81:
        return [parse_instance(text)]
    return [parse_line(ln) for ln in lines]


def to_string(grid: np.ndarray) -> str:
    if grid.shape != (9, 9):
        raise ValueError("string form is only defined for 9x9 grids")
    return "".join(str(int(v)) if v else "." for v in grid.ravel())


def format_grid(grid: np.ndarray) -> str:
    b = box_size(grid)
    n = b * b
    w = len(str(n))
    out = []
    for r in range(n):
        if r and r % b == 0:
            out.append("-+-".join("-" * (b * (w + 1) - 1) for _ in range(b)))
        cells = [str(int(v)).rjust(w) if v else ".".rjust(w) for v in grid[r]]
        out.append(" | ".join(" ".join(cells[i : i + b]) for i in range(0, n, b)))
    return "\n".join(out)


def boxes_of(grid: np.ndarray) -> np.ndarray:
    """Rearrange an (n, n) grid so that row ``k`` holds the cells of box ``k``."""
    b = box_size(grid)
    n = b * b
    return grid.reshape(b, b, b, b).transpose(0, 2, 1, 3).reshape(n, n)


def _units(grid: np.ndarray) -> np.ndarray:
    """Return a (3n, n) array: n rows, n columns, n boxes."""
    return np.concatenate([grid, grid.T, boxes_of(grid)])


def is_solution(grid: np.ndarray, puzzle: np.ndarray | None = None) -> bool:
    """True if ``grid`` is a complete valid Sudoku (consistent with ``puzzle``)."""
    grid = np.asarray(grid)
    try:
        n = box_size(grid) ** 2
    except ValueError:
        return False
    if grid.min() < 1 or grid.max() > n:
        return False
    if puzzle is not None:
        given = puzzle > 0
        if not np.array_equal(grid[given], puzzle[given]):
            return False
    units = np.sort(_units(grid), axis=1)
    return bool((units == np.arange(1, n + 1)).all())


def givens_consistent(puzzle: np.ndarray) -> bool:
    """True if no digit is repeated among the givens of any unit."""
    for unit in _units(puzzle):
        v = unit[unit > 0]
        if len(v) != len(set(v.tolist())):
            return False
    return True
