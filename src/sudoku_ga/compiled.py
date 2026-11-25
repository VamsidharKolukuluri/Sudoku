"""Wrapper for the compiled solvers of the pre-registered study (``cpp/``).

``cpp/build.sh`` fetches Lloyd & Amos's C++ ACS (no licence, so it is never
copied into this repository) and builds ``acs_hybrid`` outside the repo:
our driver for their unmodified ``SudokuAntSystem`` (mode ``acs``) and our
C++ version of the guided-restarts hybrid on their propagation (``guided``,
control ``interleaved``), plus validation modes (``colony``, ``dfs``,
``count``). The binary is located by the ``SUDOKU_ACS_BIN`` environment
variable unless a path is passed.

``seconds`` is measured inside the child process (from building the board to
the end of the solve, start-up excluded); a run counts only if it finished
within ``limit``. The child is killed at ``limit + grace`` (their ``acs``
checks the clock only every 100 cycles).
"""

from __future__ import annotations

import json
import os
import subprocess

import numpy as np

MODES = ("acs", "guided", "interleaved", "colony", "dfs", "count")


def binary_path(path: str | None = None) -> str:
    p = path or os.environ.get("SUDOKU_ACS_BIN")
    if not p or not os.path.exists(p):
        raise FileNotFoundError("build cpp/acs_hybrid with cpp/build.sh and set SUDOKU_ACS_BIN")
    return p


def run_cpp(
    puzzle: np.ndarray,
    mode: str,
    limit: float,
    seed: int = 0,
    luby_unit: int = 200,
    binary: str | None = None,
    grace: float = 10.0,
) -> dict:
    """Run one compiled solve; returns the child's JSON plus ``grid`` (array or None)."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    puzzle = np.asarray(puzzle)
    n = puzzle.shape[0]
    stdin = f"{n}\n" + " ".join(str(int(v)) for v in puzzle.ravel()) + "\n"
    args = [binary_path(binary), mode, repr(float(limit)), str(int(seed)), str(int(luby_unit))]
    try:
        out = subprocess.run(
            args, input=stdin, capture_output=True, text=True, timeout=limit + grace, check=True
        )
    except subprocess.TimeoutExpired:
        return {"grid": None, "seconds": limit, "solved": 0, "killed": True, "finisher": ""}
    d = json.loads(out.stdout)
    d["killed"] = False
    d["grid"] = None if d["grid"] is None else np.array(d["grid"], dtype=np.int8).reshape(n, n)
    if d["seconds"] > limit and mode not in ("count",):
        d["grid"], d["solved"] = None, 0
    return d
